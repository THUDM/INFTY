import torch
import contextlib
import numpy as np
from torch.distributed import ReduceOp
from infty.utils.running import enable_running_stats, disable_running_stats

class InftyBaseOptimizer(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, model, adaptive=False, perturb_eps=1e-12, grad_reduce='mean', **kwargs):
        defaults = dict(adaptive=adaptive, **kwargs)
        super().__init__(params, defaults)
        self.model = model
        self.base_optimizer = base_optimizer
        self.param_groups = self.base_optimizer.param_groups
        self.name = "base"
        self.adaptive = adaptive
        if isinstance(perturb_eps, str):
            self.perturb_eps = float(perturb_eps)
        else:
            self.perturb_eps = perturb_eps
        self.get_grad_reduce(grad_reduce)
        self.rho_scheduler = None
        self.norm_rho_scheduler = None

    @torch.no_grad()
    def update_rho_t(self):
        if getattr(self, 'rho_scheduler', None) is not None:
            self.rho = self.rho_scheduler.step()
        if getattr(self, 'norm_rho_scheduler', None) is not None:
            self.norm_rho = self.norm_rho_scheduler.step()

    def get_grad_reduce(self, grad_reduce: str):
        if grad_reduce.lower() == 'mean':
            if hasattr(ReduceOp, 'AVG'):
                self.grad_reduce = ReduceOp.AVG
                self.manual_average = False
            else:
                self.grad_reduce = ReduceOp.SUM
                self.manual_average = True
        elif grad_reduce.lower() == 'sum':
            self.grad_reduce = ReduceOp.SUM
            self.manual_average = False
        else:
            raise ValueError('"grad_reduce" should be one of ["mean", "sum"].')
        self._grad_reduce_mode = grad_reduce.lower()

    @torch.no_grad()
    def _sync_grad(self):
        if torch.distributed.is_initialized():
            for group in self.param_groups:
                for p in group['params']:
                    if p.grad is None: continue
                    if self.manual_average:
                        torch.distributed.all_reduce(p.grad, op=self.grad_reduce)
                        world_size = torch.distributed.get_world_size()
                        p.grad.div_(float(world_size))
                    else:
                        torch.distributed.all_reduce(p.grad, op=self.grad_reduce)
        return

    def zero_grad(self, set_to_none: bool = False):
        self.base_optimizer.zero_grad(set_to_none)

    _checkpoint_fields = (
        "name", "adaptive", "perturb_eps", "rho", "norm_rho", "grad_norm_rho",
        "alpha", "k", "_step_count", "strategy", "lamb", "A", "t0", "cof",
        "grad_beta_1", "grad_beta_2", "grad_beta_3", "grad_gamma",
    )
    _scheduler_fields = ("rho_scheduler", "norm_rho_scheduler")

    def state_dict(self):
        """Save wrapper and base optimizer state in a versioned checkpoint.

        Recreate the same optimizer and schedulers, load the model and optimizer
        states, then bind the runtime loss function again with set_closure().
        """
        scheduler_state = {}
        for name in self._scheduler_fields:
            scheduler = getattr(self, name, None)
            scheduler_state[name] = (
                scheduler.state_dict() if hasattr(scheduler, "state_dict") else None
            )

        attributes = {"grad_reduce": self._grad_reduce_mode}
        for name in self._checkpoint_fields:
            if hasattr(self, name):
                value = getattr(self, name)
                attributes[name] = value.item() if isinstance(value, np.generic) else value

        return {
            "version": 1,
            "base_optimizer": self.base_optimizer.state_dict(),
            "infty_optimizer": super().state_dict(),
            "attributes": attributes,
            "schedulers": scheduler_state,
        }

    def load_state_dict(self, state_dict):
        """Accept version 1 checkpoints and legacy base-only state dictionaries."""
        if "base_optimizer" not in state_dict and "version" not in state_dict:
            self.base_optimizer.load_state_dict(state_dict)
            self.param_groups = self.base_optimizer.param_groups
            return

        if state_dict.get("version") != 1:
            raise ValueError("Unsupported INFTY optimizer checkpoint version")
        attributes = dict(state_dict["attributes"])
        schedulers = state_dict["schedulers"]
        reduce_mode = attributes.pop("grad_reduce", self._grad_reduce_mode)
        if reduce_mode not in ("mean", "sum"):
            raise ValueError("Invalid grad_reduce mode in checkpoint")
        if attributes.get("name", self.name) != self.name:
            raise ValueError("Checkpoint belongs to a different optimizer")
        if any(k not in self._checkpoint_fields or not hasattr(self, k) for k in attributes):
            raise ValueError("Unexpected optimizer attribute in checkpoint")
        for name, saved in schedulers.items():
            if name not in self._scheduler_fields:
                raise ValueError("Unexpected scheduler in checkpoint")
            if saved is not None and not hasattr(getattr(self, name), "load_state_dict"):
                raise ValueError(f"Recreate {name} before loading its checkpoint")

        super().load_state_dict(state_dict["infty_optimizer"])
        self.base_optimizer.load_state_dict(state_dict["base_optimizer"])
        self.param_groups = self.base_optimizer.param_groups
        self.get_grad_reduce(reduce_mode)
        for name, value in attributes.items():
            if torch.is_tensor(value):
                value = value.to(next(self.model.parameters()).device)
            setattr(self, name, value)
        for name, saved in schedulers.items():
            if saved is not None:
                getattr(self, name).load_state_dict(saved)

    def maybe_no_sync(self):
        if torch.distributed.is_initialized():
            return self.model.no_sync()
        else:
            return contextlib.ExitStack()

    def normalized(self, g):
        return g / (g.norm(p=2) + 1e-8)

    @torch.no_grad()
    def _grad_norm(self, by=None, weight_adaptive=False):
        # by: None, 'grad', or other state keys
        if not by:
            norm = torch.norm(
                torch.stack([
                    ((torch.abs(p.data) if weight_adaptive else 1.0) * p.grad).norm(p=2)
                    for group in self.param_groups for p in group["params"]
                    if p.grad is not None
                ]),
                p=2
            )
        else:
            norm = torch.norm(
                torch.stack([
                    ((torch.abs(p.data) if weight_adaptive else 1.0) * self.state[p][by]).norm(p=2)
                    for group in self.param_groups for p in group["params"]
                    if p.grad is not None
                ]),
                p=2
            )
        return norm

    def set_closure(self, loss_fn):
        def get_grad():
            self.zero_grad()
            with torch.enable_grad():
                logits, loss_list = loss_fn()
                total_loss = torch.sum(torch.stack(loss_list))
            total_loss.backward()
            return logits, loss_list
        self.forward_backward_func = get_grad

    @torch.no_grad()
    def perturb_weights(self, scale, state_g_key, ew_key, adaptive=None, accumulate=False):
        if adaptive is None:
            adaptive = self.adaptive
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p][state_g_key] = p.grad.data.clone()
                e_w = p.grad * scale.to(p)
                if adaptive:
                    e_w *= torch.pow(p, 2)
                p.add_(e_w)
                if accumulate and ew_key in self.state[p]:
                    self.state[p][ew_key] += e_w
                else:
                    self.state[p][ew_key] = e_w

    @torch.no_grad()
    def grad_norm_ascent(self, g0_key="g_0", g1_key="g_1", ew_key="e_w_1_2", adaptive=None):
        if adaptive is None:
            adaptive = self.adaptive
        scale = self.grad_norm_rho if hasattr(self, 'grad_norm_rho') and self.grad_norm_rho is not None else 1.0
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p][g1_key] = p.grad.data.clone()
                p.grad.data -= self.state[p][g0_key]
        grad_norm = self._grad_norm(weight_adaptive=adaptive)
        scale_val = scale / (grad_norm + self.perturb_eps)
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                e_w = p.grad * scale_val.to(p)
                if adaptive:
                    e_w *= torch.pow(p, 2)
                p.add_(e_w)
                self.state[p][ew_key] = e_w

    @torch.no_grad()
    def unperturb(self, perturb_key):
        for group in self.param_groups:
            for p in group['params']:
                if perturb_key in self.state[p].keys():
                    p.data.sub_(self.state[p][perturb_key])

    def step(self, closure=None, delay=False):
        if closure:
            get_grad = closure
        else:
            get_grad = self.forward_backward_func
            
        with self.maybe_no_sync():
            logits, loss_list = get_grad()

        self._sync_grad()
        if not delay:
            self.base_optimizer.step()
        enable_running_stats(self.model)
        return logits, loss_list

    def delay_step(self):
        self.base_optimizer.step() 

    def post_process(self, train_loader=None):
        pass

    def get_execution_path_metadata(self):
        return {
            "backward_graph_avoided": False,
            "verification_mode": "code_path",
            "execution_path": "InftyBaseOptimizer.set_closure -> torch.enable_grad -> total_loss.backward -> base_optimizer.step",
            "graph_context": "autograd_backward",
        }
