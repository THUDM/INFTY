import torch
from types import SimpleNamespace
from .base import InftyBaseOptimizer      
from infty.utils.running import enable_running_stats, disable_running_stats


class LookSAM(InftyBaseOptimizer):
    def __init__(self, params, base_optimizer, model, args, adaptive=False, perturb_eps=1e-12,
                 grad_reduce='mean', **kwargs):
        default_args = {
            "rho": 0.1,
            "k": 5,
            "alpha": 0.7,
            "rho_scheduler": None,
        }
        merged_args = {**default_args, **args}
        args_ns = SimpleNamespace(**merged_args)
        super().__init__(params, base_optimizer, model, adaptive=adaptive, perturb_eps=perturb_eps, grad_reduce=grad_reduce, **kwargs)
        self.name = "looksam"
        self.rho = args_ns.rho
        self.k = args_ns.k
        self.alpha = args_ns.alpha
        self.rho_scheduler = args_ns.rho_scheduler
        
        self.update_rho_t()
        self.get_grad_reduce(grad_reduce)
        self._step_count = 0

    
    @torch.no_grad()
    def sam_perturb_weights(self):
        params = [p for group in self.param_groups for p in group["params"]]
        active = [p for p in params if p.grad is not None]
        for p in params:
            if p.grad is None:
                self.state[p].pop("old_g", None)
                self.state[p].pop("e_w", None)
        if not active:
            return
        # Keep the scale and product in working precision. For tiny FP16
        # gradients the scale alone may overflow even if the product is small.
        norms = []
        for p in active:
            grad = self._working_precision(p.grad)
            norms.append((grad * p.abs() if self.adaptive else grad).norm())
        norm = torch.stack(norms).norm()
        rho = self.rho if self.rho is not None else 1.0
        scale = rho / (norm + self.perturb_eps).clamp_min(torch.finfo(norm.dtype).tiny)
        for p in active:
            self.state[p]["old_g"] = p.grad.clone()
            delta = self._working_precision(p.grad) * scale
            if self.adaptive:
                delta.mul_(self._working_precision(p).square())
            self.state[p]["e_w"] = delta.to(p.dtype)
            p.add_(self.state[p]["e_w"])

    @staticmethod
    def _working_precision(tensor):
        return tensor.float() if tensor.dtype in (torch.float16, torch.bfloat16) else tensor

    @torch.no_grad()
    def compute_gv(self):
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if p.grad is None or "old_g" not in state:
                    state.pop("gv", None)
                    continue
                old = self._working_precision(state["old_g"])
                new = self._working_precision(p.grad)
                old_norm = old.norm()
                info = torch.finfo(old.dtype)
                direction = old / old_norm.clamp_min(info.tiny)
                gv = new - (new * direction).sum() * direction
                # Do not magnify projection roundoff into a full-size correction.
                valid = (old_norm > info.tiny) & (gv.norm() > 8 * info.eps * new.norm())
                state["gv"] = torch.where(valid, gv, 0.0).to(p.grad.dtype)

    @torch.no_grad()
    def apply_gv(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None or "gv" not in self.state[p]:
                    continue
                gv = self._working_precision(self.state[p]["gv"])
                grad = self._working_precision(p.grad)
                alpha = self.alpha.to(grad) if torch.is_tensor(self.alpha) else self.alpha
                direction = gv / gv.norm().clamp_min(torch.finfo(gv.dtype).tiny)
                p.grad.add_(direction * (alpha * grad.norm()))

    def step(self, closure=None, delay=False):
        if closure:
            get_grad = closure
        else:
            get_grad = self.forward_backward_func

        logits, loss_list = get_grad()
        self._step_count += 1
        if not self._step_count % self.k:
            self.sam_perturb_weights()
            disable_running_stats(self.model)
            get_grad()
            self.unperturb("e_w")
            self.compute_gv()
        else:
            self.apply_gv()

        self._sync_grad()
        if not delay:
            self.base_optimizer.step()
        enable_running_stats(self.model)
        return logits, loss_list

    def __repr__(self):
        return f'LookSAM({self.base_optimizer.__class__.__name__})'