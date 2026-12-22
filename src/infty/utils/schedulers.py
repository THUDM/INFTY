import math


class ProportionScheduler:
    def __init__(
        self,
        pytorch_lr_scheduler,
        max_lr,
        min_lr,
        max_value,
        min_value,
    ):
        """
        (value - min_value) / (max_value - min_value) = (lr - min_lr) / (max_lr - min_lr)
        """
        self.t = 0
        self.pytorch_lr_scheduler = pytorch_lr_scheduler
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.max_value = max_value
        self.min_value = min_value

        assert (max_lr > min_lr) or (
            (max_lr == min_lr) and (max_value == min_value)
        ), (
            "Current scheduler for `value` is scheduled to evolve proportionally to `lr`, "
            "e.g. `(lr - min_lr) / (max_lr - min_lr) = (value - min_value) / (max_value - min_value)`. "
            "Please check `max_lr >= min_lr` and `max_value >= min_value`; if `max_lr==min_lr` hence `lr` is constant "
            "with step, please set 'max_value == min_value' so 'value' is constant with step."
        )
        assert max_value >= min_value

        self.step()

    def lr(self):
        return self._last_lr[0]

    def step(self):
        self.t += 1
        if hasattr(self.pytorch_lr_scheduler, "_last_lr"):
            lr = self.pytorch_lr_scheduler._last_lr[0]
        else:
            lr = self.pytorch_lr_scheduler.optimizer.param_groups[0]["lr"]

        if self.max_lr > self.min_lr:
            value = self.min_value + (self.max_value - self.min_value) * (lr - self.min_lr) / (
                self.max_lr - self.min_lr
            )
        else:
            value = self.max_value

        self._last_lr = [value]
        return value

    def state_dict(self):
        scheduler = self.pytorch_lr_scheduler
        return {
            "version": 1,
            "t": self.t,
            "_last_lr": list(self._last_lr),
            "pytorch_lr_scheduler": (
                scheduler.state_dict() if hasattr(scheduler, "state_dict") else None
            ),
        }

    def load_state_dict(self, state_dict):
        if state_dict.get("version") != 1:
            raise ValueError("Unsupported INFTY scheduler checkpoint version")
        self.t = state_dict["t"]
        self._last_lr = list(state_dict["_last_lr"])
        scheduler_state = state_dict.get("pytorch_lr_scheduler")
        if scheduler_state is not None and hasattr(self.pytorch_lr_scheduler, "load_state_dict"):
            self.pytorch_lr_scheduler.load_state_dict(scheduler_state)


class SchedulerBase:
    def __init__(
        self,
        T_max,
        max_value,
        min_value=0.0,
        init_value=0.0,
        warmup_steps=0,
        optimizer=None,
    ):
        self.t = 0
        self.min_value = min_value
        self.max_value = max_value
        self.init_value = init_value
        self.warmup_steps = warmup_steps
        self.total_steps = T_max

        self._last_lr = [init_value]

        self.optimizer = optimizer

    def step(self):
        if self.t < self.warmup_steps:
            value = self.init_value + (self.max_value - self.init_value) * self.t / max(1, self.warmup_steps)
        elif self.t == self.warmup_steps:
            value = self.max_value
        else:
            value = self.step_func()
        self.t += 1

        if self.optimizer is not None:
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = value

        self._last_lr = [value]
        return value

    def step_func(self):
        raise NotImplementedError

    def lr(self):
        return self._last_lr[0]

    def state_dict(self):
        return {
            "version": 1,
            "t": self.t,
            "_last_lr": list(self._last_lr),
        }

    def load_state_dict(self, state_dict):
        if state_dict.get("version") != 1:
            raise ValueError("Unsupported INFTY scheduler checkpoint version")
        self.t = state_dict["t"]
        self._last_lr = list(state_dict["_last_lr"])


class LinearScheduler(SchedulerBase):
    def step_func(self):
        value = self.max_value + (self.min_value - self.max_value) * (self.t - self.warmup_steps) / max(
            1, (self.total_steps - self.warmup_steps)
        )
        return value


class CosineScheduler(SchedulerBase):
    def step_func(self):
        phase = (self.t - self.warmup_steps) / max(1, (self.total_steps - self.warmup_steps)) * math.pi
        value = self.min_value + (self.max_value - self.min_value) * (math.cos(phase) + 1.0) / 2.0
        return value


class PolyScheduler(SchedulerBase):
    def __init__(self, poly_order=-0.5, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.poly_order = poly_order
        assert poly_order <= 0, "Please check poly_order<=0 so that the scheduler decreases with steps"

    def step_func(self):
        value = self.min_value + (self.max_value - self.min_value) * max(0.0, (self.t - self.warmup_steps)) ** self.poly_order
        return value

