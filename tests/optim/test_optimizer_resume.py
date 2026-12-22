import io

import pytest
import torch

from infty.optim import C_Flat, GSAM, LookSAM, SAM
from infty.utils.schedulers import CosineScheduler


def round_trip(state):
    data = io.BytesIO()
    torch.save(state, data)
    data.seek(0)
    return torch.load(data, map_location="cpu", weights_only=True)


def build(cls, reduce="mean"):
    model = torch.nn.Linear(2, 1, bias=False)
    base = torch.optim.AdamW(model.parameters(), lr=0.01)
    opt = cls(
        model.parameters(), base, model,
        {"rho_scheduler": CosineScheduler(T_max=8, max_value=0.05), "k": 2},
        grad_reduce=reduce,
    )
    x = torch.tensor([[1., 2.], [3., -1.]])
    opt.set_closure(lambda: (None, [model(x).square().mean()]))
    return model, opt


@pytest.mark.parametrize("cls", [SAM, GSAM, LookSAM])
def test_cosine_checkpoint_resumes_exact_next_steps(cls):
    torch.manual_seed(1)
    model, opt = build(cls, "sum")
    for _ in range(2):
        opt.step()
        opt.update_rho_t()

    saved_model, saved_opt = round_trip((model.state_dict(), opt.state_dict()))
    other, restored = build(cls)
    other.load_state_dict(saved_model)
    restored.load_state_dict(saved_opt)
    assert restored.grad_reduce == torch.distributed.ReduceOp.SUM
    assert not restored.manual_average
    assert restored.param_groups is restored.base_optimizer.param_groups
    for _ in range(5):
        assert opt.rho == restored.rho
        opt.step()
        restored.step()
        torch.testing.assert_close(model.weight, other.weight, rtol=0, atol=0)
        opt.update_rho_t()
        restored.update_rho_t()


def test_cflat_plus_restores_dynamic_threshold_and_branch():
    def make():
        model = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.ones_(model.weight)
        base = torch.optim.SGD(model.parameters(), lr=0.01)
        opt = C_Flat(model.parameters(), base, model, {"strategy": "plus", "t0": 0})
        return model, opt

    model, opt = make()
    opt.set_closure(lambda: (None, [0.5 * model.weight.square().sum()]))
    opt.step()
    other, restored = make()
    other.load_state_dict(model.state_dict())
    restored.load_state_dict(round_trip(opt.state_dict()))
    torch.testing.assert_close(opt.A, restored.A)
    for m, o in ((model, opt), (other, restored)):
        o.set_closure(lambda: (None, [m.weight.square().sum()]))
        o.step()
    torch.testing.assert_close(model.weight, other.weight, rtol=0, atol=0)


@pytest.mark.parametrize("target", ["attributes", "schedulers", "version"])
def test_reject_unknown_checkpoint_fields_before_mutation(target):
    model, opt = build(SAM)
    saved = round_trip(opt.state_dict())
    saved["base_optimizer"]["param_groups"][0]["lr"] = 99.0
    if target == "version":
        saved["version"] = 42
    else:
        saved[target]["model"] = {}
    with pytest.raises(ValueError):
        opt.load_state_dict(saved)
    assert opt.model is model
    assert opt.base_optimizer.param_groups[0]["lr"] == 0.01
