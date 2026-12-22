import pytest
import torch

from infty.optim import LookSAM


def build(width, dtype, alpha=0.7):
    model = torch.nn.Linear(width, 1, bias=False, dtype=dtype)
    torch.nn.init.ones_(model.weight)
    base = torch.optim.SGD(model.parameters(), lr=0.1)
    opt = LookSAM(model.parameters(), base, model, {"rho": 0.05, "k": 2, "alpha": alpha})
    return model, opt


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64])
@pytest.mark.parametrize("value", [0.0, 0.1, 1.0, 1e-7])
def test_three_steps_with_parallel_gradients(dtype, value):
    model, opt = build(1, dtype)
    x = torch.tensor([[value]], dtype=dtype)
    opt.set_closure(lambda: (None, [(model.weight * x).sum()]))
    for _ in range(3):
        opt.step()
        assert torch.isfinite(model.weight).all()
        torch.testing.assert_close(model.weight.grad, x, rtol=0, atol=0)
    state = opt.state[model.weight]
    assert torch.count_nonzero(state["gv"]) == 0
    if value == 0:
        assert torch.count_nonzero(state["e_w"]) == 0
    else:
        expected = 0.05 * float(x.item()) / (float(x.item()) + opt.perturb_eps)
        torch.testing.assert_close(state["e_w"], torch.full_like(x, expected))


@pytest.mark.parametrize("alpha", [0.7, torch.tensor(0.7)])
def test_three_steps_reuse_only_the_orthogonal_component(alpha):
    model, opt = build(2, torch.float32, alpha)
    # Two passes on the second step give g=(1,0), g_sam=(2,3).
    grads = iter([[1, 0], [1, 0], [2, 3], [4, 0]])

    def closure():
        grad = torch.tensor(next(grads), dtype=model.weight.dtype)
        return None, [(model.weight * grad).sum()]

    opt.set_closure(closure)
    for _ in range(3):
        opt.step()
    torch.testing.assert_close(opt.state[model.weight]["gv"], torch.tensor([[0., 3.]]))
    torch.testing.assert_close(model.weight.grad, torch.tensor([[4., 2.8]]))


def test_zero_reference_discards_stale_correction():
    model, opt = build(2, torch.float16)
    p = model.weight
    opt.state[p]["old_g"] = torch.zeros_like(p)
    opt.state[p]["gv"] = torch.ones_like(p)
    p.grad = torch.ones_like(p)
    opt.compute_gv()
    opt.apply_gv()
    torch.testing.assert_close(p.grad, torch.ones_like(p))
