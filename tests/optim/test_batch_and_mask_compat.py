from collections import UserDict
from itertools import count

import pytest
import torch

from infty.optim import ZeroFlow
from infty.utils.hessian import hessian, unpack_batch


def test_hessian_iterable_and_mapping_match_indexed_batch():
    torch.manual_seed(7)
    model = torch.nn.Linear(2, 1)
    x, y = torch.randn(4, 2), torch.randn(4, 1)
    v = [torch.randn_like(p) for p in model.parameters()]

    def make_loss(inputs, targets):
        return lambda: (None, [(model(inputs) - targets).square().mean()])

    def product(batch):
        return hessian(model, make_loss, dataloader=[batch], device="cpu").dataloader_hv_product(v)

    expected = product((0, x, y))
    for batch in (iter((0, x, y)), iter((x, y)), UserDict(input=x, target=y), [x, y]):
        torch.testing.assert_close(product(batch), expected)

    with pytest.raises(ValueError):
        unpack_batch(count())
    with pytest.raises(ValueError):
        unpack_batch({"x": x, "y": y})
    with pytest.raises(TypeError):
        unpack_batch("xy")


def build(device, memory_efficient):
    model = torch.nn.Linear(32, 2, bias=False).to(device)
    optimizer = ZeroFlow(
        model.parameters(), torch.optim.SGD(model.parameters(), lr=0.01), model,
        {"gradient_sparsity": 0.5, "memory_efficient": memory_efficient},
    )
    optimizer.sparse_grad_random_seed = 17
    return model, optimizer


@pytest.mark.parametrize("sparsity", [0.0, 0.1, 1.0])
def test_sparse_mask_respects_probability(sparsity):
    _, opt = build("cpu", False)
    opt._reset_mask_generators()
    mask = opt._sparse_mask(torch.empty(100_000), sparsity)
    if sparsity in (0.0, 1.0):
        assert mask.count_nonzero().item() == int(sparsity * mask.numel())
    else:
        assert mask.float().mean().item() == pytest.approx(sparsity, abs=0.01)


@pytest.mark.parametrize("memory_efficient", [False, True])
@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")),
    pytest.param("cuda:1", marks=pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two GPUs")),
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS")),
])
def test_sparse_step_replays_mask_on_parameter_device(device, memory_efficient):
    model, opt = build(device, memory_efficient)
    weight = model.weight
    if weight.is_cuda:
        assert opt.sparse_grad_rng.device == weight.device
    opt._reset_mask_generators()
    mask = opt._sparse_mask(weight, 0.5)
    assert mask.device == weight.device
    assert mask.any() and not mask.all()
    opt._reset_mask_generators()
    assert torch.equal(mask, opt._sparse_mask(weight, 0.5))
    before = weight.detach().clone()
    opt.set_closure(lambda: (None, [weight.sum()]))
    opt.step()
    assert torch.isfinite(weight).all()
    assert torch.equal(weight[mask], before[mask])
    assert not torch.equal(weight[~mask], before[~mask])


def test_generator_keeps_device_index_and_handles_missing_backend(monkeypatch):
    _, opt = build("cpu", False)
    observed = []
    real_generator = torch.Generator

    def make_generator(device):
        observed.append(device)
        if device == torch.device("mps"):
            raise RuntimeError("backend has no native generator")
        return real_generator(device="cpu")

    monkeypatch.setattr(torch, "Generator", make_generator)
    cuda = torch.device("cuda:1")
    assert opt._mask_generator(cuda) is opt._mask_generator(cuda)
    assert opt._mask_generator(torch.device("mps")).device.type == "cpu"
    assert observed == [cuda, torch.device("mps"), "cpu"]
