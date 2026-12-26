import weakref

import torch

from a2b import kernel
from a2b.quant import QuantLinear


def test_old_weights_are_freed_one_by_one(monkeypatch):
    root = torch.nn.Sequential(*(torch.nn.Sequential(QuantLinear.from_linear(torch.nn.Linear(64, 8), 2, 32)) for _ in range(6)))
    old, alive, real = [weakref.ref(b[0]) for b in root], [], kernel.KernelLinear

    def spy(q):
        alive.append(sum(r() is not None for r in old))
        return real(q)

    monkeypatch.setattr(kernel, "KernelLinear", spy)
    assert kernel.use_kernel(root) == 6
    assert alive == [6, 5, 4, 3, 2, 1]
