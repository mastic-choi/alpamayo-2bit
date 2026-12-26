import pytest
import torch

from a2b import evaluate


def _fake(fail: int, calls: list):
    def sample(model, pack, n_cand, chunk, seed, idx):
        calls.append(chunk)
        if len(calls) <= fail:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return "xy", "cots", "anchor"
    return sample


@pytest.mark.parametrize("fail,chunks", [(0, [2]), (1, [2, 2]), (2, [2, 2, 1])])
def test_oom_is_retried_then_split(monkeypatch, fail, chunks):
    calls = []
    monkeypatch.setattr(evaluate, "_sample", _fake(fail, calls))
    assert evaluate._sample_oom(None, {}, 6, 2, 0, 0) == ("xy", "cots", "anchor", chunks[-1])
    assert calls == chunks


def test_oom_that_never_fits_fails(monkeypatch):
    monkeypatch.setattr(evaluate, "_sample", _fake(9, []))
    with pytest.raises(RuntimeError):
        evaluate._sample_oom(None, {}, 6, 2, 0, 0)
