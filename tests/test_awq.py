import types

import torch
from safetensors.torch import save_file

from a2b import awq
from tests.test_train import batch, make


def wrap(m):
    return types.SimpleNamespace(vlm=types.SimpleNamespace(model=types.SimpleNamespace(language_model=m.model), lm_head=m.lm_head))


def test_apply_keeps_the_output_and_touches_only_two_bit_parts(tmp_path):
    m, layers = make()
    g = torch.Generator().manual_seed(3)
    path = str(tmp_path / "s.safetensors")
    save_file({n: torch.rand(128, generator=g) * 4 + 0.2 for n, *_ in awq.groups(wrap(m))}, path)
    before, q = m(**batch()).logits, layers[0].self_attn.q_proj.weight.clone()
    assert awq.apply(wrap(m), path, "kv,qo:4;expert:2") == 3  # MLP of the 3 layers
    assert torch.equal(q, layers[0].self_attn.q_proj.weight)
    assert awq.apply(wrap(m), path, "kv,qo:2;lm_head:2") == 7
    assert not torch.equal(q, layers[0].self_attn.q_proj.weight)
    torch.testing.assert_close(m(**batch()).logits, before, atol=1e-4, rtol=1e-3)


def test_layernorm_bias_is_scaled_too(tmp_path):
    norm, lin = torch.nn.LayerNorm(64), torch.nn.Linear(64, 8)
    torch.nn.init.normal_(norm.bias)
    m = wrap(make()[0])
    m.vlm.model.visual = types.SimpleNamespace(blocks=[types.SimpleNamespace(
        norm1=norm, norm2=torch.nn.LayerNorm(64), attn=types.SimpleNamespace(qkv=lin), mlp=types.SimpleNamespace(linear_fc1=torch.nn.Linear(64, 8)))])
    path = str(tmp_path / "s.safetensors")
    save_file({n: torch.rand(l[0].in_features) + 0.5 for n, _, _, l in awq.groups(m)}, path)
    x = torch.randn(5, 64)
    before = lin(norm(x))
    assert awq.apply(m, path, "vision:2") == 5
    torch.testing.assert_close(lin(norm(x)), before, atol=1e-4, rtol=1e-3)


def test_fit_lowers_the_error_when_few_channels_dominate():
    torch.manual_seed(0)
    lin = torch.nn.Linear(128, 64, bias=False)
    x = torch.randn(256, 128)
    x[:, ::16] *= 30
    s, before, after = awq.fit([lin], x)
    assert after < 0.7 * before and s.isfinite().all()
    assert abs(awq._error([lin], x, s, 2) - after) < 1e-6


def test_weight_mean_in_chunks_matches_the_whole(monkeypatch):
    w = torch.randn(37, 16)
    whole = (w.abs() / w.abs().amax(1, keepdim=True)).mean(0)
    monkeypatch.setattr(awq, "ROWS", 8)
    torch.testing.assert_close(awq._weight_mean(w), whole)
