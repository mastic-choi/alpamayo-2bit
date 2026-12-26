import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

from a2b import quant as Q


def rel_rms(a, b):
    return ((a.float() - b.float()).pow(2).mean().sqrt() / b.float().pow(2).mean().sqrt()).item()


@pytest.mark.parametrize("bits,group,tol", [(8, 128, 0.01), (4, 128, 0.13), (3, 32, 0.25), (2, 32, 0.5)])
def test_roundtrip(bits, group, tol):
    torch.manual_seed(0)
    w = torch.randn(256, 1024) * 0.02
    codes, s, z = Q.quantize(w, bits, group)
    assert codes.dtype == torch.uint8 and codes.shape == w.shape
    assert s.shape == z.shape == (256, 1024 // group) and s.dtype == torch.float16
    assert int(codes.max()) <= 2**bits - 1
    err = rel_rms(Q.dequantize(codes, s, z, group, torch.float32), w)
    assert err < tol
    c2, s2, z2 = Q.quantize(w, bits, group, clip_search=True)
    assert int(c2.max()) <= 2**bits - 1
    assert rel_rms(Q.dequantize(c2, s2, z2, group, torch.float32), w) <= err + 1e-6


def test_constant_group_is_finite():
    codes, s, z = Q.quantize(torch.zeros(4, 64), 2, 32)
    assert torch.isfinite(Q.dequantize(codes, s, z, 32, torch.float32)).all()


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_pack_unpack(bits):
    c = torch.randint(0, 2**bits, (8, 96), dtype=torch.uint8)
    p = Q.pack(c, bits)
    assert p.dtype == torch.uint8
    assert p.shape[1] == 96 // {2: 4, 3: 2, 4: 2, 8: 1}[bits]
    assert torch.equal(Q.unpack(p, bits, 96), c)


def test_quantlinear_student_lora_cache():
    torch.manual_seed(0)
    lin = nn.Linear(128, 64, bias=False)
    m = Q.QuantLinear.from_linear(lin, 2, 32, lora_r=4, lora_alpha=8)
    x = torch.randn(3, 5, 128)
    codes = Q.unpack(m.qweight, 2, 128)
    ref = F.linear(x, Q.dequantize(codes, m.scale, m.zero, 32, x.dtype))
    y0 = m(x)
    assert torch.allclose(y0, ref)
    with torch.no_grad():
        m.lora_B.normal_()
    y1 = m(x)
    assert not torch.allclose(y1, y0)
    y1.sum().backward()
    assert m.lora_A.grad is not None and m.lora_B.grad is not None
    assert all(not b.requires_grad for b in m.buffers())
    m.cache = True
    assert torch.equal(m(x), y1) and m._cached is not None
    assert torch.equal(m(x), y1)


def test_quantlinear_teacher():
    torch.manual_seed(0)
    lin = nn.Linear(256, 64, bias=False)
    m = Q.QuantLinear.from_linear(lin, 2, 32, teacher=True)
    x = torch.randn(4, 256)
    m.mode = "teacher"
    assert rel_rms(m(x), lin(x)) < 0.01
    with pytest.raises(RuntimeError):
        n = Q.QuantLinear.from_linear(lin, 2, 32)
        n.mode = "teacher"
        n(x)


def tiny_model():
    cfg = Qwen3VLTextConfig(hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4,
                            num_key_value_heads=2, head_dim=16, vocab_size=128,
                            rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3]})
    torch.manual_seed(0)
    return Qwen3VLTextModel(cfg).eval()


def test_tiny_model(tmp_path):
    ids = torch.randint(0, 128, (1, 7))
    model = tiny_model()
    with torch.no_grad():
        ref = model(input_ids=ids).last_hidden_state
    for p in model.parameters():
        p.requires_grad_(False)
    Q.quantize_layers(model.layers, "w2", teacher=True)
    layers = model.layers
    assert len(Q.lora_parameters(layers)) == 2 * 2 * 2
    assert {n for n, p in model.named_parameters() if p.requires_grad} == {
        f"layers.{i}.mlp.{n}.{ab}" for i in range(2) for n in Q.LORA_TARGETS for ab in ("lora_A", "lora_B")}
    with torch.no_grad():
        Q.set_mode(layers, "teacher")
        t = model(input_ids=ids).last_hidden_state
        Q.set_mode(layers, "student")
        s = model(input_ids=ids).last_hidden_state
    assert rel_rms(t, ref) < 0.05
    assert rel_rms(s, ref) > rel_rms(t, ref)
    assert not torch.allclose(s, t)

    with torch.no_grad():
        for p in Q.lora_parameters(layers):
            p.normal_(0, 0.1)
    with torch.no_grad():
        s = model(input_ids=ids).last_hidden_state
    path = tmp_path / "w2.safetensors"
    Q.save_packed(layers, path)
    lsd = Q.lora_state_dict(layers)
    assert "L1.up_proj.lora_B" in lsd

    fresh = tiny_model()
    Q.make_skeleton(fresh.layers, "w2", device="cpu")
    Q.load_packed(fresh.layers, path, "cpu")
    Q.load_lora_state_dict(fresh.layers, lsd)
    with torch.no_grad():
        s2 = fresh(input_ids=ids).last_hidden_state
    assert torch.equal(s, s2)
    assert Q.packed_nbytes(fresh.layers) == Q.packed_nbytes(layers)
    with pytest.raises(KeyError):
        Q.load_lora_state_dict(fresh.layers, {})


def test_w2_down16_keeps_down_linear():
    model = tiny_model()
    Q.quantize_layers(model.layers, "w2_down16")
    assert isinstance(model.layers[0].mlp.down_proj, nn.Linear)
    assert isinstance(model.layers[0].mlp.gate_proj, Q.QuantLinear)


def test_real_size_memory():
    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            with torch.device("meta"):
                self.gate_proj = nn.Linear(4096, 12288, bias=False)
                self.up_proj = nn.Linear(4096, 12288, bias=False)
                self.down_proj = nn.Linear(12288, 4096, bias=False)

    layer = nn.Module()
    layer.mlp = MLP()
    n = 4096 * 12288
    Q.make_skeleton([layer], "w2", device="cpu")
    m = layer.mlp
    for name in ("gate_proj", "up_proj"):
        assert sum(getattr(getattr(m, name), b).numel() * getattr(getattr(m, name), b).element_size()
                   for b in ("qweight", "scale", "zero")) * 8 == 3 * n
    down = m.down_proj
    assert sum(getattr(down, b).numel() * getattr(down, b).element_size()
               for b in ("qweight", "scale", "zero")) * 8 == 4.25 * n
    assert Q.packed_nbytes([layer]) == (3 * 2 + 4.25) * n / 8


def test_cache_frees_packed_buffers_and_keeps_output():
    import torch

    from a2b.quant import QuantLinear

    lin = torch.nn.Linear(64, 8, bias=False)
    m = QuantLinear.from_linear(lin, 4, 32)
    x = torch.randn(3, 64)
    y0 = m(x)
    m.cache = True
    y1 = m(x)
    assert m.qweight is None and m._cached is not None
    assert torch.equal(y0, y1) and torch.equal(m(x), y1)


def test_materialize_cache_matches_packed_forward():
    import torch

    from a2b.quant import QuantLinear, materialize_cache

    class L(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = torch.nn.Module()
            self.mlp.up_proj = QuantLinear.from_linear(torch.nn.Linear(64, 2500, bias=False), 2, 32)

    layer = L()
    x = torch.randn(3, 64)
    y0 = layer.mlp.up_proj(x)
    materialize_cache([layer], dtype=torch.float32)
    assert layer.mlp.up_proj.qweight is None
    assert torch.allclose(layer.mlp.up_proj(x), y0, atol=1e-5)


def test_materialize_cache_merges_lora():
    import torch

    from a2b.quant import QuantLinear, materialize_cache

    class L(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = torch.nn.Module()
            self.mlp.up_proj = QuantLinear.from_linear(torch.nn.Linear(64, 40, bias=False), 2, 32, 4, 8)

    layer = L()
    torch.nn.init.normal_(layer.mlp.up_proj.lora_B)
    x = torch.randn(3, 64)
    y0 = layer.mlp.up_proj(x)
    materialize_cache([layer], dtype=torch.float32)
    assert layer.mlp.up_proj.lora_r == 0
    assert torch.allclose(layer.mlp.up_proj(x), y0, atol=1e-4)


def test_materialize_cache_merges_lora_from_file_dict():
    import torch

    from a2b.quant import QuantLinear, materialize_cache

    class L(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = torch.nn.Module()
            self.mlp.up_proj = QuantLinear.from_linear(torch.nn.Linear(64, 40, bias=False), 2, 32, 4, 8)

    ref = L()
    torch.nn.init.normal_(ref.mlp.up_proj.lora_B)
    x = torch.randn(3, 64)
    y0 = ref.mlp.up_proj(x)
    sd = {"L0.up_proj.lora_A": ref.mlp.up_proj.lora_A.detach().clone(),
          "L0.up_proj.lora_B": ref.mlp.up_proj.lora_B.detach().clone()}
    plain = L()
    plain.mlp.up_proj = QuantLinear.from_linear(torch.nn.Linear(64, 40, bias=False), 2, 32)
    plain.mlp.up_proj.load_state_dict(ref.mlp.up_proj.state_dict(), strict=False)
    materialize_cache([plain], dtype=torch.float32, lora_sd=sd, lora_scaling=2.0)
    assert torch.allclose(plain.mlp.up_proj(x), y0, atol=1e-4)


def _toy():
    import torch
    from torch import nn

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.expert = nn.Sequential(nn.Linear(256, 64), nn.Linear(60, 8))  # 60 is not divisible by 128
            self.vlm = nn.Module()
            self.vlm.lm_head = nn.Linear(256, 300, bias=False)
            self.vlm.k_proj = nn.Linear(256, 64)  # name does not match any part
            self.vlm.model = nn.Module()
            self.vlm.model.language_model = nn.Module()
            self.vlm.model.language_model.embed_tokens = nn.Embedding(50, 256)
            self.vlm.model.language_model.layers = nn.ModuleList()
    torch.manual_seed(0)
    return M()


def test_embedding_int8_roundtrip_and_exact_reload(tmp_path):
    import torch

    from a2b.quant import QuantEmbedding, dequantize, load_packed, quantize, quantize_named, save_packed

    model = _toy()
    w = model.vlm.model.language_model.embed_tokens.weight.data.clone()
    quantize_named(model, "embed")
    emb = model.vlm.model.language_model.embed_tokens
    assert isinstance(emb, QuantEmbedding)
    ids = torch.tensor([[3, 49, 3], [0, 7, 21]])
    out = emb(ids)
    c, s, z = quantize(w, 8, 128)
    assert torch.equal(out, dequantize(c, s, z, 128)[ids])
    assert (out.float() - w[ids]).abs().max() < 0.02
    path = tmp_path / "p.safetensors"
    save_packed([], path, model)
    fresh = _toy()
    quantize_named(fresh, "embed", skeleton=True, device="cpu")
    load_packed([], path, "cpu", fresh)
    assert torch.equal(fresh.vlm.model.language_model.embed_tokens(ids), out)


def test_quantize_named_touches_only_named_modules(tmp_path):
    import torch
    from torch import nn

    from a2b.quant import QuantLinear, fake_quant_named, load_packed, packed_nbytes, quantize_named, save_packed

    model = _toy()
    ref = _toy()
    names = quantize_named(model, "expert,lm_head")
    assert sorted(names) == ["expert.0", "expert.1", "vlm.lm_head"]
    assert all(isinstance(model.get_submodule(n), QuantLinear) for n in names)
    assert type(model.vlm.k_proj) is nn.Linear and type(model.vlm.model.language_model.embed_tokens) is nn.Embedding
    assert torch.equal(model.vlm.k_proj.weight, ref.vlm.k_proj.weight)
    assert model.expert[1].group == 60 and model.expert[0].bias is not None
    x = torch.randn(2, 256)
    fake_quant_named(ref, "expert,lm_head")  # same numbers as the packed modules
    assert torch.allclose(model.expert[0](x), ref.expert[0](x), atol=1e-5)
    assert torch.allclose(model.vlm.lm_head(x), ref.vlm.lm_head(x), atol=1e-5)
    path = tmp_path / "p.safetensors"
    save_packed([], path, model)
    fresh = _toy()
    quantize_named(fresh, "expert,lm_head", skeleton=True, device="cpu")
    fresh.expert[0].bias.data = model.expert[0].bias.data  # bias comes from the checkpoint, not the packed file
    load_packed([], path, "cpu", fresh)
    assert torch.equal(fresh.vlm.lm_head(x), model.vlm.lm_head(x))
    assert packed_nbytes([], fresh) == packed_nbytes([], model) > 0
    try:
        load_packed([], path, "cpu", _toy())
    except ValueError:
        pass
    else:
        raise AssertionError("mismatched extras must raise")


def test_deploy_configs_select_parts():
    from a2b.quant import DEPLOY, PARTS, int8_targets

    class N:  # int8_targets only needs named_modules
        def __init__(self, mods):
            self.mods = mods

        def named_modules(self):
            return self.mods
    import torch.nn as nn
    base = "vlm.model.language_model.layers.3.self_attn."
    mods = [(base + k, nn.Linear(4, 4)) for k in ("q_proj", "k_proj", "v_proj", "o_proj")]
    mods += [("vlm.model.visual.blocks.0.attn.qkv", nn.Linear(4, 4)), ("vlm.model.visual.pos_embed", nn.Embedding(2, 2)),
             ("expert.layers.0.mlp.up_proj", nn.Linear(4, 4)), ("vlm.lm_head", nn.Linear(4, 4)),
             ("action_in_proj.encoder.trunk.0", nn.Linear(4, 4))]
    got = lambda cfg: sorted(int8_targets(N(mods), cfg))
    assert set(DEPLOY) == {"deploy_int8", "deploy_mixed"} and set(PARTS) >= set(DEPLOY["deploy_int8"])
    assert got("deploy_mixed") == sorted([base + "q_proj", base + "o_proj", "expert.layers.0.mlp.up_proj",
                                          "vlm.lm_head", "action_in_proj.encoder.trunk.0"])
    assert "vlm.model.visual.blocks.0.attn.qkv" in got("deploy_int8") and base + "k_proj" in got("deploy_int8")
    assert "vlm.model.visual.pos_embed" not in got("deploy_int8")


def test_save_packed_shards_and_reload(tmp_path):
    import torch

    from a2b.quant import load_packed, quantize_named, save_packed

    model = _toy()
    quantize_named(model, "expert,lm_head,embed")
    paths = save_packed([], tmp_path / "m.safetensors", model, shard_bytes=20_000)
    assert len(paths) > 1 and "-00001-of-" in paths[0]
    fresh = _toy()
    quantize_named(fresh, "expert,lm_head,embed", skeleton=True, device="cpu")
    fresh.expert[0].bias.data = model.expert[0].bias.data
    load_packed([], tmp_path / "m.safetensors", "cpu", fresh)  # base name resolves to the shards
    x = torch.randn(2, 256)
    assert torch.equal(fresh.vlm.lm_head(x), model.vlm.lm_head(x))
    assert torch.equal(fresh.expert[0](x), model.expert[0](x))


def test_3bit_stream_roundtrip():
    nib = Q.pack(torch.randint(0, 8, (5, 64)), 3)
    s = Q.to_3bit_stream(nib, 64)
    assert s.shape == (5, 24)  # 3 bits per weight
    assert torch.equal(Q.from_3bit_stream(s, 64), nib)


def test_lm_head_sized_linear_uses_its_lora():
    m = Q.QuantLinear.from_linear(nn.Linear(64, 16400, bias=False), 2, 32, lora_r=4, lora_alpha=8)
    x = torch.randn(2, 64)
    y0 = m(x)
    nn.init.normal_(m.lora_B)
    assert torch.allclose(m(x) - y0, x @ m.lora_A.T @ m.lora_B.T * 2, atol=1e-3)
    m(x).sum().backward()
    assert m.lora_B.grad.abs().sum() > 0


@pytest.mark.parametrize("bits", [2, 4])
def test_low_bit_parts_match_fake_quant_and_reload(tmp_path, bits):
    from a2b import heal
    from a2b.compact import rest_state

    model, ref = _toy(), _toy()
    Q.quantize_named(model, "expert,lm_head,embed", bits=bits)
    Q.fake_quant_named(ref, "expert,lm_head,embed", bits)
    for m in (*model.expert, *ref.expert):  # as in the real model
        m.bias.data = m.bias.data.to(torch.bfloat16).to(m.bias.dtype)
    x, ids = torch.randn(2, 256), torch.tensor([[3, 49]])
    emb = lambda m: m.vlm.model.language_model.embed_tokens(ids)
    assert torch.allclose(model.expert[0](x), ref.expert[0](x), atol=1e-5)
    assert (emb(model).float() - emb(ref)).abs().max() < 0.02  # BF16 lookup
    Q.save_packed([], tmp_path / "p.safetensors", model)
    fresh = _toy()
    Q.quantize_named(fresh, "expert,lm_head,embed", skeleton=True, device="cpu", bits=bits)
    Q.load_packed([], tmp_path / "p.safetensors", "cpu", fresh)
    rest = rest_state(model)
    assert sorted(rest) == ["expert.0.bias", "expert.1.bias", "vlm.k_proj.bias", "vlm.k_proj.weight"]
    fresh.load_state_dict(rest, strict=False)
    assert torch.equal(fresh.expert[0](x), model.expert[0](x)) and torch.equal(emb(fresh), emb(model))
    # LoRA next to the packed weight = LoRA merged into the fake-quantized weight
    sd = {"M.vlm.lm_head.lora_A": torch.randn(4, 256) * 0.1, "M.vlm.lm_head.lora_B": torch.randn(300, 4) * 0.1}
    assert heal.attach(fresh, sd) == heal.merge(ref, sd) == 1
    assert torch.allclose(fresh.vlm.lm_head(x), ref.vlm.lm_head(x), atol=1e-4)


def test_int8_inputs_rounds_only_the_named_parts():
    from a2b.quant import int8_inputs, round_int8

    x = torch.randn(3, 7, 64) * torch.tensor([1e-3, 1.0, 1e3]).view(3, 1, 1)
    r = round_int8(x)
    assert ((r - x).abs() <= x.abs().amax(-1, keepdim=True) / 254 * 1.001).all()
    assert round_int8(torch.zeros(2, 4)).eq(0).all()

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head, self.other = torch.nn.Linear(64, 5), torch.nn.Linear(64, 5)

    m = Net()
    assert int8_inputs(m, "lm_head,mlp") == 1
    assert torch.equal(m.lm_head(x), torch.nn.functional.linear(r, m.lm_head.weight, m.lm_head.bias))
    assert torch.equal(m.other(x), torch.nn.functional.linear(x, m.other.weight, m.other.bias))
