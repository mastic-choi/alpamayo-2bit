"""MLP(w2) 밖의 부분도 낮은 bit 로 바꾸고 LoRA 로 회복하기 위한 helper.

spec 예: "kv,qo:2;vision:4;lm_head:2;embed:4;expert:8"  (parts 는 quant.PARTS)
학습 때 원본(teacher)은 MLP 와 같이 8-bit 로 둔다. embedding 은 teacher 와 같이 쓰고, expert 는 학습에서 지운다.
"""
import torch
import torch.nn as nn

from a2b.quant import QuantLinear, _group, _replace, fake_quant_named, int8_targets

RANK = 16  # MLP 밖의 LoRA. alpha = rank 라서 scaling 1


def parse(spec: str):
    return [(parts, int(bits)) for parts, bits in (s.rsplit(":", 1) for s in spec.split(";") if s)]


def convert(model, spec: str) -> int:
    """학습용: spec 의 Linear 를 teacher(8-bit) + student(bits) + LoRA 를 가진 QuantLinear 로 바꾼다."""
    n = 0
    for parts, bits in parse(spec):
        if parts == "embed":
            fake_quant_named(model, parts, bits)
            continue
        targets = int8_targets(model, parts)
        while targets:
            name, m = targets.popitem()
            r = RANK if bits <= 4 else 0
            q = QuantLinear.from_linear(m, bits, _group(m.in_features, 32 if bits == 2 else 128), r, r, teacher=True)
            _replace(model, name, q)
            del m
            n += 1
        torch.cuda.empty_cache()
    return n


def set_mode(module, mode: str) -> None:
    for m in module.modules():
        if isinstance(m, QuantLinear):
            m.mode = mode


def _extra(model):
    """MLP 밖의 LoRA 가 달린 module. 이름은 model 기준."""
    return {n: m for n, m in model.named_modules()
            if isinstance(m, QuantLinear) and m.lora_r > 0 and ".mlp." not in n}


def parameters(model):
    return [p for m in _extra(model).values() for p in (m.lora_A, m.lora_B)]


def state_dict(model):
    sd = {}
    for n, m in _extra(model).items():
        sd[f"M.{n}.lora_A"], sd[f"M.{n}.lora_B"] = m.lora_A.detach().clone(), m.lora_B.detach().clone()
    return sd


@torch.no_grad()
def load_state_dict(model, sd) -> None:
    mods = _extra(model)
    keys = {k for k in sd if k.startswith("M.")}
    assert keys == {f"M.{n}.lora_{x}" for n in mods for x in "AB"}, "extra LoRA keys differ"
    for n, m in mods.items():
        m.lora_A.copy_(sd[f"M.{n}.lora_A"])
        m.lora_B.copy_(sd[f"M.{n}.lora_B"])


@torch.no_grad()
def attach(model, sd) -> int:
    """packed 용: 2/4-bit weight 에는 더할 수 없으므로 MLP 밖 LoRA 를 QuantLinear 의 옆 가지로 단다."""
    names = sorted({k[2:-len(".lora_A")] for k in sd if k.startswith("M.") and k.endswith(".lora_A")})
    for n in names:
        q = model.get_submodule(n)
        assert isinstance(q, QuantLinear), n
        a, b = (sd[f"M.{n}.lora_{x}"].to(q.scale.device) for x in "AB")
        q.lora_A, q.lora_B = nn.Parameter(a, requires_grad=False), nn.Parameter(b, requires_grad=False)
        q.lora_r, q.scaling = a.shape[0], 1.0
    return len(names)


@torch.no_grad()
def merge(model, sd) -> int:
    """평가용: fake quantization 한 weight 에 MLP 밖 LoRA 를 더한다 (QuantLinear 의 학습 forward 와 같은 값)."""
    names = sorted({k[2:-len(".lora_A")] for k in sd if k.startswith("M.") and k.endswith(".lora_A")})
    for n in names:
        w = model.get_submodule(n).weight.data
        a, b = sd[f"M.{n}.lora_A"].to(w.device).float(), sd[f"M.{n}.lora_B"].to(w.device).float()
        for r in range(0, w.shape[0], 4096):
            w[r:r + 4096] = (w[r:r + 4096].float() + b[r:r + 4096] @ a).to(w.dtype)
    return len(names)
