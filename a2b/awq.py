"""AWQ 방식의 channel 배율 (Lin et al., 2023). 정규화 층 뒤 Linear 의 입력 channel 마다 weight 에 s 를 곱하고 정규화 층을 s 로 나눈다.
원본 모델의 출력은 그대로고 양자화 오차만 준다. 배율은 정규화 층에 합쳐지므로 실행 비용과 용량이 늘지 않는다.

    python -m a2b.awq --model $M --packs $A/packs/av2_train --out scales.safetensors

계산은 2-bit 기준이고, apply 는 2-bit 인 부분에만 쓴다. 정규화 층이 바로 앞에 없는 Linear (down, o, embed 등)는 그대로 둔다.
"""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from a2b import heal
from a2b.quant import _group, dequantize, quantize

ROWS = 2048


def groups(model):
    """(name, part, norm, linears that read only this norm's output). Parts removed from the model are skipped."""
    lm = model.vlm.model.language_model
    for part, net in (("lm", lm), ("expert", getattr(model, "expert", None))):
        for i, l in enumerate(net.layers if net is not None else ()):
            yield f"{part}.{i}.mlp", "mlp" if part == "lm" else part, l.post_attention_layernorm, [l.mlp.gate_proj, l.mlp.up_proj]
            a = l.self_attn
            yield f"{part}.{i}.attn", "attn" if part == "lm" else part, l.input_layernorm, [a.q_proj, a.k_proj, a.v_proj]
    yield "lm_head", "lm_head", lm.norm, [model.vlm.lm_head]
    visual = getattr(model.vlm.model, "visual", None)
    for i, b in enumerate(visual.blocks if visual is not None else ()):
        yield f"vision.{i}.attn", "vision", b.norm1, [b.attn.qkv]
        yield f"vision.{i}.mlp", "vision", b.norm2, [b.mlp.linear_fc1]


def _two_bit(low: str) -> set[str]:
    bits = {p: b for parts, b in heal.parse(low) for p in parts.split(",")}
    out = {"mlp", *(p for p, b in bits.items() if b == 2)}
    return out | {"attn"} if {"kv", "qo"} <= out else out  # q, k, v share one norm


def _error(linears, x: torch.Tensor, s: torch.Tensor, bits: int) -> float:
    """Relative output error of the linears on inputs x when W*s is quantized and x is divided by s."""
    total = 0.0
    for lin in linears:
        w, g = lin.weight.data, _group(lin.in_features, 32 if bits == 2 else 128)
        err = ref = 0.0
        for r in range(0, w.shape[0], ROWS):
            ws = w[r:r + ROWS].float() * s
            dw = dequantize(*quantize(ws, bits, g), g, torch.float32) - ws
            err += (x / s @ dw.T).square().sum()
            ref += (x / s @ ws.T).square().sum()
        total += (err / ref).item()
    return total


def _weight_mean(w: torch.Tensor) -> torch.Tensor:
    """Mean over rows of |w| relative to the row's largest, in chunks: lm_head in fp32 is 2.4 GiB."""
    total = torch.zeros(w.shape[1], device=w.device)
    for r in range(0, w.shape[0], ROWS):
        c = w[r:r + ROWS].float().abs()
        total += (c / c.amax(1, keepdim=True).clamp_min(1e-6)).sum(0)
    return total / w.shape[0]


@torch.no_grad()
def fit(linears, x: torch.Tensor, bits: int = 2, steps: int = 20) -> tuple[torch.Tensor, float, float]:
    """Best s on a grid that holds s = 1. Returns (s, error without, error with)."""
    x = x.float()
    xm = x.abs().mean(0).clamp_min(1e-6)
    wm = torch.stack([_weight_mean(l.weight.data) for l in linears]).mean(0).clamp_min(1e-6)
    best = torch.ones_like(xm)
    base = low = _error(linears, x, best, bits)
    for k in range(steps):
        r = k / steps
        for s in (xm**r, xm**r / wm**(1 - r)):
            s = (s / s.log().mean().exp()).clamp(1 / 64, 64)
            e = _error(linears, x, s, bits)
            if e < low:
                best, low = s, e
    return best, base, low


@torch.no_grad()
def apply(model, path: str, low: str = "") -> int:
    """Call on the original weights, before any quantization."""
    sd, on, n = load_file(path), _two_bit(low), 0
    for name, part, norm, linears in groups(model):
        if part not in on:
            continue
        w = norm.weight.data
        new = (w.float() / sd[name].to(w.device)).to(w.dtype)
        s = torch.where(new != 0, w.float() / new.float(), 1.0)  # the rounded norm decides s, so its rounding costs nothing
        norm.weight.data = new
        if getattr(norm, "bias", None) is not None:
            norm.bias.data = (norm.bias.data.float() / s).to(norm.bias.dtype)
        for lin in linears:
            for r in range(0, lin.out_features, ROWS):
                lin.weight.data[r:r + ROWS] = (lin.weight.data[r:r + ROWS].float() * s).to(lin.weight.dtype)
        n += 1
    return n


def collect(model, packs, n: int) -> dict[str, torch.Tensor]:
    """Inputs of the linears during real rollouts of the original model: some prompt tokens, the CoT and the diffusion steps."""
    from a2b.data import load_pack
    from a2b.evaluate import _sample

    seen, rng = {}, torch.Generator().manual_seed(0)

    def hook(name):
        def f(_m, _i, out):
            t = out.detach().reshape(-1, out.shape[-1])
            k = torch.randperm(len(t), generator=rng)[:64 if len(t) > 256 else 8]
            seen.setdefault(name, []).append(t[k.to(t.device)].to("cpu", torch.bfloat16))
        return f

    hooks = [norm.register_forward_hook(hook(name)) for name, _, norm, _ in groups(model)]
    files = sorted(Path(packs).glob("*.safetensors"))
    for i, f in enumerate(files[:: max(1, len(files) // n)][:n]):
        _sample(model, load_pack(f), 1, 1, 0, i)
        print(f"calibration {i + 1}/{n} {f.name}", flush=True)
    for h in hooks:
        h.remove()
    return {k: torch.cat(v) for k, v in seen.items()}


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m a2b.awq")
    p.add_argument("--model", required=True)
    p.add_argument("--packs", required=True, help="training packs, never the evaluation ones")
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from a2b.data import load_model

    model = load_model(a.model)
    xs = collect(model, a.packs, a.n)
    torch.cuda.empty_cache()
    out, stat = {}, {}
    for name, part, norm, linears in groups(model):
        s, e0, e1 = fit(linears, xs.pop(name).to(norm.weight.device))
        assert s.isfinite().all(), name
        out[name] = s.cpu()
        stat.setdefault(part, []).append((e0, e1))
        print(f"{name} error {e0:.4f} -> {e1:.4f}", flush=True)
    for part, v in stat.items():
        e0, e1 = (sum(c) / len(v) for c in zip(*v))
        print(f"PART {part}: 2-bit output error {e0:.4f} -> {e1:.4f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_file(out, a.out + ".tmp")
    Path(a.out + ".tmp").replace(a.out)


if __name__ == "__main__":
    main()
