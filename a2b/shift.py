"""양자화가 출력을 일정하게 미는 양을 재서 뺀다 (bias correction, Nagel et al. 2019).

weight 오차 dW 에 입력의 평균 E[x] 가 곱해진 dW·E[x] 는 장면과 상관없이 늘 같은 값이다. 이 값을 Linear 의 bias 에서 뺀다.
    python -m a2b.shift --model $M --packs $A/packs/av2_train --out means.safetensors
"""
import argparse
import re
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from a2b import heal
from a2b.quant import PARTS, QuantLinear

MLP = r"\.language_model\.layers\.\d+\.mlp\.(gate|up|down)_proj$"
ALL = "kv,qo,lm_head,vision,expert"


def linears(model, low: str) -> dict[str, nn.Module]:
    """The LM MLP and the Linears of the parts in `low`, before or after quantization, by name."""
    parts = [PARTS[p] for ps, _ in heal.parse(low) for p in ps.split(",") if p != "embed"]
    pat = re.compile("|".join([MLP, *parts]))
    return {n: m for n, m in model.named_modules() if isinstance(m, (nn.Linear, QuantLinear)) and pat.search(n)}


class Mean:
    """Mean input per channel. The few tokens with a huge norm (first token) say nothing about the others and are left out."""

    def __init__(self):
        self.total, self.n = 0.0, 0

    def add(self, x: torch.Tensor) -> None:
        x = x.detach().reshape(-1, x.shape[-1]).float()
        norm = x.norm(dim=-1)
        x = x[norm <= 5 * norm.median()]
        self.total, self.n = self.total + x.sum(0), self.n + len(x)


@torch.no_grad()
def outputs(mods: dict[str, nn.Module], means: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """W E[x] of every Linear, without its bias."""
    out = {}
    for n, m in mods.items():
        packed = isinstance(m, QuantLinear)
        mu = means[n].to(m.scale.device if packed else m.weight.device)
        rows = [slice(r, r + 2048) for r in range(0, m.out_features, 2048)]
        out[n] = torch.cat([(m._weight("", m.bits, m.group, torch.float32, r) if packed else m.weight[r].float()) @ mu for r in rows])
    return out


@torch.no_grad()
def correct(mods: dict[str, nn.Module], means, want: dict[str, torch.Tensor]) -> float:
    """Makes the mean input give `want` again. Call it before a LoRA is merged. Returns the mean relative shift it removed."""
    rel = []
    for n, now in outputs(mods, means).items():
        m, d = mods[n], now - want[n]
        if isinstance(m, QuantLinear):
            m.shift = -d
        else:
            m.bias = nn.Parameter(((0 if m.bias is None else m.bias.float()) - d).to(m.weight.dtype), requires_grad=False)
        rel.append((d.norm() / want[n].norm().clamp_min(1e-6)).item())
    return sum(rel) / len(rel)


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m a2b.shift")
    p.add_argument("--model", required=True)
    p.add_argument("--packs", required=True, help="training packs, never the evaluation ones")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--awq", help="scales the weights will be quantized with (then --low too)")
    p.add_argument("--low", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from a2b.data import load_model, load_pack, mirror
    from a2b.evaluate import _sample

    model = load_model(a.model)
    if a.awq:
        from a2b.awq import apply

        print(f"awq: {apply(model, a.awq, a.low)} groups", flush=True)
    stat = {n: Mean() for n in linears(model, f"{ALL}:2")}
    for n, s in stat.items():
        model.get_submodule(n).register_forward_pre_hook(lambda _m, x, s=s: s.add(x[0]))
    files = sorted(Path(a.packs).glob("*.safetensors"))
    for i, f in enumerate(files[:: max(1, len(files) // a.n)][: a.n]):
        pack = load_pack(f)
        for q in (pack, mirror(pack)):  # both, so that no left or right turn ends up in the mean
            _sample(model, q, 1, 1, 0, i)
        print(f"{i + 1}/{a.n} {f.name}", flush=True)
    out = {n: (s.total / s.n).cpu() for n, s in stat.items() if s.n}
    print(f"{len(out)} of {len(stat)} linears seen", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_file(out, a.out)


def load(path: str) -> dict[str, torch.Tensor]:
    return load_file(path)


if __name__ == "__main__":
    main()
