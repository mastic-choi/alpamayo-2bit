"""장면 1개, 후보 1개의 시간: BF16, MLP 2-bit (forward 마다 PyTorch 로 풀기), MLP 2-bit (kernel), 거기서 이미지 토큰 50%.

    python -m a2b.latency --model $M --pack <pack.safetensors> --out results/latency/a5000.json
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F


@torch.no_grad()
def _check(device="cuda"):
    from a2b.kernel import KernelLinear
    from a2b.quant import QuantLinear, round_int8

    # MLP, attention/vision with bias, vision fc2 (group 16), lm_head
    for bits, group, inp, out, bias in ((2, 32, 512, 96, False), (4, 128, 512, 96, False), (2, 32, 1152, 96, True),
                                        (4, 128, 4304, 96, True), (4, 128, 512, 20000, False), (2, 32, 512, 20000, False)):
        lin = torch.nn.Linear(inp, out, bias=bias, device=device, dtype=torch.bfloat16)
        q = QuantLinear.from_linear(lin, bits, group, 4, 8)
        torch.nn.init.normal_(q.lora_B, std=0.01)
        k = KernelLinear(q)
        for shape in ((1, 1, inp), (1, 3, inp)):
            x = torch.randn(shape, device=device, dtype=torch.bfloat16)
            a, b = k(x).float(), q(x).float()
            assert a.shape == b.shape and (a - b).norm() / b.norm() < 1e-2, (bits, out, shape)
            k.int8 = True
            a, b = k(x).float(), (q(round_int8(x)) + q._add_lora(x, 0) - q._add_lora(round_int8(x), 0)).float()
            k.int8 = False
            assert a.shape == b.shape and (a - b).norm() / b.norm() < 2e-2, ("int8", bits, out, shape, float((a - b).norm() / b.norm()))
    print("kernel check ok", flush=True)


def timer(model, pack, reps: int = 10):
    """measure(label) -> median ms per stage over `reps` runs of one candidate."""
    from a2b.evaluate import _sample

    calls, start = [], []

    def pre(*_):
        torch.cuda.synchronize()
        start.append(time.perf_counter())

    def post(name):
        def hook(*_):
            torch.cuda.synchronize()
            calls.append((name, (time.perf_counter() - start.pop()) * 1000))
        return hook

    for name, mod in (("vision", model.vlm.model.visual), ("llm", model.vlm.model.language_model)):
        mod.register_forward_pre_hook(pre)
        mod.register_forward_hook(post(name))

    def measure(label):
        rows = []
        for i in range(reps + 2):  # 처음 2번은 버린다
            calls.clear()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _, cots, _ = _sample(model, pack, 1, 1, 0, 0)
            torch.cuda.synchronize()
            total = (time.perf_counter() - t0) * 1000
            llm = [ms for n, ms in calls if n == "llm"]
            vision = sum(ms for n, ms in calls if n == "vision")
            row = {"total": total, "vision": vision, "prefill": llm[0] - 0, "decode_per_token": statistics.mean(llm[1:]),
                   "decode": sum(llm[1:]), "rest": total - vision - sum(llm)}
            if i >= 2:
                rows.append(row)
        med = {k: round(statistics.median(r[k] for r in rows), 2) for k in rows[0]}
        med.update(tokens=len(llm) - 1, cot=cots[0], peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
        print(label, med, flush=True)
        torch.cuda.reset_peak_memory_stats()
        return med

    return measure


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--pack", required=True)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from a2b.data import load_model, load_pack
    from a2b.evaluate import _layers
    from a2b.kernel import use_kernel
    from a2b.quant import quantize_layers

    _check()
    model = load_model(a.model)
    pack = load_pack(Path(a.pack))
    measure = timer(model, pack, a.reps)
    result = {"gpu": torch.cuda.get_device_name(0), "bf16": measure("bf16")}
    quantize_layers(_layers(model), "w2", lora_r=0)
    result["w2_pytorch"] = measure("w2_pytorch")
    print("kernel modules", use_kernel(_layers(model)), flush=True)
    torch.cuda.empty_cache()
    result["w2_kernel"] = measure("w2_kernel")
    from a2b.prune import install

    state = install(model, "temporal", 0.5)
    result["w2_kernel_temporal50"] = measure("w2_kernel_temporal50")
    state["mode"] = "random"  # no selection cost
    result["w2_kernel_random50"] = measure("w2_kernel_random50")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
