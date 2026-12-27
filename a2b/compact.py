"""고른 bit 조합을 폴더 하나로 저장하고, 원본 BF16 을 거치지 않고 바로 불러온다. 보드에는 이 폴더와 코드만 있으면 된다.

    python -m a2b.compact save --model $M --low "kv,qo:4;vision:4;lm_head:4;embed:4;expert:2" --lora LORA --out DIR
    python -m a2b.compact demo --dir DIR --packs PACKS --cap-gib 6.5 --prune temporal

DIR: packed*.safetensors (2/4/8-bit), rest.safetensors (norm, bias 등 BF16), lora.safetensors, compact.json, config.json, vlm/ (tokenizer)
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from a2b import heal
from a2b.quant import (QuantEmbedding, QuantLinear, load_lora_state_dict, load_packed, make_skeleton, quantize_layers,
                       quantize_named, save_packed)

BUFFERS = ("qweight", "scale", "zero")


def _small_files(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.suffix in (".json", ".txt", ".jinja") and not f.name.endswith(".index.json"):
            shutil.copyfile(f, dst / f.name)
    if (src / "LICENSE").exists():
        shutil.copyfile(src / "LICENSE", dst / "LICENSE")


def rest_state(model) -> dict[str, torch.Tensor]:
    """Everything the packed file does not hold: norms, biases, patch embedding, parts left in BF16."""
    packed = {f"{n}.{b}" for n, m in model.named_modules() if isinstance(m, (QuantLinear, QuantEmbedding)) for b in BUFFERS}
    return {k: t for k, t in model.state_dict().items() if k not in packed}


def save(model_dir: str, low: str, lora: str | None, out: str, awq: str | None = None) -> None:
    from a2b.data import load_model

    out = Path(out)
    assert not (out / "compact.json").exists(), f"{out} already holds a model"
    _small_files(Path(model_dir), out)
    _small_files(Path(json.loads((Path(model_dir) / "config.json").read_text())["vlm_name_or_path"]), out / "vlm")
    model = load_model(model_dir)
    layers = model.vlm.model.language_model.layers
    if awq:  # ends up in the packed weights and the norms of rest.safetensors, so load needs nothing
        from a2b.awq import apply

        print(f"awq: {apply(model, awq, low)} groups", flush=True)
    quantize_layers(layers, "w2", lora_r=0)
    for parts, bits in heal.parse(low):
        quantize_named(model, parts, bits=bits)
    save_packed(layers, out / "packed.safetensors", model)
    save_file({k: t.detach().cpu().clone().contiguous() for k, t in rest_state(model).items()}, str(out / "rest.safetensors"))
    if lora:
        save_file({k: t.to(torch.bfloat16) for k, t in load_file(lora).items()}, str(out / "lora.safetensors"))
    (out / "compact.json").write_text(json.dumps({"mlp": "w2", "low": low, "lora": bool(lora), "awq": bool(awq)}))  # last: marks a complete folder
    for f in sorted(out.glob("*.safetensors")):
        print(f"{f.name} {f.stat().st_size / 2**30:.3f} GiB", flush=True)


def load(path: str, device: str = "cuda", kernel: bool = True):
    from accelerate.utils import set_module_tensor_to_device

    from a2b.evaluate import _empty_model

    path = Path(path)
    meta = json.loads((path / "compact.json").read_text())
    model = _empty_model(str(path), str(path / "vlm"))
    layers = model.vlm.model.language_model.layers
    make_skeleton(layers, meta["mlp"], lora_r=32 if meta["lora"] else 0, device=device)
    for parts, bits in heal.parse(meta["low"]):
        quantize_named(model, parts, skeleton=True, device=device, bits=bits)
    load_packed(layers, path / "packed.safetensors", device, model)
    if meta["lora"]:
        sd = load_file(path / "lora.safetensors")
        load_lora_state_dict(layers, {k: t for k, t in sd.items() if not k.startswith("M.")})
        heal.attach(model, sd)
    with safe_open(str(path / "rest.safetensors"), framework="pt", device=device) as f:
        for k in f.keys():
            t = f.get_tensor(k)
            set_module_tensor_to_device(model, k, device, value=t, dtype=t.dtype)
    for n, _ in list(model.named_buffers()):
        set_module_tensor_to_device(model, n, device)
    left = [n for n, t in [*model.named_parameters(), *model.named_buffers()] if t.is_meta]
    assert not left, f"not in the folder: {left[:5]}"
    if kernel:
        from a2b.kernel import use_kernel

        print("kernel modules", use_kernel(model), flush=True)
    torch.cuda.empty_cache()
    return model


def demo(a: argparse.Namespace) -> None:
    """메모리 한도 안에서 후보 1개씩. 한도는 PyTorch 몫이고 CUDA context 는 따로 든다 (process_gib 에는 들어 있다)."""
    from a2b.data import load_pack
    from a2b.evaluate import _gpu_mem_of_this_pid, _mark_phases, _pack_files, _row, _sample, _Timeline
    from a2b.latency import timer

    gib = 2**30
    torch.cuda.set_per_process_memory_fraction(a.cap_gib * gib / torch.cuda.get_device_properties(0).total_memory)
    tl = _Timeline()
    tl.start()
    model = load(a.dir)
    if a.int8:
        from a2b.kernel import use_int8

        print(f"integer kernel: {use_int8(model, a.int8 == 'all')} linears", flush=True)
    tl.phase = "idle"
    _mark_phases(model, tl)
    rep = {"cap_gib": a.cap_gib, "int8": a.int8, "prune": a.prune, "keep": a.keep if a.prune else 1.0,
           "weights_gib": sum(t.numel() * t.element_size() for t in [*model.parameters(), *model.buffers()]) / gib,
           "load_peak_gib": torch.cuda.max_memory_allocated() / gib}
    print(json.dumps(rep), flush=True)
    torch.cuda.reset_peak_memory_stats()
    if a.prune:
        from a2b.prune import install

        install(model, a.prune, a.keep)
    rep["samples"] = []
    for idx, f in enumerate(_pack_files(a.packs)[: a.n]):
        pack = load_pack(f)
        t = time.time()
        xy, cots, anchor = _sample(model, pack, 1, 1, 0, idx)
        row = _row(pack, xy, cots, anchor, "compact", 1, time.time() - t)
        tl.phase = "idle"
        rep["samples"].append({k: row[k] for k in ("clip_id", "t0_us", "min_ade_6p4", "cot_fail", "cot", "sec")})
        print(f"{f.name} minADE={row['min_ade_6p4']:.3f} {row['sec']:.1f}s {cots[0]}", flush=True)
    tl.stop()
    mib = _gpu_mem_of_this_pid()
    rep.update(peak_gib=torch.cuda.max_memory_allocated() / gib, reserved_gib=torch.cuda.max_memory_reserved() / gib,
               process_gib=mib / 1024 if mib else None)
    print(json.dumps({k: v for k, v in rep.items() if k != "samples"}), flush=True)
    rep["timeline"] = tl.rows

    def write():
        if a.report:
            Path(a.report).parent.mkdir(parents=True, exist_ok=True)
            Path(a.report).write_text(json.dumps(rep, indent=1, ensure_ascii=False))

    write()  # keep the memory numbers if the timing below fails
    measure = timer(model, load_pack(_pack_files(a.packs)[0]))
    rep["latency_ms"] = measure("latency")
    model.diffusion.num_inference_steps = 5
    rep["latency_ms_5steps"] = measure("latency, 5 diffusion steps")
    write()


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m a2b.compact")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("save")
    s.add_argument("--model", required=True)
    s.add_argument("--low", required=True, help="MLP 밖의 bit (a2b/heal.py)")
    s.add_argument("--lora")
    s.add_argument("--awq", help="scales the LoRA was trained with")
    s.add_argument("--out", required=True)
    d = sub.add_parser("demo")
    d.add_argument("--dir", required=True)
    d.add_argument("--packs", required=True)
    d.add_argument("--n", type=int, default=5)
    d.add_argument("--cap-gib", type=float, default=6.5)
    d.add_argument("--prune", choices=["temporal", "random"])
    d.add_argument("--keep", type=float, default=0.5)
    d.add_argument("--int8", choices=["llm", "all"], help="compute in integers (2/4-bit weight x INT8 input); all: the vision tower too")
    d.add_argument("--report")
    a = p.parse_args()
    save(a.model, a.low, a.lora, a.out, a.awq) if a.cmd == "save" else demo(a)


if __name__ == "__main__":
    main()
