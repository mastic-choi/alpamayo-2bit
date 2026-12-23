"""양자화된 Qwen3-VL(ModelOpt 출력)에 Alpamayo 1.5의 expert, action 모듈을 다시 합쳐 alpamayo_r1 형식 체크포인트를 만든다.

  python merge_quant_vlm.py --quant q4 --orig models/Alpamayo-1.5-10B --r1view a15_r1view --dst a15_r1_int4

키 이름: model.* , lm_head.* -> vlm.model.* , vlm.lm_head.*  (expert.*, action_*는 원본 그대로, BF16)
hf_quant_config.json의 exclude_modules도 같은 접두어를 붙인다.
"""
import argparse
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

LIMIT = 1 << 30
KEEP = ("expert.", "action_in_proj.", "action_out_proj.")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--quant", type=Path, required=True)
    p.add_argument("--orig", type=Path, required=True)
    p.add_argument("--r1view", type=Path, required=True)
    p.add_argument("--dst", type=Path, required=True)
    a = p.parse_args()
    a.dst.mkdir(parents=True, exist_ok=True)
    wmap, buf, size, n = {}, {}, 0, 0

    def flush():
        nonlocal buf, size, n
        if buf:
            name = f"model-{n:05d}.safetensors"
            save_file(buf, str(a.dst / name), metadata={"format": "pt"})
            wmap.update({k: name for k in buf})
            buf, size, n = {}, 0, n + 1

    def add(k, t):
        nonlocal size
        buf[k] = t.contiguous()
        size += t.numel() * t.element_size()
        if size >= LIMIT:
            flush()

    for shard in sorted(a.quant.glob("*.safetensors")):
        with safe_open(str(shard), "pt") as f:
            for k in f.keys():
                add("vlm." + k, f.get_tensor(k))
    for shard in sorted(a.orig.glob("model-*.safetensors")):
        with safe_open(str(shard), "pt") as f:
            for k in f.keys():
                if k.startswith(KEEP):
                    add(k, f.get_tensor(k))
    flush()
    (a.dst / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}))

    cfg = json.loads((a.r1view / "config.json").read_text())
    qc = a.quant / "hf_quant_config.json"
    if qc.exists():
        q = json.loads(qc.read_text())
        qq = q.get("quantization", q)
        if "exclude_modules" in qq:
            ex = qq["exclude_modules"]  # keep the bare names too: the loader strips the vlm. prefix before matching
            qq["exclude_modules"] = ex + [("vlm." + m) for m in ex if not m.startswith(("*", "vlm."))]
        (a.dst / "hf_quant_config.json").write_text(json.dumps(q, indent=2))
    qcfg = json.loads((a.quant / "config.json").read_text()).get("quantization_config")
    if qcfg:
        cfg["quantization_config"] = qcfg
    (a.dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"{len(wmap)} tensors -> {a.dst}")


if __name__ == "__main__":
    main()
