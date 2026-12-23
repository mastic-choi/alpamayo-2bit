"""Alpamayo 1.5의 VLM 부분(vlm.*)만 꺼내 일반 Qwen3-VL-8B 체크포인트로 다시 쓴다 (1 GiB 단위 shard).

`trtedge quantize llm`의 Alpamayo 전용 경로는 alpamayo_r1 패키지(transformers 4.57.1 고정)와 FP16 전체(22GB)
CPU 로드가 필요하다. 이 폴더는 expert를 뺀 일반 Qwen3-VL로 보이게 해서 Edge-LLM이 벤치마크한 경로
(Qwen3-VL-8B INT4 AWQ)로 양자화하게 한다. 양자화 뒤에는 merge_quant_vlm.py가 expert를 다시 합친다.

  python make_qwen3vl_view.py --src models/Alpamayo-1.5-10B --stub models/qwen3vl_stub --dst edgellm/qvl8b
"""
import argparse
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

LIMIT = 1 << 30


def rename(k: str) -> str | None:
    if k.startswith("vlm.lm_head."):
        return k[len("vlm."):]
    if k.startswith("vlm.model."):
        return k[len("vlm."):]
    return None  # expert, action_in_proj, action_out_proj


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--stub", type=Path, required=True)
    p.add_argument("--dst", type=Path, required=True)
    a = p.parse_args()
    a.dst.mkdir(parents=True, exist_ok=True)
    for f in a.stub.iterdir():
        if f.is_file() and f.name != "config.json":
            (a.dst / f.name).write_bytes(f.read_bytes())
    cfg = json.loads((a.stub / "config.json").read_text())
    src_cfg = json.loads((a.src / "config.json").read_text())
    cfg["text_config"]["vocab_size"] = src_cfg["vocab_size"]  # 155,697: trajectory/special tokens included
    (a.dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    wmap, buf, size, n = {}, {}, 0, 0

    def flush():
        nonlocal buf, size, n
        if not buf:
            return
        name = f"model-{n:05d}.safetensors"
        save_file(buf, str(a.dst / name), metadata={"format": "pt"})
        wmap.update({k: name for k in buf})
        buf, size, n = {}, 0, n + 1

    for shard in sorted(a.src.glob("model-*.safetensors")):
        with safe_open(str(shard), "pt") as f:
            for k in f.keys():
                nk = rename(k)
                if nk is None:
                    continue
                t = f.get_tensor(k)
                buf[nk] = t.contiguous()
                size += t.numel() * t.element_size()
                if size >= LIMIT:
                    flush()
    flush()
    (a.dst / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}))
    print(f"{len(wmap)} tensors, {n} shards -> {a.dst}")


if __name__ == "__main__":
    main()
