"""Alpamayo 1.5 체크포인트를 TensorRT Edge-LLM이 받는 alpamayo_r1 형식으로 보이게 하는 폴더를 만든다.

Edge-LLM 0.12.2의 exporter는 config.json의 model_type == "alpamayo_r1"만 받는다.
1.5와 R1은 weight 이름, shape, 파라미터 수(11,078,526,194)가 같고 config.json만 다르다
(NVlabs/alpamayo-recipes scripts/convert_checkpoint.py의 to-a1과 같은 변환).
weight는 symlink라 복사하지 않는다. 표준 라이브러리만 쓴다.

  python make_r1_view.py --src models/Alpamayo-1.5-10B --dst edgellm/a15_r1view \
      [--vlm models/qwen3vl_stub]   # gated Cosmos-Reason2-8B 대신 쓸 Qwen3-VL-8B 구조 폴더
"""
import argparse
import json
from pathlib import Path

def remap(obj):
    if isinstance(obj, dict):
        return {k: (v.replace("alpamayo1_5.", "alpamayo_r1.", 1)
                    if k == "_target_" and isinstance(v, str) else remap(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [remap(v) for v in obj]
    return obj


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--dst", type=Path, required=True)
    p.add_argument("--vlm", help="vlm_name_or_path override (text backbone config/tokenizer source)")
    a = p.parse_args()
    cfg = json.loads((a.src / "config.json").read_text())
    assert cfg["model_type"] == "alpamayo1_5", cfg["model_type"]
    out = remap(cfg)
    out["model_type"] = "alpamayo_r1"
    out["architectures"] = ["AlpamayoR1"]
    if a.vlm:
        out["vlm_name_or_path"] = a.vlm
    a.dst.mkdir(parents=True, exist_ok=True)
    for f in a.src.iterdir():
        t = a.dst / f.name
        if f.name != "config.json" and not t.exists():
            t.symlink_to(f.resolve())
    (a.dst / "config.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"{a.src} -> {a.dst}: model_type alpamayo1_5 -> alpamayo_r1, vlm={out.get('vlm_name_or_path')}")


if __name__ == "__main__":
    main()
