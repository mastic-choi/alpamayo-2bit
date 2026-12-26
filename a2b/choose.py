"""부분별 2-bit 결과로 bit 를 정한다: w2 대비 minADE 평균이 0.1 m 넘게 나빠지지 않으면 2-bit, 아니면 4-bit.
expert 는 학습에 쓰는 KV/CoT loss 로 회복할 수 없어서, 넘으면 8-bit 로 둔다.

    python -m a2b.choose results/low_bits [_awq]   (_awq: AWQ 배율을 쓴 결과로 정한다. expert 는 AWQ 없는 결과를 쓴다)
"""
import json
import sys
from pathlib import Path

import numpy as np

LIMIT = 0.1


def load(path):
    return {(r["clip_id"], r["t0_us"]): r["min_ade_6p4"] for r in map(json.loads, Path(path).read_text().splitlines())}


def choose(delta: dict) -> str:
    bits = {k: 2 if v <= LIMIT else 4 for k, v in delta.items()}
    if delta["expert"] > LIMIT:
        bits["expert"] = 8
    return (f"kv,qo:{bits['attn']};vision:{bits['vision']};lm_head:{bits['embhead']};"
            f"embed:{bits['embhead']};expert:{bits['expert']}")


def main() -> None:
    out = Path(sys.argv[1])
    awq = sys.argv[2] if len(sys.argv) > 2 else ""
    delta = {}
    for part in ("attn", "vision", "expert", "embhead"):
        suffix = "" if part == "expert" else awq
        base = load(out / f"w2{suffix}.jsonl")
        rows = load(out / f"w2_{part}2{suffix}.jsonl")
        assert len(rows) >= 100, f"{part}: {len(rows)} samples"
        delta[part] = float(np.mean([rows[k] - base[k] for k in rows]))
        print(f"{part} 2-bit: delta minADE vs w2 {delta[part]:+.3f} m", file=sys.stderr)
    print(choose(delta))


if __name__ == "__main__":
    assert choose({"attn": 0.0, "vision": 0.5, "expert": 0.3, "embhead": -0.1}) == \
        "kv,qo:2;vision:4;lm_head:2;embed:2;expert:8"
    main()
