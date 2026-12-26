"""조건별로 BF16 과 어디서 달라지는지: 장면 종류, 후보 6개의 평균, 크게 빗나간 장면.

    python -m a2b.breakdown --packs <packs/av2> --base bf16.jsonl --hard hard.json cond.jsonl ...
"""
import argparse
import json
from pathlib import Path

import numpy as np

from a2b.metrics import bootstrap_ci


def scene_tags(gt) -> set[str]:
    """gt: [64, 3] 10 Hz ego 좌표 (x 앞, y 왼쪽)."""
    step = np.linalg.norm(np.diff(gt[:, :2], axis=0), axis=1) * 10  # m/s
    v0, v1 = step[:5].mean(), step[-5:].mean()
    tags = set()
    if abs(gt[-1, 1]) > 5:
        tags.add("회전/차로 변경 (옆으로 5m 넘게)")
    if v0 - v1 > 3:
        tags.add("감속 (3 m/s 넘게)")
    if v1 - v0 > 3:
        tags.add("가속 (3 m/s 넘게)")
    if step.max() < 1:
        tags.add("정지")
    return tags or {"직진 정속"}


def load(path):
    return {(r["clip_id"], r["t0_us"]): r for r in map(json.loads, Path(path).read_text().splitlines())}


def ade6(r):
    return r["ade"] if isinstance(r["ade"], list) else [r["ade"]]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--packs", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--hard", required=True)
    p.add_argument("files", nargs="+")
    a = p.parse_args()
    from a2b.data import load_pack

    tags = {}
    for f in sorted(Path(a.packs).glob("*.safetensors")):
        pack = load_pack(f)
        m = pack["meta"]
        tags[(m["clip_id"], m["t0_us"])] = scene_tags(pack["ego_future_xyz"][0, 0].numpy()) | (
            {"어려운 장면"} if f.stem in json.loads(Path(a.hard).read_text()) else set())
    base = load(a.base)
    for path in a.files:
        rows = load(path)
        keys = sorted(rows.keys() & base.keys())
        d = np.array([rows[k]["min_ade_6p4"] - base[k]["min_ade_6p4"] for k in keys])
        print(f"\n## {Path(path).stem} (n={len(keys)}, BF16 과 짝지은 차이, +는 나빠짐)")
        print("| 장면 | n | Δ minADE [95% CI] | Δ 후보 평균 ADE | BF16 → 조건: minADE 2m 초과 |")
        print("|---|---|---|---|---|")
        for tag in ["전체", *sorted({t for v in tags.values() for t in v})]:
            sel = [i for i, k in enumerate(keys) if tag == "전체" or tag in tags[k]]
            if not sel:
                continue
            m, lo, hi = bootstrap_ci(d[sel])
            mean6 = np.mean([np.mean(ade6(rows[keys[i]])) - np.mean(ade6(base[keys[i]])) for i in sel])
            miss = [sum(x[keys[i]]["min_ade_6p4"] > 2 for i in sel) for x in (base, rows)]
            print(f"| {tag} | {len(sel)} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] | {mean6:+.3f} | {miss[0]} → {miss[1]} |")
        print(f"1m 넘게 나빠진 장면 {int((d > 1).sum())}개, 1m 넘게 좋아진 장면 {int((d < -1).sum())}개. 가장 나빠진 5개:")
        for i in np.argsort(-d)[:5]:
            k = keys[i]
            print(f"- {d[i]:+.2f} m ({base[k]['min_ade_6p4']:.2f} → {rows[k]['min_ade_6p4']:.2f}) "
                  f"{', '.join(sorted(tags[k]))} | BF16 CoT: {base[k]['cot'][0]} | {k[0][:8]}")


if __name__ == "__main__":
    main()
