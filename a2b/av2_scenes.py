"""Difficulty from GT only, hard subset, picked scenes and the AV2 summary (CPU).
    python -m a2b.av2_scenes pick   --packs packs/av2 --res results/av2     # needs results/av2/{bf16,w2,w2_lora}.jsonl
    python -m a2b.av2_scenes report --packs packs/av2 --res results/av2     # results/av2/summary.md
The picked scenes are SELECTED examples (hard by GT, quantized models close to bf16 and GT); say so wherever shown."""
import argparse
import json
from pathlib import Path

import numpy as np

from a2b.data import load_pack
from a2b.evaluate import _fmt, _label, summary_text
from a2b.metrics import bootstrap_ci

DT = 0.1
CONDS = ("bf16", "w2", "w2_lora")
KINDS = ("turn", "curvature", "stop", "lane_change")


def difficulty(hist_xyz: np.ndarray, fut_xyz: np.ndarray, fut_rot: np.ndarray) -> dict[str, float]:
    """turn: max |heading change| [deg]; curvature: max |heading change over 1 s| / max(distance over 1 s, 2 m) [1/m];
    stop: speed at t0 minus lowest future speed [m/s]; lane_change: max |lateral offset| [m] in the ego frame at t0."""
    yaw = np.unwrap(np.arctan2(fut_rot[:, 1, 0], fut_rot[:, 0, 0]))
    xy = np.concatenate([[[0.0, 0.0]], fut_xyz[:, :2]])
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    v0 = np.linalg.norm(hist_xyz[-1, :2] - hist_xyz[-2, :2]) / DT
    dyaw = np.abs(yaw[10:] - yaw[:-10])
    dist = np.convolve(step, np.ones(10), "valid")[1:]  # path length of the same 1 s windows
    return {"turn": float(np.degrees(np.abs(yaw).max())), "curvature": float((dyaw / np.maximum(dist, 2.0)).max()),
            "stop": float(v0 - (step / DT).min()), "lane_change": float(np.abs(fut_xyz[:, 1]).max())}


def load_all(packs: str) -> dict[tuple[str, int], dict]:
    out = {}
    for f in sorted(Path(packs).glob("*.safetensors")):
        p = load_pack(f)
        out[(p["meta"]["clip_id"], p["meta"]["t0_us"])] = difficulty(
            p["ego_history_xyz"][0, 0].numpy(), p["ego_future_xyz"][0, 0].numpy(), p["ego_future_rot"][0, 0].numpy())
    return out


def hard_keys(diff: dict) -> dict[tuple[str, int], list[str]]:
    """Samples in the top 25% (>= 75th percentile) of any difficulty measure -> the measures they are hard in."""
    thr = {k: np.quantile([d[k] for d in diff.values()], 0.75) for k in KINDS}
    hard = {key: [k for k in KINDS if d[k] >= thr[k]] for key, d in diff.items()}
    return {key: v for key, v in hard.items() if v}


def _ades(res: Path, field: str = "min_ade_6p4") -> dict[str, dict]:
    return {c: {(r["clip_id"], r["t0_us"]): r[field] for r in map(json.loads, (res / f"{c}.jsonl").read_text().splitlines())}
            for c in CONDS}


def _gt_visible(a: argparse.Namespace, key) -> float:
    """Fraction of the 64 GT points (on the ground) that project inside the ring_front_center image."""
    from a2b.av2_figs import Rig

    gt = load_pack(Path(a.packs) / f"{key[0]}_{key[1]}.safetensors")["ego_future_xyz"][0, 0].numpy().copy()
    gt[:, 2] = 0
    return float(Rig(Path(a.data), key[0]).visible(gt).mean())


def pick(a: argparse.Namespace) -> None:
    res = Path(a.res)
    diff = load_all(a.packs)
    hard = hard_keys(diff)
    ade = _ades(res)
    keys = sorted(hard.keys() & ade["bf16"].keys() & ade["w2"].keys() & ade["w2_lora"].keys())
    # selected examples must be readable: w2 and w2+LoRA within `tol` m of bf16, and the GT path in the front camera
    keys = [k for k in keys if max(abs(ade["w2"][k] - ade["bf16"][k]), abs(ade["w2_lora"][k] - ade["bf16"][k])) <= a.tol]
    keys = [k for k in keys if _gt_visible(a, k) >= 0.5]
    pct = {k: {key: float((np.array([d[k] for d in diff.values()]) <= diff[key][k]).mean()) for key in keys} for k in KINDS}

    def score(key):  # quantized close to GT and to bf16
        b, w, wl = (ade[c][key] for c in CONDS)
        return max(w, wl) + max(abs(w - b), abs(wl - b))

    chosen, per_kind = [], dict.fromkeys(KINDS, 0)
    for key in sorted(keys, key=score):
        main = max(hard[key], key=lambda k: pct[k][key])  # the measure this sample is most extreme in
        if per_kind[main] < a.n // 2:  # keep the set varied
            chosen.append((key, main))
            per_kind[main] += 1
        if len(chosen) == a.n:
            break
    picked = [{
        "scene": f"{c}_{t}", "clip_id": c, "t0_us": t, "hard_in": hard[(c, t)], "main": main,
        "difficulty": diff[(c, t)], "percentile": {k: pct[k][(c, t)] for k in KINDS},
        "min_ade_6p4": {k: ade[k][(c, t)] for k in CONDS}, "score": score((c, t)),
        "why": f"hard ({', '.join(hard[(c, t)])}); minADE bf16 {ade['bf16'][(c, t)]:.2f}, w2 {ade['w2'][(c, t)]:.2f}, "
               f"w2+LoRA {ade['w2_lora'][(c, t)]:.2f} m (low and close to each other among {len(keys)} hard samples)",
    } for (c, t), main in chosen]
    (res / "picked.json").write_text(json.dumps({
        "rule": "hard = top 25% on any of turn, curvature, stop, lane_change (GT only); picked = hard samples with the lowest "
                "max(w2, w2+LoRA minADE) + max |minADE - bf16|, at most n/2 per main measure; |minADE - bf16| <= tol for w2 and "
                "w2+LoRA and at least half of the GT path inside the front camera image. Selected examples, not random.",
        "n_all": len(diff), "n_hard": len(hard), "picked": picked}, indent=1))
    (res / "hard.json").write_text(json.dumps([f"{c}_{t}" for c, t in sorted(hard)]))
    (res / "traj").mkdir(exist_ok=True)
    (res / "traj/scenes.json").write_text(json.dumps([p["scene"] for p in picked]))
    for p in picked:
        print(p["scene"], p["why"])


def _table(rows_by_cond: dict[str, dict], keys: list) -> list[str]:
    out = ["| cond | n | minADE@6.4 mean [95% CI] | minADE@5 mean [95% CI] | Δ minADE@6.4 vs bf16 [95% CI] |", "|---|---|---|---|---|"]
    for c, rows in rows_by_cond.items():
        v = lambda f: [rows[k][f] for k in keys]  # noqa: E731
        d = _fmt([rows[k]["min_ade_6p4"] - rows_by_cond["bf16"][k]["min_ade_6p4"] for k in keys]) if c != "bf16" else "-"
        out.append(f"| {c} | {len(keys)} | {_fmt(v('min_ade_6p4'))} | {_fmt(v('min_ade_5'))} | {d} |")
    return out


def report(a: argparse.Namespace) -> None:
    res = Path(a.res)
    files = sorted(p for p in res.glob("*.jsonl") if not p.name.startswith("cot_"))
    rows = {}
    for p in files:
        if p.name.startswith("nll_") or p.name.startswith("cot_"):
            continue
        r = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        if r:
            rows[_label(r[0])] = {(x["clip_id"], x["t0_us"]): x for x in r}
    order = [c for c in ("bf16", "w2", "w2+lora", "deploy_int8+lora") if c in rows]
    rows = {c: rows[c] for c in order}
    allk = sorted(set.intersection(*(set(r) for r in rows.values())))
    hard = hard_keys(load_all(a.packs))
    hk = [k for k in allk if k in hard]
    text = ["## All AV2 samples", "", summary_text([str(p) for p in files]), "",
            f"## Hard subset (top 25% on any of turn, curvature, stop, lane_change; n = {len(hk)} of {len(allk)})", ""]
    text += _table(rows, hk)
    text += ["", "## Easy remainder", ""] + _table(rows, [k for k in allk if k not in hard])
    (res / "summary.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["pick", "report"])
    p.add_argument("--packs", required=True)
    p.add_argument("--res", required=True)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--data", help="AV2 data root (pick: GT visibility in the front camera)")
    p.add_argument("--tol", type=float, default=0.15, help="pick: max |minADE - bf16| of w2 and w2+LoRA [m]")
    a = p.parse_args()
    {"pick": pick, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
