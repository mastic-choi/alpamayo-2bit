"""원본보다 가장 많이 나빠진 장면을 고르고 그린다 (CPU). 그림에 Argoverse 2 영상이 들어간다 (CC BY-NC-SA 4.0).

    python -m a2b.worst pick --base bf16.jsonl --runs w2_all4.jsonl w2_all2.jsonl --n 4 --out scenes.json
    python -m a2b.worst draw --scenes scenes.json --traj bf16=a.npz "mixed=b.npz" --data $A/data/av2 --out DIR
"""
import argparse
import json
from pathlib import Path

import numpy as np

COLORS = ("tab:blue", "tab:green", "tab:red", "tab:orange")


def pick_worst(base: dict, runs: dict[str, dict], n: int) -> dict[str, str]:
    """{scene: run it is among the n worst of}, by minADE minus the base's; a scene is listed once."""
    out = {}
    for name, r in runs.items():
        delta = sorted(((r[k] - base[k], k) for k in r if k in base and k not in out), reverse=True)
        for _, k in delta[:n]:
            out[k] = name
    return out


def add_healed(old: dict[str, str], new: dict[str, str]) -> dict[str, str]:
    """Worst scenes before healing, then those after it; a scene in both is listed once and says so."""
    out = {k: f"{v} before healing" for k, v in old.items()}
    for k, v in new.items():
        out[k] = f"{out[k]} and {v} after healing" if k in out else f"{v} after healing"
    return out


def pick(a) -> None:
    load = lambda p: {f"{r['clip_id']}_{r['t0_us']}": r["min_ade_6p4"] for r in map(json.loads, Path(p).read_text().splitlines())}
    base, runs = load(a.base), {Path(p).stem: load(p) for p in a.runs}
    assert all(r.keys() == base.keys() for r in runs.values()), "unfinished evaluation"
    got = pick_worst(base, runs, a.n)
    if a.old:
        old = json.loads(Path(a.old).read_text())
        got = add_healed({k: v for k, v in old.items() if v == a.old_run}, got)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(list(got)))
    Path(a.out).with_suffix(".why.json").write_text(json.dumps(got, indent=1))
    print(json.dumps(got, indent=1))


def draw(a) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    from a2b.av2_figs import ATTR, CAM, Rig
    from a2b.camera_figs import _dense, _xyz
    from a2b.metrics import ade

    root, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scenes, why = json.loads(Path(a.scenes).read_text()), json.loads(Path(a.scenes).with_suffix(".why.json").read_text())
    tr = {}
    for spec in a.traj:
        name, path = spec.split("=", 1)
        z = np.load(path)
        assert [str(s) for s in z["scenes"]] == scenes, path
        tr[name] = (z["pred_xy"], json.loads(Path(path).with_suffix(".json").read_text())["cot"], z["gt_xyz"], z["hist_xyz"])
    for i, s in enumerate(scenes):
        log, t0 = s.rsplit("_", 1)
        jpgs = {int(f.stem): f for f in (root / log / "sensors" / CAM).glob("*.jpg")}
        img = Image.open(jpgs[min(jpgs, key=lambda t: abs(t - int(t0) * 1000))]).convert("RGB")
        rig = Rig(root, log)
        gt, hist = next(iter(tr.values()))[2][i][:, :2], next(iter(tr.values()))[3][i][:, :2]
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 10), gridspec_kw={"width_ratios": [1.05, 1]})
        ax.imshow(img)
        lines, text = [("ground truth", gt, "black")], []
        for (name, (pred, cot, _, _)), color in zip(tr.items(), COLORS):
            e = ade(pred[i], gt)
            b = int(e.argmin())
            for p in pred[i]:
                bx.plot(-p[:, 1], p[:, 0], color=color, lw=1, alpha=0.3)
            lines.append((f"{name}: minADE {e[b]:.2f} m", pred[i][b], color))
            text.append((f"{name}: {cot[i][b].strip()[:150]}", color))
        for k, (label, xy, color) in enumerate(lines):
            px = rig.project(_xyz(_dense(xy)))
            style = dict(color="white" if k == 0 else color, lw=3 if k == 0 else 4, ls="--" if k == 0 else "-")
            ax.plot(px[:, 0], px[:, 1], **style)
            bx.plot(-xy[:, 1], xy[:, 0], color=color, lw=3, ls="--" if k == 0 else "-", label=label)
            bx.plot(-xy[9::10, 1], xy[9::10, 0], "o", color=color, ms=5)
        ax.set(xlim=(0, img.width), ylim=(img.height, 0))
        ax.axis("off")
        bx.plot(-hist[:, 1], hist[:, 0], color="gray", lw=2, label="past 1.5 s")
        bx.plot(0, 0, "k^", ms=10)
        bx.set_aspect("equal", adjustable="datalim")
        bx.grid(alpha=0.3)
        bx.set(xlabel="left  <-  lateral [m]  ->  right", ylabel="forward [m]", title="bird's-eye view (thick = best of 6, dots every 1 s)")
        bx.legend(fontsize=11, loc="best")
        fig.suptitle(f"#{i + 1}  among the worst of {why[s]}   ({log[:8]})", fontsize=14)
        for k, (line, color) in enumerate(text):
            fig.text(0.02, 0.065 - 0.02 * k, line, color=color, fontsize=11)
        fig.text(0.98, 0.005, ATTR + "  |  worst cases, selected", ha="right", fontsize=8, color="dimgray")
        fig.subplots_adjust(0.01, 0.13, 0.98, 0.93, 0.08)
        fig.savefig(out / f"worst_{i + 1}.png", dpi=90)
        plt.close(fig)
        print(out / f"worst_{i + 1}.png", [x[0] for x in lines[1:]], flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("pick")
    s.add_argument("--base", required=True)
    s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--n", type=int, default=4)
    s.add_argument("--old", help=".why.json of the scenes picked before healing, to draw them again")
    s.add_argument("--old-run", help="only the old scenes picked for this run")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=pick)
    s = sub.add_parser("draw")
    s.add_argument("--scenes", required=True)
    s.add_argument("--traj", nargs="+", required=True, help="label=file.npz from a2b.evaluate traj")
    s.add_argument("--data", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=draw)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
