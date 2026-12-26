"""원본보다 가장 많이 나빠진 장면을 고르고 그린다 (CPU). 그림에 Argoverse 2 영상이 들어간다 (CC BY-NC-SA 4.0).

    python -m a2b.worst pick --base bf16.jsonl --runs w2_all4.jsonl w2_all2.jsonl --n 4 --out scenes.json
    python -m a2b.worst draw --scenes scenes.json --traj bf16=a.npz "mixed=b.npz" --data $A/data/av2 --out DIR
    python -m a2b.worst video ...same as draw...   worst_N.mp4: the real drive from -1.5 s to +6.4 s with the paths predicted at t = 0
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


def _load(a) -> tuple[list[str], dict, dict]:
    scenes, reasons = json.loads(Path(a.scenes).read_text()), Path(a.scenes).with_suffix(".why.json")
    picked = json.loads(reasons.read_text()) if reasons.exists() else {}
    why = {s: f"among the worst of {picked[s]}" if s in picked else "random scene, not selected" for s in scenes}
    tr = {}
    for spec in a.traj:
        name, path = spec.split("=", 1)
        z = np.load(path)
        assert [str(s) for s in z["scenes"]] == scenes, path
        tr[name] = (z["pred_xy"], json.loads(Path(path).with_suffix(".json").read_text())["cot"], z["gt_xyz"], z["hist_xyz"])
    return scenes, why, tr


def carry(xyz: np.ndarray, r0, p0: np.ndarray, r, p: np.ndarray) -> np.ndarray:
    """Points in the car frame at pose (r0, p0) -> the same world points in the car frame at pose (r, p)."""
    return r.inv().apply(r0.apply(xyz) + p0 - p)


def right_offset(xy: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Signed distance [m] of each point from the driven path, + = right of it."""
    path = [np.zeros(2)]
    for q in gt:  # points of a standing car have no direction: keep one every 0.5 m
        if np.linalg.norm(q - path[-1]) >= 0.5:
            path.append(q)
    path = np.array(path if len(path) > 1 else [[0.0, 0], [1, 0]])  # never moved: straight ahead
    j = np.linalg.norm(xy[:, None] - path[None], axis=-1).argmin(1)
    d = path[np.minimum(j + 1, len(path) - 1)] - path[np.maximum(j - 1, 0)]
    v = xy - path[j]
    return (d[:, 1] * v[:, 0] - d[:, 0] * v[:, 1]) / (np.linalg.norm(d, axis=1) + 1e-9)


def offsets(path) -> np.ndarray:
    """[scenes, 3]: right offset at 1, 2, 3 s, median over the candidates."""
    z = np.load(path)
    return np.array([np.median([right_offset(c, g[:, :2])[[9, 19, 29]] for c in p], 0) for p, g in zip(z["pred_xy"], z["gt_xyz"])])


def model_lean(path: str) -> float:
    """Metres to the right at 3 s that stay when the scene is mirrored."""
    return float((offsets(path) + offsets(path.replace(".npz", "_mirror.npz")))[:, 2].mean() / 2)


def bias(a) -> None:
    from a2b.metrics import bootstrap_ci

    base = None
    for spec in a.traj:
        name, path = spec.split("=", 1)
        off = offsets(path)
        base = off if base is None else base
        m, lo, hi = bootstrap_ci((off - base)[:, 2])
        print(f"{name}: right offset at 1/2/3 s {off.mean(0).round(2)} m (median {np.median(off, 0).round(2)}), scenes right at 3 s {(off[:, 2] > 0).sum()}/{len(off)}, "
              f"3 s minus first {m:+.2f} [{lo:+.2f}, {hi:+.2f}]", flush=True)
        flipped = Path(path).with_name(Path(path).stem + "_mirror.npz")
        if flipped.exists():  # what the scene causes changes sides in the mirror, what the model causes does not
            own, scene = (off + offsets(flipped))[:, 2] / 2, (off - offsets(flipped))[:, 2] / 2
            m, lo, hi = bootstrap_ci(own)
            print(f"  mirrored: from the model {m:+.2f} [{lo:+.2f}, {hi:+.2f}] m, from the scenes {scene.mean():+.2f} m at 3 s", flush=True)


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
    scenes, why, tr = _load(a)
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
        fig.suptitle(f"#{i + 1}  {why[s]}   ({log[:8]})", fontsize=14)
        for k, (line, color) in enumerate(text):
            fig.text(0.02, 0.065 - 0.02 * k, line, color=color, fontsize=11)
        fig.text(0.98, 0.005, ATTR, ha="right", fontsize=8, color="dimgray")
        fig.subplots_adjust(0.01, 0.13, 0.98, 0.93, 0.08)
        fig.savefig(out / f"worst_{i + 1}.png", dpi=90)
        plt.close(fig)
        print(out / f"worst_{i + 1}.png", [x[0] for x in lines[1:]], flush=True)


def grid(a) -> None:
    """All scenes from above in one picture: every candidate of every model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scenes, _, tr = _load(a)
    rows = -(-len(scenes) // 6)
    fig, axs = plt.subplots(rows, 6, figsize=(18, 3.6 * rows), squeeze=False)
    for ax in axs.flat[len(scenes):]:
        ax.axis("off")
    for i, (ax, s) in enumerate(zip(axs.flat, scenes)):
        for (name, (pred, _, gt, _)), color in zip(tr.items(), COLORS):
            for k, p in enumerate(pred[i]):
                ax.plot(-p[:, 1], p[:, 0], color=color, lw=1.6, alpha=0.75, label=name if k == 0 else None)
        ax.plot(-gt[i][:, 1], gt[i][:, 0], "k--", lw=2, label="real drive")
        half = max(6.0, 1.1 * max(abs(line.get_xdata()).max() for line in ax.lines))
        ax.set_xlim(-half, half)  # the middle of each panel is straight ahead; both axes in metres, not to the same scale
        ax.axvline(0, color="gray", lw=0.6)
        ax.grid(alpha=0.25)
        ax.set_title(f"#{i + 1} {s[:8]}", fontsize=9)
        ax.tick_params(labelsize=7)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="upper center", ncol=len(tr) + 1, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / (3.6 * rows)))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(a.out) / "grid.png", dpi=85)
    print(Path(a.out) / "grid.png")


def video(a) -> None:
    from concurrent.futures import ThreadPoolExecutor

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import scipy.spatial.transform as spt
    from PIL import Image

    from a2b.av2 import VAL, fetch, ls, nearest
    from a2b.av2_figs import ATTR, CAM, Rig
    from a2b.camera_figs import _dense, _write
    from a2b.metrics import ade

    root, out = Path(a.data), Path(a.out)
    scenes, why, tr = _load(a)
    for i, s in enumerate(scenes):
        log, t0 = s.rsplit("_", 1)
        t0 = int(t0) * 1000
        pre = f"{VAL}{log}/sensors/cameras/{CAM}/"
        names = [int(k.rsplit("/", 1)[1][:-4]) for k in ls(pre)]
        stamps = [nearest(names, t0 + k * 100_000_000) for k in range(-15, 65)]
        with ThreadPoolExecutor(8) as ex:
            jpgs = list(ex.map(lambda t: fetch(f"{pre}{t}.jpg", root / log / "sensors" / CAM / f"{t}.jpg"), stamps))
        poses = pd.read_feather(root / log / "city_SE3_egovehicle.feather")
        ts, pos = poses.timestamp_ns.to_numpy(), poses[["tx_m", "ty_m", "tz_m"]].to_numpy()
        slerp = spt.Slerp(ts, spt.Rotation.from_quat(poses[["qx", "qy", "qz", "qw"]].to_numpy()))

        def pose(t):
            t = np.clip(t, ts[0], ts[-1])
            return slerp(t), np.array([np.interp(t, ts, pos[:, d]) for d in range(3)])

        rig, start = Rig(root, log), pose(t0)
        gt, hist = next(iter(tr.values()))[2][i], next(iter(tr.values()))[3][i]
        end = pose(t0 + 6_400_000_000)[1]
        assert np.linalg.norm(carry(gt[-1:], *start, start[0], end)) < 0.1, "poses do not match the ground truth"
        road = np.concatenate([np.zeros((1, 3)), gt])

        def ground(xy):  # predictions have no height: take it from the nearest point of the driven path
            near = np.linalg.norm(xy[:, None] - road[None, :, :2], axis=-1).argmin(1)
            return np.concatenate([xy, road[near, 2:]], 1)

        fig = plt.figure(figsize=(12.8, 9.0))
        ax, bx = fig.add_axes([0.005, 0.12, 0.49, 0.82]), fig.add_axes([0.56, 0.17, 0.42, 0.72])
        load = lambda p: np.asarray(Image.open(p).convert("RGB").reduce(2))
        im = ax.imshow(load(jpgs[0]), extent=(0, rig.size[0], rig.size[1], 0))
        ax.axis("off")
        clock = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top", fontsize=16, color="white", bbox=dict(facecolor="black", alpha=0.6))
        paths = [("real drive", gt[:, :2], "white", "black")]
        for k, ((name, (pred, cot, _, _)), color) in enumerate(zip(tr.items(), COLORS)):
            e = ade(pred[i], gt[:, :2])
            b = int(e.argmin())
            paths.append((f"{name}: minADE {e[b]:.2f} m", pred[i][b], color, color))
            for p in pred[i]:
                bx.plot(-p[:, 1], p[:, 0], color=color, lw=1, alpha=0.25)
            fig.text(0.01, 0.085 - 0.024 * k, f"{name}: {cot[i][b].strip()[:130] or '(no text)'}", color=color, fontsize=11)
        arts = []
        for k, (label, xy, cam_color, color) in enumerate(paths):
            ls_ = "--" if k == 0 else "-"
            bx.plot(-xy[:, 1], xy[:, 0], color=color, lw=2.5, ls=ls_, label=label)
            arts.append((ground(_dense(xy)), ground(xy), ax.plot([], [], color=cam_color, lw=3, ls=ls_)[0],
                         ax.plot([], [], "o", color=cam_color, mec="black", ms=11)[0], bx.plot([], [], "o", color=color, mec="white", ms=12, zorder=5)[0]))
        bx.plot(-hist[:, 1], hist[:, 0], color="gray", lw=2, label="past 1.5 s")
        bx.set_aspect("equal", adjustable="datalim")
        bx.grid(alpha=0.3)
        bx.set(xlabel="left  <-  lateral [m]  ->  right", ylabel="forward [m]", title="dots: where each path is at this moment")
        bx.legend(fontsize=10, loc="best")
        ax.set(xlim=(0, rig.size[0]), ylim=(rig.size[1], 0))
        fig.suptitle(f"#{i + 1}  {why[s]}   ({log[:8]})", fontsize=13)
        fig.text(0.99, 0.005, ATTR + "  |  paths predicted once at t = 0", ha="right", fontsize=8, color="dimgray")
        plan = list(range(16)) + [15] * 15 + list(range(16, 80)) + [79] * 10

        def step(f):
            j = plan[f]
            now, shown = pose(stamps[j]), f >= 16  # the paths appear after the clip has reached t = 0
            im.set_data(load(jpgs[j]))
            clock.set_text(f"t = {(j - 15) / 10:+.1f} s")
            for line_xyz, pts, line, dot, bev_dot in arts:
                px = rig.project(carry(line_xyz, *start, *now)) if shown else np.empty((0, 2))
                line.set_data(px[:, 0], px[:, 1])
                at = pts[j - 16:j - 15] if j > 15 else np.zeros((1, 3))
                q = rig.project(carry(at, *start, *now)) if j > 15 else np.empty((0, 2))
                dot.set_data(q[:, 0], q[:, 1])
                bev_dot.set_data(-at[:, 1], at[:, 0]) if shown else bev_dot.set_data([], [])

        _write(fig, out / f"worst_{i + 1}.mp4", len(plan), step, fps=10, crf=25)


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
    for name, fn in (("draw", draw), ("video", video), ("grid", grid)):
        s = sub.add_parser(name)
        s.add_argument("--scenes", required=True)
        s.add_argument("--traj", nargs="+", required=True, help="label=file.npz from a2b.evaluate traj")
        s.add_argument("--data", required=True)
        s.add_argument("--out", required=True)
        s.set_defaults(fn=fn)
    s = sub.add_parser("bias", help="how far the predicted paths lean to one side (first --traj = reference)")
    s.add_argument("--traj", nargs="+", required=True)
    s.set_defaults(fn=bias)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
