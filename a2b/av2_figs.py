"""Figures and GIFs of the picked AV2 scenes (CPU). Contains Argoverse 2 camera images.
Images: Argoverse 2 (Argo AI), CC BY-NC-SA 4.0, https://www.argoverse.org/about.html
    python -m a2b.av2_figs --res results/av2 --data $A/data/av2 --out figures/av2 --videos videos/av2
Needs results/av2/{picked.json, traj/{bf16,w2,w2_lora}.npz, bf16.jsonl, w2.jsonl, w2_lora.jsonl} from a2b.av2_scenes and `a2b.evaluate traj`.
Camera: ring_front_center, pinhole without distortion (as av2-api), frame convention as in camera_figs (p_cam = R^T (p_ego - t))."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.spatial.transform as spt  # noqa: E402
from PIL import Image  # noqa: E402

from a2b.av2 import VAL, fetch, ls  # noqa: E402
from a2b.av2_scenes import CONDS, hard_keys, load_all  # noqa: E402
from a2b.camera_figs import DT, Overlay, _timeline  # noqa: E402
from a2b.figures import COLORS, _name, bev, load_traj  # noqa: E402
from a2b.metrics import bootstrap_ci  # noqa: E402

CAM = "ring_front_center"
ATTR = "Images: Argoverse 2 (Argo AI), CC BY-NC-SA 4.0"


class Rig:
    def __init__(self, root: Path, log: str):
        d = root / log / "calibration"
        i = pd.read_feather(d / "intrinsics.feather").set_index("sensor_name").loc[CAM]
        e = pd.read_feather(d / "egovehicle_SE3_sensor.feather").set_index("sensor_name").loc[CAM]
        self.K = (i.fx_px, i.fy_px, i.cx_px, i.cy_px)
        self.size = (int(i.width_px), int(i.height_px))
        self.R = spt.Rotation.from_quat([e.qx, e.qy, e.qz, e.qw]).as_matrix()
        self.t = np.array([e.tx_m, e.ty_m, e.tz_m])

    def project(self, xyz: np.ndarray) -> np.ndarray:
        cam = (xyz - self.t) @ self.R
        fx, fy, cx, cy = self.K
        px = np.full((len(xyz), 2), np.nan)
        ok = cam[:, 2] > 0.3
        px[ok] = np.stack([fx * cam[ok, 0] / cam[ok, 2] + cx, fy * cam[ok, 1] / cam[ok, 2] + cy], 1)
        return np.clip(px, -20000, 20000)

    def visible(self, xyz: np.ndarray) -> np.ndarray:
        p, (w, h) = self.project(xyz), self.size
        return ~np.isnan(p[:, 0]) & (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)


def history_frames(root: Path, log: str, t0_ns: int) -> tuple[list[np.ndarray], list[int]]:
    """ring_front_center frames at 10 Hz from t0 - 1.5 s to t0 (nearest jpg; downloads only these)."""
    pre = f"{VAL}{log}/sensors/cameras/{CAM}/"
    names = np.array(sorted(int(k.rsplit("/", 1)[1][:-4]) for k in ls(pre)))
    ts = [int(names[np.abs(names - (t0_ns - k * 100_000_000)).argmin()]) for k in range(15, -1, -1)]
    return [np.asarray(Image.open(fetch(f"{pre}{t}.jpg", root / log / "sensors" / CAM / f"{t}.jpg")).convert("RGB")) for t in ts], ts


def _tag(fig, text: str) -> None:
    fig.text(0.5, 0.005, text, ha="center", va="bottom", fontsize=7, color="dimgray")


def scene_gif(rig, frames, tss, t0_ns, tr, i, title: str, path: Path) -> None:
    fig = plt.figure(figsize=(8, 5.2), dpi=70, facecolor="white")
    fig.text(0.5, 0.975, title, ha="center", va="top", fontsize=9)
    ax = fig.add_axes([0.0, 0.04, 0.45, 0.89])
    bx = fig.add_axes([0.53, 0.12, 0.44, 0.76])
    ov = Overlay(ax, frames[-1], rig, tr, i, compact=True, legend_fs=11, cot=False)
    ov.update(0, label="")
    bev(bx, tr, i)
    bx.legend(fontsize=6, loc="best")
    bx.set_title("bird's-eye view (thick = best of 6)", fontsize=8)
    _tag(fig, ATTR + "   |   SELECTED example, not a random sample")
    n = tr["gt"][i].shape[0]
    full = [(ln, ln.get_xdata(), ln.get_ydata()) for ln in bx.lines if len(ln.get_xdata()) == n]  # GT and candidates; history stays
    out = []
    plan = [("hist", k) for k in range(len(frames))] + [("grow", t) for t in range(2, n + 1, 2)] + [("grow", n)] * 6
    for kind, k in plan:
        if kind == "hist":
            ov.im.set_data(frames[k])
            ov.update(0, label=f"t = {(tss[k] - t0_ns) / 1e9:+.1f} s")
            m = 0
        else:
            ov.im.set_data(frames[-1])
            ov.update(k, label=f"t = +{k * DT:.1f} s")
            m = k
        for ln, x, y in full:
            ln.set_data(x[:m], y[:m])
        fig.canvas.draw()
        out.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
    plt.close(fig)
    path.parent.mkdir(parents=True, exist_ok=True)
    # one palette for all frames: 240 colors from the first frame, plus the exact line colors (median cut would wash them out)
    ref = out[0].quantize(240, dither=Image.Dither.NONE)
    lines = [(31, 119, 180), (214, 39, 40), (44, 160, 44), (0, 0, 0), (255, 255, 255), (128, 128, 128), (120, 175, 215), (240, 150, 150)]
    flat = ref.getpalette()[:720] + [c for rgb in lines for c in rgb]
    ref.putpalette(flat + [0] * (768 - len(flat)))
    pal = [im.quantize(palette=ref, dither=Image.Dither.NONE) for im in out]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=100, loop=0, optimize=True)
    print(path, f"{path.stat().st_size / 1e6:.2f} MB", flush=True)


def grid_png(items, titles, path: Path) -> None:
    cols = (len(items) + 1) // 2
    fig, axs = plt.subplots(2, cols, figsize=(4 * cols, 11.2), squeeze=False)
    for ax in axs.ravel()[len(items):]:
        ax.axis("off")
    for ax, (rig, frame, tr, i), t in zip(axs.ravel(), items, titles):
        Overlay(ax, frame, rig, tr, i, compact=True, legend_fs=14, cot=False).update(tr["gt"][i].shape[0], label="")
        ax.set_title(t, fontsize=10)
    fig.subplots_adjust(0.005, 0.03, 0.995, 0.95, 0.01, 0.08)
    fig.suptitle("Selected hard AV2 scenes where w2 and w2+LoRA stay close to bf16 and GT (selected examples, not random)", fontsize=12)
    _tag(fig, ATTR)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def bev_grid_png(tr, titles, path: Path) -> None:
    cols = (len(titles) + 1) // 2
    fig, axs = plt.subplots(2, cols, figsize=(4.5 * cols, 10), squeeze=False)
    for ax in axs.ravel()[len(titles):]:
        ax.axis("off")
    for i, (ax, t) in enumerate(zip(axs.ravel(), titles)):
        bev(ax, tr, i, title_prefix=f"#{i} ")
        ax.set_title(f"{t}\n" + ax.get_title(), fontsize=8)
    axs[0, 0].legend(fontsize=7)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def minade_png(res: Path, packs: str, path: Path) -> None:
    rows = {}
    for c, f in (("bf16", "bf16"), ("w2", "w2"), ("w2+lora", "w2_lora"), ("deploy_int8+lora", "deploy_int8_lora")):
        if (res / f"{f}.jsonl").exists():
            rows[c] = {(r["clip_id"], r["t0_us"]): r["min_ade_6p4"] for r in map(json.loads, (res / f"{f}.jsonl").read_text().splitlines())}
    hard = hard_keys(load_all(packs))
    fig, ax = plt.subplots(figsize=(7, 4))
    for j, (name, sel) in enumerate((("all 100 samples", lambda k: True), ("hard subset", lambda k: k in hard))):
        for i, (c, r) in enumerate(rows.items()):
            m, lo, hi = bootstrap_ci(np.array([v for k, v in r.items() if sel(k)]))
            ax.bar(j * (len(rows) + 1) + i, m, yerr=[[m - lo], [hi - m]], color=COLORS.get(c, "tab:gray"), capsize=3,
                   label=_name(c) if j == 0 else None)
            ax.text(j * (len(rows) + 1) + i, hi, f"{m:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(j * (len(rows) + 1) + (len(rows) - 1) / 2, -0.12, name, ha="center", va="top", fontsize=9, transform=ax.get_xaxis_transform())
    ax.set_xticks([])
    ax.set_ylabel("minADE@6.4s [m], mean and 95% CI")
    ax.legend(fontsize=8)
    ax.set_title("Argoverse 2 val, 100 samples (mean over the same samples per bar group)", fontsize=9)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/av2")
    ap.add_argument("--packs", default="packs/av2")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="figures/av2")
    ap.add_argument("--videos", default="videos/av2")
    a = ap.parse_args()
    res, root, out = Path(a.res), Path(a.data), Path(a.out)
    tr = load_traj(res)
    picked = json.loads((res / "picked.json").read_text())["picked"]
    assert [str(s) for s in tr["scenes"]] == [p["scene"] for p in picked]
    items, titles = [], []
    for i, p in enumerate(picked):
        t0_ns = p["t0_us"] * 1000
        rig = Rig(root, p["clip_id"])
        frames, tss = history_frames(root, p["clip_id"], t0_ns)
        a_ = {c: float(np.linalg.norm(tr[c]["pred"][i] - tr["gt"][i][None, :, :2], axis=-1).mean(-1).min()) for c in CONDS_TR}
        title = f"#{i} {', '.join(p['hard_in'])}: minADE bf16 {a_['bf16']:.2f} | w2 {a_['w2']:.2f} | w2+LoRA {a_['w2+lora']:.2f} m"
        scene_gif(rig, frames, tss, t0_ns, tr, i, title, Path(a.videos) / f"av2_{i}.gif")
        items.append((rig, frames[-1], tr, i))
        titles.append(", ".join(p["hard_in"]))
    grid_png(items, [f"#{i} {t}" for i, t in enumerate(titles)], out / "av2_grid.png")
    bev_grid_png(tr, titles, out / "av2_bev_grid.png")
    minade_png(res, a.packs, out / "av2_minade.png")


CONDS_TR = ("bf16", "w2", "w2+lora")

if __name__ == "__main__":
    main()
