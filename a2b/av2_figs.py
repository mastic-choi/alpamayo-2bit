"""GIFs of the picked AV2 scenes (CPU). Contains Argoverse 2 camera images.
Images: Argoverse 2 (Argo AI), CC BY-NC-SA 4.0, https://www.argoverse.org/about.html
    python -m a2b.av2_figs --res results/av2 --data $A/data/av2 --videos videos/av2
Needs results/av2/{picked.json, traj/{bf16,w2,w2_lora}.npz} from a2b.av2_scenes and `a2b.evaluate traj`.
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
from a2b.camera_figs import DT, Overlay, _timeline  # noqa: E402
from a2b.figures import bev, load_traj  # noqa: E402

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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/av2")
    ap.add_argument("--data", required=True)
    ap.add_argument("--videos", default="videos/av2")
    a = ap.parse_args()
    res, root = Path(a.res), Path(a.data)
    tr = load_traj(res)
    picked = json.loads((res / "picked.json").read_text())["picked"]
    assert [str(s) for s in tr["scenes"]] == [p["scene"] for p in picked]
    for i, p in enumerate(picked):
        t0_ns = p["t0_us"] * 1000
        rig = Rig(root, p["clip_id"])
        frames, tss = history_frames(root, p["clip_id"], t0_ns)
        a_ = {c: float(np.linalg.norm(tr[c]["pred"][i] - tr["gt"][i][None, :, :2], axis=-1).mean(-1).min()) for c in CONDS_TR}
        title = f"#{i} {', '.join(p['hard_in'])}: minADE bf16 {a_['bf16']:.2f} | w2 {a_['w2']:.2f} | w2+LoRA {a_['w2+lora']:.2f} m"
        scene_gif(rig, frames, tss, t0_ns, tr, i, title, Path(a.videos) / f"av2_{i}.gif")


CONDS_TR = ("bf16", "w2", "w2+lora")

if __name__ == "__main__":
    main()
