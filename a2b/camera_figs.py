"""Camera overlays (PNG, MP4) of the predicted trajectories on the front wide camera.

CONTAINS CAMERA PIXELS (dataset license): write only to a local folder that is never committed or uploaded.
Run on the machine that can stream the dataset (CPU only):
    python -m a2b.camera_figs --results results --out figs_camera [--videos 3]
Frame convention (checked, see docs in the module): trajectories are in the rig frame at t0 (x forward, y left,
z up, origin on the ground below the rig). The sensor pose T of the camera maps camera -> rig, camera axes are
x right, y down, z forward, so p_cam = R^T (p_rig - t). Predicted points have no height; they are put at z = 0.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402

from a2b.figures import COLORS, _name, bev_limits, cand_ades, load_traj  # noqa: E402

CAM = "camera_front_wide_120fov"
CONDS = ("bf16", "w2", "w2+lora")
DT = 0.1


class Rig:
    """Camera model and extrinsics of one clip."""

    def __init__(self, avdi, clip_id: str):
        F = avdi.features
        self.model = avdi.get_clip_feature(clip_id, F.CALIBRATION.CAMERA_INTRINSICS, maybe_stream=True).camera_models[CAM]
        pose = avdi.get_clip_feature(clip_id, F.CALIBRATION.SENSOR_EXTRINSICS, maybe_stream=True).sensor_poses[CAM]
        self.R = pose.rotation.as_matrix()
        self.t = np.asarray(pose.translation)
        self.reader = avdi.get_clip_feature(clip_id, F.CAMERA.CAMERA_FRONT_WIDE_120FOV, maybe_stream=True)

    def to_cam(self, xyz: np.ndarray) -> np.ndarray:
        return (xyz - self.t) @ self.R  # = R^T (p - t) for row vectors

    def project(self, xyz: np.ndarray) -> np.ndarray:
        """xyz [N,3] in the rig frame -> pixels [N,2]; NaN only for points behind the near plane (z <= 0.3 m).
        Pixels may lie outside the image; the axes clip the lines at the image border."""
        cam = self.to_cam(xyz)
        px = np.full((len(xyz), 2), np.nan)
        ok = cam[:, 2] > 0.3
        if ok.any():
            px[ok] = np.clip(self.model.ray2pixel(cam[ok]), -20000, 20000)
        return px

    def visible(self, xyz: np.ndarray) -> np.ndarray:
        """True where the point is in front of the camera and inside the image."""
        px = self.project(xyz)
        return ~np.isnan(px[:, 0]) & ~self.model.is_out_of_bounds(np.nan_to_num(px, nan=-1))

    def frames(self, t0_us: int, seconds_before: float) -> tuple[np.ndarray, np.ndarray]:
        """Frames [T,H,W,3] from t0 - seconds_before up to the last frame at or before t0, and their timestamps."""
        ts = self.reader.timestamps
        last = int(np.searchsorted(ts, t0_us, side="right")) - 1
        first = int(np.searchsorted(ts, t0_us - int(seconds_before * 1e6), side="right")) - 1
        idx = np.arange(max(first, 0), last + 1)
        return self.reader.decode_images_from_frame_indices(idx), ts[idx]


def _xyz(xy: np.ndarray) -> np.ndarray:
    return np.concatenate([xy, np.zeros((len(xy), 1))], axis=1)


def _dense(xy: np.ndarray, k: int = 10) -> np.ndarray:
    """Linear interpolation of the waypoints (origin first) so that near-plane clipping is smooth."""
    pts = np.concatenate([np.zeros((1, 2)), xy])
    t = np.arange(0, (len(pts) - 1) * k + 1) / k
    return np.stack([np.interp(t, np.arange(len(pts)), pts[:, d]) for d in range(2)], 1)[1:]


WIDTH = {"bf16": 4.6, "w2": 3.4, "w2+lora": 2.2}  # points; nested so all three show where they coincide


def draw_cot_box(ax, tr, i, fs: float, x: float = 0.01, y: float = 0.01, max_frac: float = 0.62, alpha: float = 0.62) -> None:
    """Semi-transparent dark box with the first CoT sentence of each condition's best candidate (color-coded)."""
    import textwrap

    bb = ax.get_window_extent()
    px_per_pt = ax.figure.dpi / 72
    cw = 0.6 * fs * px_per_pt / bb.width  # monospace char width, axes fraction
    lh = 1.45 * fs * px_per_pt / bb.height
    width = max(20, int(max_frac / cw))
    lines = []
    for c in CONDS:
        b = int(cand_ades(tr[c]["pred"][i], tr["gt"][i]).argmin())
        lines += [(c, ln) for ln in textwrap.wrap(f"{_name(c)}: " + _first_sentence(tr[c]["cot"][i][b], 200), width)]
    w = max(len(ln) for _, ln in lines) * cw
    ax.add_patch(plt.Rectangle((x - 0.006, y - 0.006), w + 0.012, lh * len(lines) + 0.012,
                               transform=ax.transAxes, facecolor="black", alpha=alpha, zorder=7))
    for k, (c, ln) in enumerate(reversed(lines)):
        ax.text(x, y + k * lh, ln, transform=ax.transAxes, va="bottom", ha="left", fontsize=fs,
                color="#6db3ff" if c == "bf16" else COLORS[c] if c != "w2+lora" else "#5fe07a",
                family="monospace", zorder=8)


class Overlay:
    """Draws one scene on `ax`; `update(t)` shows the first t waypoints (t = 64 -> full)."""

    def __init__(self, ax, frame, rig: Rig, tr: dict, i: int, compact: bool = False, title: str = "",
                 cot_fs: float = 13, legend_fs: float = 12, cot: bool = True):
        self.ax, self.n = ax, tr["gt"][i].shape[0]
        self.k = 10
        self.im = ax.imshow(frame)
        h, w = frame.shape[:2]
        ax.axis("off")
        s = 0.55 if compact else 1.0
        gt_xy = tr["gt"][i][:, :2]
        self.px = {"gt": rig.project(_xyz(_dense(gt_xy)))}
        self.pt = {"gt": rig.project(_xyz(gt_xy))}
        self.lines, handles = {}, []
        out = [pe.Stroke(linewidth=2.6 * s + 1.4, foreground="black", alpha=0.8), pe.Normal()]
        (self.lines["gt"],) = ax.plot([], [], color="white", lw=1.5 * s, ls=(0, (4, 3)), path_effects=out, zorder=2)
        self.dots = {}
        handles.append(Line2D([], [], color="white", lw=1.5, ls=(0, (4, 3)), path_effects=out, label="GT"))
        self.thin, self.best = {}, {}
        for z, c in enumerate(CONDS):
            p = tr[c]["pred"][i]
            a = cand_ades(p, tr["gt"][i])
            b = int(a.argmin())
            self.px[c] = [rig.project(_xyz(_dense(p[k]))) for k in range(len(p))]
            self.pt[c] = [rig.project(_xyz(p[k])) for k in range(len(p))]
            self.px[c + "_best"] = b
            self.thin[c] = [ax.plot([], [], color=COLORS[c], lw=1.0 * s + 0.4, alpha=0.35, zorder=3)[0] for _ in range(len(p))]
            lw = WIDTH[c] * s
            (self.best[c],) = ax.plot([], [], color=COLORS[c], lw=lw, zorder=4 + z,
                                      path_effects=[pe.Stroke(linewidth=lw + 1.6, foreground="black", alpha=0.7), pe.Normal()])
            (self.dots[c],) = ax.plot([], [], "o", color=COLORS[c], mec="white", ms=(lw + 2), zorder=8)
            vis = rig.visible(_xyz(p[b]))
            note = "" if vis[-1] else "  (leaves view)"
            handles.append(Line2D([], [], color=COLORS[c], lw=3, label=f"{_name(c)}  minADE {a.min():.2f} m{note}"))
        gv = rig.visible(_xyz(gt_xy))
        if not gv[-1]:
            handles[0].set_label("GT  (leaves view)" if gv.any() else "GT  (not in view)")
        ax.legend(handles=handles, loc="upper left", fontsize=legend_fs * (0.65 if compact else 1), framealpha=0.8)
        if cot and not compact:
            draw_cot_box(ax, tr, i, cot_fs)
        if title:
            ax.set_title(title, fontsize=8)
        self.timer = ax.text(0.99, 0.02, "", transform=ax.transAxes, ha="right", va="bottom",
                             fontsize=9 if compact else 15, color="white", family="monospace",
                             bbox=dict(facecolor="black", alpha=0.6, pad=3), zorder=9)
        ax.set_autoscale_on(False)
        ax.set_xlim(-0.5, w - 0.5)
        ax.set_ylim(h - 0.5, -0.5)

    def update(self, t: int, label: str = "") -> None:
        t = min(t, self.n)
        d = t * self.k
        xy = lambda a: (a[:d, 0], a[:d, 1])  # noqa: E731
        dot = list(range(9, t, 10))
        self.lines["gt"].set_data(*xy(self.px["gt"]))
        for c in CONDS:
            for ln, a in zip(self.thin[c], self.px[c]):
                ln.set_data(*xy(a))
            b = self.px[c + "_best"]
            self.best[c].set_data(*xy(self.px[c][b]))
            self.dots[c].set_data(self.pt[c][b][dot, 0], self.pt[c][b][dot, 1])
        self.timer.set_text(label or (f"+{t * DT:.1f} s" if t else ""))


def _first_sentence(text: str, width: int = 200) -> str:
    s = text.strip().split(".")[0]
    return s if len(s) <= width else s[: width - 3] + "..."


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    fig.savefig(tmp, dpi=100)
    plt.close(fig)
    tmp.replace(path)
    print(path, f"{path.stat().st_size / 1e6:.1f} MB", flush=True)


def scene_name_parts(name: str) -> tuple[str, int]:
    clip, t0 = name.rsplit("_", 1)
    return clip, int(t0)


def overlay_png(rig, frame, tr, i, path: Path) -> None:
    fig = plt.figure(figsize=(19.2, 10.8))
    ax = fig.add_axes([0, 0, 1, 1])
    Overlay(ax, frame, rig, tr, i).update(tr["gt"][i].shape[0], label="full 6.4 s horizon, dots every 1 s")
    _save(fig, path)


def highlight_png(rig, frame, tr, i, path: Path) -> None:
    """1920x1080: camera overlay (2/3 width), BEV, and the three CoT sentences."""
    from a2b.figures import bev

    ades = {c: cand_ades(tr[c]["pred"][i], tr["gt"][i]).min() for c in CONDS}
    fig = plt.figure(figsize=(19.2, 10.8), facecolor="white")
    fig.text(0.5, 0.965, f"Scene {i}, minADE@6.4s of the best candidate:  " +
             "   |   ".join(f"{_name(c)} {ades[c]:.2f} m" for c in CONDS), ha="center", va="center", fontsize=22)
    ax = fig.add_axes([0.005, 0.27, 0.64, 0.64])
    Overlay(ax, frame, rig, tr, i, legend_fs=11, cot=False).update(tr["gt"][i].shape[0], label="dots every 1 s")
    bx = fig.add_axes([0.69, 0.30, 0.30, 0.60])
    bev(bx, tr, i)
    bx.set_title("bird's-eye view (best = thick, other candidates thin)", fontsize=12)
    tx = fig.add_axes([0.005, 0.01, 0.99, 0.24])
    tx.axis("off")
    tx.set_xlim(0, 1)
    tx.set_ylim(0, 1)
    draw_cot_box(tx, tr, i, 19, x=0.012, y=0.30, max_frac=0.95, alpha=0.92)
    _save(fig, path)


def grid_png(items, path: Path) -> None:
    fig, axs = plt.subplots(2, 4, figsize=(24, 7.2))
    for ax, (rig, frame, tr, i) in zip(axs.ravel(), items):
        Overlay(ax, frame, rig, tr, i, compact=True, title=f"#{i}").update(tr["gt"][i].shape[0], label="")
    fig.subplots_adjust(0, 0, 1, 0.97, 0.01, 0.06)
    _save(fig, path)


def _write(fig, path: Path, nframes: int, draw, fps: int = 30, crf: int = 29) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.mp4")
    w = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", str(crf)])
    with w.saving(fig, str(tmp), 100):
        for f in range(nframes):
            draw(f)
            w.grab_frame()
    plt.close(fig)
    tmp.replace(path)
    print(path, f"{path.stat().st_size / 1e6:.1f} MB", flush=True)


def _timeline(n_hist: int, n: int, repeat: int = 2, hold: int = 30):
    """Frame plan: ('hist', k) for the video part, then ('grow', t) with each step repeated, then a hold."""
    return [("hist", k) for k in range(n_hist)] + [("grow", t) for t in range(1, n + 1) for _ in range(repeat)] + [("grow", n)] * hold


def camera_video(rig, frames, tss, tr, i, t0_us, path: Path) -> None:
    fig = plt.figure(figsize=(12.8, 7.2))
    ax = fig.add_axes([0, 0, 1, 1])
    ov = Overlay(ax, frames[-1], rig, tr, i, cot_fs=9, legend_fs=9)
    ov.update(0, label="")
    plan = _timeline(len(frames), tr["gt"][i].shape[0])

    def draw(f):
        kind, k = plan[f]
        if kind == "hist":
            ov.im.set_data(frames[k])
            ov.update(0, label=f"t = {(tss[k] - t0_us) / 1e6:+.2f} s")
        else:
            ov.im.set_data(frames[-1])
            ov.update(k, label=f"t = +{k * DT:.1f} s")

    _write(fig, path, len(plan), draw)


def side_by_side(rig, frames, tss, tr, i, t0_us, path: Path) -> None:
    fig = plt.figure(figsize=(12.8, 7.2))
    ax = fig.add_axes([0, 0.0, 0.64, 1])
    bx = fig.add_axes([0.68, 0.08, 0.30, 0.86])
    ov = Overlay(ax, frames[-1], rig, tr, i, compact=True)
    ov.update(0, label="")
    bx.grid(alpha=0.3)
    bev_limits(bx, tr, i)
    h = tr["hist"][i]
    bx.plot(-h[:, 1], h[:, 0], color="gray", lw=2)
    (bgt,) = bx.plot([], [], color="black", lw=2.5)
    bl = {}
    for c in CONDS:
        p = tr[c]["pred"][i]
        b = int(cand_ades(p, tr["gt"][i]).argmin())
        bl[c] = (bx.plot([], [], color=COLORS[c], lw=2.5)[0], p[b])
    bx.set_title("bird's-eye view [m]", fontsize=9)
    plan = _timeline(len(frames), tr["gt"][i].shape[0])

    def draw(f):
        kind, k = plan[f]
        if kind == "hist":
            ov.im.set_data(frames[k])
            ov.update(0, label=f"t = {(tss[k] - t0_us) / 1e6:+.2f} s")
            k = 0
        else:
            ov.im.set_data(frames[-1])
            ov.update(k, label=f"t = +{k * DT:.1f} s")
        bgt.set_data(-tr["gt"][i][:k, 1], tr["gt"][i][:k, 0])
        for line, p in bl.values():
            line.set_data(-p[:k, 1], p[:k, 0])

    _write(fig, path, len(plan), draw)


def main() -> None:
    import physical_ai_av

    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figs_camera")
    ap.add_argument("--videos", type=int, default=3)
    ap.add_argument("--only", type=int, help="only this scene index (debug)")
    a = ap.parse_args()
    out = Path(a.out)
    tr = load_traj(Path(a.results))
    avdi = physical_ai_av.PhysicalAIAVDatasetInterface()
    items = []
    for i, name in enumerate(tr["scenes"]):
        if a.only is not None and i != a.only:
            continue
        clip, t0 = scene_name_parts(name)
        rig = Rig(avdi, clip)
        want_video = i < a.videos
        frames, tss = rig.frames(t0, 2.0 if want_video else 0.0)
        print(i, name, "frames", frames.shape, "dt of last frame [ms]", (t0 - tss[-1]) / 1e3, flush=True)
        overlay_png(rig, frames[-1], tr, i, out / f"camera_overlay_{i}.png")
        if i == 0:
            highlight_png(rig, frames[-1], tr, i, out / "camera_highlight_0.png")
        items.append((rig, frames[-1], tr, i))
        if want_video:
            camera_video(rig, frames, tss, tr, i, t0, out / f"camera_{i}.mp4")
            side_by_side(rig, frames, tss, tr, i, t0, out / f"camera_side_by_side_{i}.mp4")
        del frames
    if len(items) == 8:
        grid_png(items, out / "camera_overlay_grid.png")


if __name__ == "__main__":
    main()
