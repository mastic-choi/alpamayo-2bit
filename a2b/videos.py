"""MP4 videos (no camera pixels). Usage: python -m a2b.videos [--results results] [--out videos]"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402

from a2b.figures import COLORS, GIB, bev_limits, _name, cand_ades, load_traj, wrap_cot  # noqa: E402

FPS = 15


def _finish(tmp: Path, final: Path) -> None:
    tmp.replace(final)
    print(f"{final} {final.stat().st_size / 1e6:.1f} MB")


def render(fig, out: Path, n_frames: int, draw, fps: int = FPS) -> None:
    """draw(frame_index) updates artists; frames are written to out via ffmpeg."""
    w = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "26"])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.mp4")
    with w.saving(fig, str(tmp), 100):
        for f in range(n_frames):
            draw(f)
            w.grab_frame()
    plt.close(fig)
    _finish(tmp, out)


def bev_video(tr: dict, i: int, out: Path) -> None:
    conds = ("bf16", "w2", "w2+lora")
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    allp = np.concatenate([tr["gt"][i][:, :2]] + [tr[c]["pred"][i].reshape(-1, 2) for c in conds] + [tr["hist"][i][:, :2]])
    bev_limits(ax, tr, i)
    ax.grid(alpha=0.3)
    ax.set_xlabel("left  <-  y [m]  ->  right")
    ax.set_ylabel("forward x [m]")
    h = tr["hist"][i]
    ax.plot(-h[:, 1], h[:, 0], color="gray", lw=2.5, label="ego history")
    (gt_l,) = ax.plot([], [], color="black", lw=3, label="GT")
    arts = {}
    for c in conds:
        a = cand_ades(tr[c]["pred"][i], tr["gt"][i])
        thin = [ax.plot([], [], color=COLORS[c], lw=0.9, alpha=0.5)[0] for _ in range(len(a))]
        (best,) = ax.plot([], [], color=COLORS[c], lw=2.8, label=f"{_name(c)} (minADE {a.min():.2f} m)")
        arts[c] = (thin, best, int(a.argmin()))
    ax.legend(loc="upper left", fontsize=8)
    txt = ax.text(0.98, 0.02, "", transform=ax.transAxes, ha="right", fontsize=14, family="monospace")
    ax.set_title(f"scene {i}: waypoints grow over the 6.4 s horizon")
    n = tr["gt"][i].shape[0]

    def draw(f):
        t = min(f + 1, n)
        gt_l.set_data(-tr["gt"][i][:t, 1], tr["gt"][i][:t, 0])
        for c in conds:
            p = tr[c]["pred"][i]
            thin, best, b = arts[c]
            for k, ln in enumerate(thin):
                ln.set_data(-p[k, :t, 1], p[k, :t, 0])
            best.set_data(-p[b, :t, 1], p[b, :t, 0])
        txt.set_text(f"t = {t * 0.1:4.1f} s")

    render(fig, out, n + FPS * 2, draw)


def typed_video(text: str, out: Path, title: str, chars_per_frame: int = 12, lines_visible: int = 38) -> None:
    lines = [x if len(x) <= 150 else x[:147] + "..." for x in text.splitlines()]
    cum = np.cumsum([len(x) + 1 for x in lines])
    total = int(cum[-1])
    fig = plt.figure(figsize=(12.8, 7.2), facecolor="#1e1e1e")
    fig.text(0.01, 0.985, title, color="#9cdcfe", family="monospace", fontsize=10, va="top")
    t = fig.text(0.01, 0.95, "", color="#d4d4d4", family="monospace", fontsize=8.5, va="top")

    def draw(f):
        n = min(total, (f + 1) * chars_per_frame)
        k = int(np.searchsorted(cum, n)) + 1
        shown = lines[:k]
        shown[-1] = shown[-1][: len(shown[-1]) - (int(cum[k - 1]) - n) + 1] if k else ""
        t.set_text("\n".join(shown[-lines_visible:]) + "\u2588")

    render(fig, out, total // chars_per_frame + 1 + FPS * 2, draw)


def memory_video(demo: dict, out: Path) -> None:
    tl = demo["timeline"]
    t = np.array([r["t"] for r in tl])
    alloc = np.array([r["allocated"] for r in tl]) / GIB
    resv = np.array([r["reserved"] for r in tl]) / GIB
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.3, 1]})
    ax.set_xlim(0, t[-1])
    ax.set_ylim(0, demo["cap_gib"] * 1.15)
    ax.axhline(demo["cap_gib"], color="red", label=f"{demo['cap_gib']:g} GiB cap")
    (la,) = ax.plot([], [], color="tab:green", label="allocated")
    (lr,) = ax.plot([], [], color="tab:orange", ls="--", label="reserved")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("GPU memory [GiB]")
    ax.legend(loc="lower right")
    ph = ax.text(0.02, 0.95, "", transform=ax.transAxes, fontsize=14, va="top")
    bx.axis("off")
    ctext = bx.text(0, 1, "", va="top", family="monospace", fontsize=10)
    bf = demo.get("bf16_check")
    bf_line = ("bf16 at 16 GiB: OOM while loading\n" if bf and bf.get("oom") else "") + \
              "w2 + LoRA at 16 GiB: runs, peak %.2f GiB allocated\n\n" % demo["max_memory_allocated_gib"]
    samples = demo["samples"]
    marks = []  # (decode_start, decode_end, text)
    for s in samples:
        d = {m[0]: m[1] for m in s["marks"]}
        if "decode" in d and "diffusion" in d:
            marks.append((d["decode"], d["diffusion"], s["cot"][0], s["min_ade_6p4"]))
    step = max(1, len(t) // 450)
    idx = list(range(0, len(t), step)) + [len(t) - 1] * FPS * 2

    def draw(f):
        j = idx[f]
        la.set_data(t[: j + 1], alloc[: j + 1])
        lr.set_data(t[: j + 1], resv[: j + 1])
        ph.set_text(f"phase: {tl[j]['phase']}   t = {t[j]:.1f} s   allocated {alloc[j]:.2f} GiB")
        body = bf_line
        for a, b, text, ade in marks:
            if t[j] >= a:
                frac = min(1.0, (t[j] - a) / max(b - a, 1e-6))
                shown = text[: int(len(text) * frac)]
                body += wrap_cot(shown, 52) + "\n"
                if frac >= 1.0 or t[j] >= b:
                    body += f"[minADE@6.4s = {ade:.2f} m]\n"
                body += "\n"
        ctext.set_text(body)

    ax.set_title("demo16: w2 (packed) + LoRA under a 16 GiB cap")
    render(fig, out, len(idx), draw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="videos")
    a = ap.parse_args()
    res, out = Path(a.results), Path(a.out)
    tr = load_traj(res)
    if tr:
        for i in range(0, 3):
            bev_video(tr, i, out / f"bev_{i}.mp4")
    if (res / "demo16.json").exists():
        demo = json.loads((res / "demo16.json").read_text())
        memory_video(demo, out / "demo16_memory.mp4")
        console = (res / "demo16_console.log").read_text() if (res / "demo16_console.log").exists() else ""
        typed_video(console if "NVIDIA-SMI" in console else console + "\n$ nvidia-smi\n" + demo["nvidia_smi_text"], out / "demo16_terminal.mp4",
                    "python -m a2b.evaluate demo16 --cap-gib 16 --bf16-check")


if __name__ == "__main__":
    main()
