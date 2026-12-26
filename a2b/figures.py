"""Figures for the README and slides. Usage: python -m a2b.figures [--results results] [--out figures]
No camera pixels are used anywhere in this module."""
import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from a2b.metrics import bootstrap_ci  # noqa: E402

COLORS = {"gt": "black", "bf16": "tab:blue", "w2": "tab:red", "w2+lora": "tab:green",
          "w3": "tab:orange", "w4": "tab:purple", "w2_down16": "tab:gray"}
LABEL = {"w2+lora": "w2+LoRA"}
DPI = 200
GIB = 2**30


def _name(c: str) -> str:
    return LABEL.get(c, c)


def _read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.png")
    fig.savefig(tmp, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    tmp.replace(path)


def load_results(res: Path) -> tuple[dict, dict]:
    """ade[cond][(clip,t0)] = row; nll[cond][(clip,t0)] = float. cond 'w2+lora' for the LoRA runs."""
    ade, nll = {}, {}
    for c in ("bf16", "w4", "w3", "w2", "w2_down16", "w2+lora"):
        stem = c.replace("+", "_")
        if (res / f"{stem}.jsonl").exists():
            ade[c] = {(r["clip_id"], r["t0_us"]): r for r in _read(res / f"{stem}.jsonl")}
        if (res / f"nll_{stem}.jsonl").exists():
            nll[c] = {(r["clip_id"], r["t0_us"]): r["nll"] for r in _read(res / f"nll_{stem}.jsonl")}
    return ade, nll


def _ci(vals):
    m, lo, hi = bootstrap_ci(np.asarray(vals))
    return m, m - lo, hi - m


def minade_bars(ade, out: Path) -> None:
    conds = [c for c in ("bf16", "w4", "w3", "w2", "w2+lora") if c in ade]
    fig, ax = plt.subplots(figsize=(7, 4))
    for j, (field, lab) in enumerate((("min_ade_6p4", "minADE@6.4s"), ("min_ade_5", "minADE@5s"))):
        for i, c in enumerate(conds):
            m, lo, hi = _ci([r[field] for r in ade[c].values()])
            ax.bar(i + (j - 0.5) * 0.38, m, 0.38, yerr=[[lo], [hi]], color=COLORS[c], alpha=1.0 if j == 0 else 0.55,
                   capsize=3, label=lab if i == 0 else None)
    ax.set_xticks(range(len(conds)), [_name(c) for c in conds])
    ax.set_ylabel("minADE over 6 candidates [m]")
    ax.set_title("minADE with 95% bootstrap CI (100 eval samples)\ndark = @6.4s, light = @5s")
    _save(fig, out / "minade_bars.png")


def minade_delta(ade, out: Path) -> None:
    conds = [c for c in ("w4", "w3", "w2", "w2+lora") if c in ade]
    fig, ax = plt.subplots(figsize=(7, 4))
    for j, (field, lab) in enumerate((("min_ade_6p4", "@6.4s"), ("min_ade_5", "@5s"))):
        for i, c in enumerate(conds):
            keys = sorted(ade[c].keys() & ade["bf16"].keys())
            m, lo, hi = _ci([ade[c][k][field] - ade["bf16"][k][field] for k in keys])
            ax.bar(i + (j - 0.5) * 0.38, m, 0.38, yerr=[[lo], [hi]], color=COLORS[c], alpha=1.0 if j == 0 else 0.55, capsize=3)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(conds)), [_name(c) for c in conds])
    ax.set_ylabel("minADE - minADE(bf16) [m]")
    ax.set_title("Paired difference vs bf16 with 95% CI\ndark = @6.4s, light = @5s")
    _save(fig, out / "minade_delta.png")


def nll_bars(nll, out: Path) -> None:
    conds = [c for c in ("bf16", "w4", "w3", "w2", "w2+lora") if c in nll]
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, c in enumerate(conds):
        m, lo, hi = _ci(list(nll[c].values()))
        ax.bar(i, m, 0.6, yerr=[[lo], [hi]], color=COLORS[c], capsize=3)
        ax.text(i, m + hi + 0.003, f"{m:.3f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(conds)), [_name(c) for c in conds])
    ax.set_ylabel("teacher-CoT NLL [nats/token]")
    ax.set_title("NLL of the bf16 CoT text under each model (95% CI)")
    _save(fig, out / "nll_bars.png")


def bits_curve(ade, nll, out: Path) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    pts = {"bf16": 16, "w4": 4, "w3": 3, "w2": 2}
    for ax, data, ylab in ((axs[0], {c: np.mean([r["min_ade_6p4"] for r in ade[c].values()]) for c in ade},
                            "minADE@6.4s [m]"),
                           (axs[1], {c: np.mean(list(nll[c].values())) for c in nll}, "teacher-CoT NLL")):
        xs = [c for c in ("w4", "w3", "w2") if c in data]
        ax.plot([pts[c] for c in xs], [data[c] for c in xs], "-o", color="gray")
        for c in xs:
            ax.plot(pts[c], data[c], "o", color=COLORS[c], ms=9)
        if "bf16" in data:
            ax.axhline(data["bf16"], color=COLORS["bf16"], ls="--", label="bf16")
        if "w2+lora" in data:
            ax.plot(2, data["w2+lora"], "*", color=COLORS["w2+lora"], ms=15, label="w2+LoRA")
        ax.invert_xaxis()
        ax.set_xticks([4, 3, 2])
        ax.set_xlabel("gate/up bits per weight")
        ax.set_ylabel(ylab)
        ax.legend()
    fig.suptitle("Quality vs bits (LM MLP quantization)")
    _save(fig, out / "bits_curve.png")


def per_sample_scatter(ade, out: Path) -> None:
    if "w2+lora" not in ade:
        return
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    keys = sorted(ade["bf16"].keys() & ade["w2"].keys() & ade["w2+lora"].keys())
    x = np.array([ade["bf16"][k]["min_ade_6p4"] for k in keys])
    for c in ("w2", "w2+lora"):
        y = np.array([ade[c][k]["min_ade_6p4"] for k in keys])
        ax.scatter(x, y, s=14, color=COLORS[c], alpha=0.7, label=_name(c))
    lim = max(x.max(), ax.get_ylim()[1])
    ax.plot([0, lim], [0, lim], "k--", lw=0.8)
    ax.set_xlabel("bf16 minADE@6.4s [m]")
    ax.set_ylabel("quantized minADE@6.4s [m]")
    ax.set_xscale("symlog", linthresh=0.5)
    ax.set_yscale("symlog", linthresh=0.5)
    ax.legend()
    ax.set_title("Per-sample minADE (diagonal = same as bf16)")
    _save(fig, out / "per_sample_scatter.png")


def train_curve(log: Path, out: Path) -> None:
    rows = _read(log)
    step = [r["step"] for r in rows]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, key, col in zip(axs, ("loss", "kv", "kl"), ("tab:green", "tab:blue", "tab:red")):
        ax.plot(step, [r[key] for r in rows], color=col, lw=1)
        ax.set_xlabel("optimizer step")
        ax.set_title({"loss": "total loss", "kv": "K/V relative error (mean of layers)", "kl": "CoT KL(p_t || p_s)"}[key])
        if key == "kl":
            ax.set_yscale("log")
    fig.suptitle("w2 Recover-LoRA training (r=32, lr 1e-4, 8 samples per step)")
    _save(fig, out / "train_curve.png")


def _sizes(sizes_path: Path) -> dict:
    return json.loads(sizes_path.read_text())  # {"w4": bytes, "w3": bytes, "w2": bytes, "w2_down16": bytes?}


NONMLP_BYTES = (22.16e9 - 10.88e9)  # bf16 model minus the LM MLP (params from the safetensors header)


def memory_bars(demo: dict | None, sizes: dict, out: Path) -> None:
    lora_bytes = 37.7e6 * 2
    vals = {"bf16": 22.16e9 / GIB, "w4": (NONMLP_BYTES + sizes["w4"]) / GIB, "w3": (NONMLP_BYTES + sizes["w3"]) / GIB,
            "w2": (NONMLP_BYTES + sizes["w2"]) / GIB, "w2+lora": (NONMLP_BYTES + sizes["w2"] + lora_bytes) / GIB}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (c, v) in enumerate(vals.items()):
        ax.bar(i, v, 0.6, color=COLORS[c])
        ax.text(i, v + 0.2, f"{v:.1f}", ha="center", fontsize=9)
    ax.axhline(16, color="black", ls="--")
    ax.text(len(vals) - 0.5, 16.2, "16 GiB cap", ha="right", fontsize=9)
    ax.axhline(24, color="gray", ls=":")
    ax.text(len(vals) - 0.5, 24.2, "24 GiB (official minimum)", ha="right", fontsize=9, color="gray")
    if demo:
        i = list(vals).index("w2+lora")
        ax.plot(i + 0.38, demo["max_memory_allocated_gib"], "k^", label=f"demo16 peak allocated {demo['max_memory_allocated_gib']:.1f}")
        if demo.get("nvidia_smi_pid_mib"):
            ax.plot(i + 0.38, demo["nvidia_smi_pid_mib"] / 1024, "kv", label=f"demo16 nvidia-smi {demo['nvidia_smi_pid_mib'] / 1024:.1f}")
        bc = demo.get("bf16_check")
        if bc:
            ax.text(0, 12, "OOM at 16 GiB" if bc.get("oom") else ("loaded" if bc.get("loaded") else "failed"),
                    ha="center", color="white", fontsize=10, rotation=90)
        ax.legend(loc="center right", bbox_to_anchor=(1, 0.62))
    ax.set_xticks(range(len(vals)), [_name(c) for c in vals])
    ax.set_ylabel("weight memory [GiB]")
    ax.set_ylim(0, 27)
    ax.set_title("Weight memory per condition (measured packed MLP size + bf16 rest)")
    _save(fig, out / "memory_bars.png")


def layer_bytes(sizes: dict, out: Path) -> None:
    parts = {"MLP": (10.88e9, sizes["w2"]), "attention": (3.0e9, 3.0e9), "embed+lm_head": (2.6e9, 2.6e9),
             "vision": (1.2e9, 1.2e9), "expert+action": (4.6e9, 4.6e9)}
    cols = ["tab:red", "tab:blue", "tab:olive", "tab:cyan", "tab:gray"]
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    for k in range(2):
        bottom = 0
        for (name, vals), col in zip(parts.items(), cols):
            v = vals[k] / GIB
            ax.bar(k, v, 0.55, bottom=bottom, color=col, label=name if k == 0 else None)
            if v > 0.8:
                ax.text(k, bottom + v / 2, f"{v:.1f}", ha="center", va="center", color="white", fontsize=12)
            bottom += v
        ax.text(k, bottom + 0.3, f"{bottom:.1f} GiB", ha="center", fontsize=13, weight="bold")
    ax.set_xticks([0, 1], ["bf16", "w2"], fontsize=13)
    ax.set_ylim(0, 23)
    ax.set_ylabel("GiB")
    ax.legend(loc="upper right", fontsize=10.5)
    ax.set_title("Where the bytes are")
    _save(fig, out / "layer_bytes.png")


def memory_timeline(demo: dict, out: Path) -> None:
    tl = demo["timeline"]
    t = np.array([r["t"] for r in tl])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    pc = {"load": "#dddddd", "prefill": "#ffe9a8", "decode": "#c8e6c9", "diffusion": "#bbdefb", "idle": "white"}
    start = 0
    for i in range(1, len(tl) + 1):
        if i == len(tl) or tl[i]["phase"] != tl[start]["phase"]:
            ph = tl[start]["phase"]
            ax.axvspan(t[start], t[min(i, len(tl) - 1)], color=pc.get(ph, "white"), lw=0)
            if ph != "idle" and t[min(i, len(tl) - 1)] - t[start] > 1.5:
                ax.text((t[start] + t[min(i, len(tl) - 1)]) / 2, 0.5, ph, ha="center", fontsize=8, rotation=90 if ph != "load" else 0)
            start = i
    ax.plot(t, [r["allocated"] / GIB for r in tl], color="tab:green", label="allocated")
    ax.plot(t, [r["reserved"] / GIB for r in tl], color="tab:orange", ls="--", label="reserved")
    ax.axhline(demo["cap_gib"], color="red", label=f"{demo['cap_gib']:g} GiB cap")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("GPU memory [GiB]")
    ax.set_ylim(0, demo["cap_gib"] * 1.15)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("demo16: w2 (packed) + LoRA under a 16 GiB allocator cap")
    _save(fig, out / "memory_timeline.png")


def terminal_png(text: str, path: Path, title: str, fontsize: int = 7) -> None:
    lines = [x if len(x) <= 150 else x[:147] + "..." for x in text.splitlines()]
    h = max(3.0, 0.14 * len(lines) + 0.6)
    fig = plt.figure(figsize=(11, h), facecolor="#1e1e1e")
    fig.text(0.01, 1 - 0.25 / h, title, color="#9cdcfe", family="monospace", fontsize=fontsize + 1, va="top")
    fig.text(0.01, 1 - 0.55 / h, "\n".join(lines), color="#d4d4d4", family="monospace", fontsize=fontsize, va="top")
    _save(fig, path)


def wrap_cot(text: str, width: int = 48) -> str:
    return "\n".join(textwrap.wrap(text, width)) if text.strip() else "(empty)"


def load_traj(res: Path) -> dict | None:
    d = res / "traj"
    out = {}
    for c in ("bf16", "w2", "w2_lora"):
        if not (d / f"{c}.npz").exists():
            return None
        z = np.load(d / f"{c}.npz")
        j = json.loads((d / f"{c}.json").read_text())
        out["w2+lora" if c == "w2_lora" else c] = {"pred": z["pred_xy"], "cot": j["cot"]}
        out["gt"], out["hist"], out["scenes"] = z["gt_xyz"], z["hist_xyz"], [str(s) for s in z["scenes"]]
    return out


def cand_ades(pred, gt):
    return np.linalg.norm(pred - gt[None, :, :2], axis=-1).mean(-1)  # [6]


def bev_limits(ax, tr, i, conds=("bf16", "w2", "w2+lora")) -> None:
    """Equal-axis limits; the lateral range is at least 40% of the forward range so thin scenes stay readable."""
    pts = np.concatenate([tr["gt"][i][:, :2], tr["hist"][i][:, :2]] + [tr[c]["pred"][i].reshape(-1, 2) for c in conds])
    x0, x1 = pts[:, 0].min() - 3, pts[:, 0].max() + 3
    ys = -pts[:, 1]
    yc, yh = (ys.min() + ys.max()) / 2, max((ys.max() - ys.min()) / 2 + 3, 0.2 * (x1 - x0))
    ax.set_xlim(yc - yh, yc + yh)
    ax.set_ylim(x0, x1)
    ax.set_aspect("equal")


def bev(ax, tr, i, conds=("bf16", "w2", "w2+lora"), title_prefix=""):
    ax.plot(-tr["hist"][i][:, 1], tr["hist"][i][:, 0], "-", color="gray", lw=2, label="history")
    ax.plot(-tr["gt"][i][:, 1], tr["gt"][i][:, 0], "-", color="black", lw=2.5, label="GT")
    parts = []
    for c in conds:
        p = tr[c]["pred"][i]
        a = cand_ades(p, tr["gt"][i])
        for k in range(len(p)):
            ax.plot(-p[k, :, 1], p[k, :, 0], color=COLORS[c], lw=0.8, alpha=0.5)
        b = int(a.argmin())
        ax.plot(-p[b, :, 1], p[b, :, 0], color=COLORS[c], lw=2.4, label=f"{_name(c)} best")
        parts.append(f"{_name(c)} {a.min():.2f}")
    bev_limits(ax, tr, i, conds)
    ax.set_xlabel("left  <-  y [m]  ->  right")
    ax.set_ylabel("forward x [m]")
    ax.set_title(title_prefix + "minADE " + " | ".join(parts), fontsize=8)
    ax.grid(alpha=0.3)


def bev_figs(tr, out: Path) -> None:
    n = len(tr["scenes"])
    for i in range(n):
        fig, ax = plt.subplots(figsize=(5, 6))
        bev(ax, tr, i)
        ax.legend(fontsize=7, loc="best")
        _save(fig, out / f"bev_{i}.png")
    fig, axs = plt.subplots(2, 4, figsize=(18, 10))
    for i, ax in enumerate(axs.ravel()[:n]):
        bev(ax, tr, i, title_prefix=f"#{i} ")
    axs[0, 0].legend(fontsize=7)
    _save(fig, out / "bev_grid.png")


def cot_figs(tr, out: Path) -> None:
    for i in range(len(tr["scenes"])):
        fig, axs = plt.subplots(1, 3, figsize=(15, 3.2))
        for ax, c in zip(axs, ("bf16", "w2", "w2+lora")):
            a = cand_ades(tr[c]["pred"][i], tr["gt"][i])
            ax.axis("off")
            ax.set_title(f"{_name(c)} (best candidate, minADE {a.min():.2f} m)", color=COLORS[c], fontsize=10)
            ax.text(0, 1, wrap_cot(tr[c]["cot"][i][int(a.argmin())]), va="top", family="monospace", fontsize=8)
        _save(fig, out / f"cot_compare_{i}.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    res, out = Path(a.results), Path(a.out)
    ade, nll = load_results(res)
    minade_bars(ade, out)
    minade_delta(ade, out)
    nll_bars(nll, out)
    bits_curve(ade, nll, out)
    per_sample_scatter(ade, out)
    if (res / "train_log.jsonl").exists():
        train_curve(res / "train_log.jsonl", out)
    demo = json.loads((res / "demo16.json").read_text()) if (res / "demo16.json").exists() else None
    sizes = _sizes(res / "packed_sizes.json")
    memory_bars(demo, sizes, out)
    layer_bytes(sizes, out)
    if demo:
        memory_timeline(demo, out)
        console = (res / "demo16_console.log").read_text() if (res / "demo16_console.log").exists() else ""
        terminal_png(console if "NVIDIA-SMI" in console else console + "\n$ nvidia-smi\n" + demo["nvidia_smi_text"], out / "demo16_terminal.png",
                     "python -m a2b.evaluate demo16 --cap-gib 16 --bf16-check")
    tr = load_traj(res)
    if tr:
        bev_figs(tr, out)
        cot_figs(tr, out)


if __name__ == "__main__":
    main()
