"""README figures of the low-bit models (CPU, no camera pixels). Runs that are not finished yet are left out.

    python -m a2b.readme_figs [--runs results/low_bits] [--out figures]

results/weight_sizes.json: weight bytes per part and model, counted from the packed layers without LoRA.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from a2b.figures import GIB, _save  # noqa: E402
from a2b.metrics import bootstrap_ci  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, MUTED = "#191919", "#666666"
N = 100  # scenes of a finished run


def load(path: Path) -> dict | None:
    """{scene: minADE@6.4s}, or None while the run is missing or unfinished."""
    if not path.exists():
        return None
    rows = {(r["clip_id"], r["t0_us"]): r["min_ade_6p4"] for r in map(json.loads, path.read_text().splitlines())}
    return rows if len(rows) >= N else None


def _clean(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.set_axisbelow(True)


def parts(sizes: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    names = {"bf16": "original", "w2": "MLP\n2-bit", "combo": "new\nmix", "all2": "all\n2-bit"}
    cols = {"MLP": BLUE, "attention": ORANGE, "embed+lm_head": AQUA, "vision": YELLOW, "expert+action": MAGENTA}
    for x, k in enumerate(names):
        bottom = 0.0
        for part, col in cols.items():
            v = sizes[k][part] / GIB
            ax.bar(x, v, 0.62, bottom=bottom, color=col, edgecolor="white", lw=1.5, label=part if x == 0 else None)
            if v > 0.9:
                ax.text(x, bottom + v / 2, f"{v:.1f}", ha="center", va="center", color=INK, fontsize=10.5)
            bottom += v
        ax.text(x, bottom + 0.3, f"{bottom:.1f} GiB", ha="center", fontsize=12, weight="bold", color=INK)
    ax.set_xticks(range(len(names)), names.values(), fontsize=11.5)
    ax.set(ylabel="weights [GiB]", ylim=(0, 22.5))
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[::-1], lab[::-1], loc="upper right", fontsize=10.5, frameon=False)
    ax.set_title("Where the weights are", fontsize=12)
    _clean(ax)
    _save(fig, out / "layer_bytes.png")


def tradeoff(sizes: dict, runs: Path, av2: Path, out: Path) -> None:
    lora = 0.11
    size = lambda k: sum(sizes[k].values()) / GIB
    points = [("original (BF16)", size("bf16"), runs / "bf16.jsonl", MUTED, True),
              ("MLP 2-bit", size("w2"), runs / "w2.jsonl", MUTED, False),
              ("MLP 2-bit, rest INT8", 7.77, av2 / "deploy_int8_lora.jsonl", MUTED, True),
              ("all 2-bit, plain rounding", size("all2"), runs / "w2_all2.jsonl", ORANGE, True)]
    healed = load(runs / "combo_lora.jsonl")
    points.append(("new mix, AWQ" + (" + healing" if healed else ""), size("combo") + (lora if healed else 0),
                   runs / ("combo_lora.jsonl" if healed else "combo.jsonl"), BLUE, False))
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for name, x, path, col, above in points:
        rows = load(path)
        if rows is None:
            continue
        m, lo, hi = bootstrap_ci(np.array(list(rows.values())))
        ax.plot([x, x], [lo, hi], color=col, lw=2, alpha=0.35, solid_capstyle="round")
        ax.plot(x, m, "o", color=col, ms=11, mec="white", mew=1.5)
        ax.annotate(f"{name}\n{x:.1f} GiB, {m:.2f} m", (x, hi if above else lo), (0, 6 if above else -6), textcoords="offset points",
                    ha="center", va="bottom" if above else "top", fontsize=10.5, color=INK)
    ax.set(xlim=(0, 23), ylim=(0, 4.3), xlabel="weights [GiB]", ylabel="minADE@6.4s [m], lower is better")
    ax.grid(axis="y", color="#e8e8e8")
    ax.set_title("Size and accuracy on 100 Argoverse 2 scenes (line = 95% CI)", fontsize=12)
    _clean(ax)
    _save(fig, out / "size_accuracy.png")


def awq(runs: Path, out: Path) -> None:
    rows = {"MLP": "w2", "+ attention": "w2_attn2", "+ embed, lm_head": "w2_embhead2", "+ action expert": "w2_expert2",
            "+ vision": "w2_vision2", "everything": "w2_all2"}
    base = load(runs / "bf16.jsonl")
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    for y, stem in enumerate(rows.values()):
        for dy, suffix, col, label in ((-0.15, "", ORANGE, "plain rounding"), (0.15, "_awq", BLUE, "AWQ")):
            r = load(runs / f"{stem}{suffix}.jsonl")
            if r is None:
                continue
            m, lo, hi = bootstrap_ci(np.array([r[k] - base[k] for k in base]))
            ax.plot([lo, hi], [y + dy] * 2, color=col, lw=2, alpha=0.35, solid_capstyle="round")
            ax.plot(m, y + dy, "o", color=col, ms=9, mec="white", mew=1.2, label=label if y == 0 else None)
            ax.text(hi + 0.03, y + dy, f"{m:+.2f}", va="center", fontsize=10, color=INK)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(rows)), rows, fontsize=11)
    ax.invert_yaxis()
    ax.grid(axis="x", color="#e8e8e8")
    ax.set_xlabel("minADE@6.4s minus the original [m], right = worse (line = 95% CI)")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.25), fontsize=10.5, frameon=False)
    ax.set_title("What happens when a part goes to 2-bit (MLP is always 2-bit)", fontsize=12)
    _clean(ax)
    _save(fig, out / "awq_effect.png")


def timeline(demo: dict, out: Path, requests: int = 3) -> None:
    """Loading and the first requests of a2b.compact demo."""
    tl = demo["timeline"]
    starts = [i for i in range(1, len(tl)) if tl[i]["phase"] == "prefill" and tl[i - 1]["phase"] != "prefill"]
    tl = tl[:starts[requests]] if len(starts) > requests else tl
    t = [r["t"] for r in tl]
    colors = {"load": "#e4e4e4", "prefill": "#ffe3a0", "decode": "#c9ecdf", "diffusion": "#cfe2f9"}
    fig, ax = plt.subplots(figsize=(11, 5))
    seen = set()
    for i in range(len(tl) - 1):
        ph = tl[i]["phase"]
        if ph in colors:
            ax.axvspan(t[i], t[i + 1], color=colors[ph], lw=0, label=None if ph in seen else ph)
            seen.add(ph)
    ax.plot(t, [r["allocated"] / GIB for r in tl], color=BLUE, lw=2.2, label="allocated")
    ax.plot(t, [r["reserved"] / GIB for r in tl], color=INK, lw=1.4, ls="--", label="reserved")
    ax.axhline(demo["cap_gib"], color=ORANGE, lw=2)
    ax.text(t[0], demo["cap_gib"] + 0.08, f"limit {demo['cap_gib']:g} GiB", fontsize=13, color=INK)
    ax.set(xlim=(t[0], t[-1]), ylim=(0, demo["cap_gib"] * 1.12))
    ax.set_xlabel("time [s]", fontsize=13)
    ax.set_ylabel("GPU memory [GiB]", fontsize=13)
    ax.tick_params(labelsize=12)
    ax.legend(loc="lower right", fontsize=12, ncol=3, framealpha=0.95)
    ax.set_title(f"Loading and the first {requests} requests (RTX A5000)", fontsize=14)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, out / "memory_timeline.png")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="results/low_bits")
    p.add_argument("--av2", default="results/av2")
    p.add_argument("--sizes", default="results/weight_sizes.json")
    p.add_argument("--demo", default="results/compact_mix/mix_int8.json", help="report of a2b.compact demo")
    p.add_argument("--out", default="figures")
    a = p.parse_args()
    sizes, out = json.loads(Path(a.sizes).read_text()), Path(a.out)
    parts(sizes, out)
    tradeoff(sizes, Path(a.runs), Path(a.av2), out)
    awq(Path(a.runs), out)
    timeline(json.loads(Path(a.demo).read_text()), out)


if __name__ == "__main__":
    main()
