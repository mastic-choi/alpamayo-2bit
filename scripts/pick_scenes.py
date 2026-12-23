"""Pick 8 eval scenes for figures. Usage: pick_scenes.py RESULTS_DIR PACKS_DIR OUT_JSON  (run where the packs are)"""
import json
import sys
from pathlib import Path

import numpy as np

from a2b.data import load_pack

res, packs, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]


def load(name):
    return {(r["clip_id"], r["t0_us"]): r["min_ade_6p4"] for r in map(json.loads, (res / name).read_text().splitlines())}


b, w, wl = load("bf16.jsonl"), load("w2.jsonl"), load("w2_lora.jsonl")
keys = sorted(b.keys() & w.keys() & wl.keys())
helps = sorted(keys, key=lambda k: -(w[k] - wl[k]) if w[k] > b[k] else 1e9)
chosen = helps[:3]
med = np.median([b[k] for k in keys])
chosen += [k for k in sorted(keys, key=lambda k: abs(b[k] - med)) if k not in chosen][:3]
geo = {}
for k in keys:
    gt = load_pack(packs / f"{k[0]}_{k[1]}.safetensors")["ego_future_xyz"][0, 0].numpy()
    geo[k] = (np.abs(gt[:, 1]).max(), gt[-1, 0])
chosen.append(next(k for k in sorted(keys, key=lambda k: -geo[k][1 - 1]) if k not in chosen))  # strongest turn
chosen.append(next(k for k in sorted(keys, key=lambda k: geo[k][1]) if k not in chosen))  # shortest distance (stop)
names = [f"{c}_{t}" for c, t in chosen]
Path(out).write_text(json.dumps(names))
for k, n in zip(chosen, names):
    print(n, f"bf16={b[k]:.2f} w2={w[k]:.2f} w2+lora={wl[k]:.2f} maxlat={geo[k][0]:.1f} xend={geo[k][1]:.1f}")
