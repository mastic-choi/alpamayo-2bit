"""Argoverse 2 Sensor TRAIN samples for the Recover-LoRA (the val split is the eval set, never used here).

    python -m a2b.av2_train pack --model $M --data $A/data/av2_train --out $A/packs/av2_train [--n-logs 200 --n-t0 4 --seed 0]
Same camera mapping, tele crop, frame times and pack format as a2b.av2; only the s3 split and the t0 draw differ.
Images: Argoverse 2 (Argo AI), CC BY-NC-SA 4.0.
"""
import argparse
import functools
import json
from pathlib import Path

import numpy as np

from a2b import av2

TRAIN = "datasets/av2/sensor/train/"


def select(n_logs: int, n_t0: int, seed: int) -> list[tuple[str, float]]:
    """n_logs train logs (seed); per log one u in each of n_t0 equal slices of the valid t0 window."""
    logs = sorted(p.split("/")[-2] for p in av2.ls(TRAIN, "/"))
    rng = np.random.default_rng(seed)
    chosen = [logs[i] for i in rng.choice(len(logs), n_logs, replace=False)]
    return [(log, float((k + rng.random()) / n_t0)) for log in chosen for k in range(n_t0)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["pack"])
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-logs", type=int, default=200)
    p.add_argument("--n-t0", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    av2.VAL = TRAIN  # av2.build reads this module global
    av2.ls = functools.lru_cache(maxsize=None)(av2.ls)  # one listing per camera and log, not per t0
    out, root = Path(a.out), Path(a.data)
    out.mkdir(parents=True, exist_ok=True)
    samples = select(a.n_logs, a.n_t0, a.seed)
    processor = av2.get_processor(a.model)
    meta = out / "samples.jsonl"
    done = {(r["clip_id"], r["t0_ns"]) for r in map(json.loads, meta.read_text().splitlines())} if meta.exists() else set()
    for k, (log, u) in enumerate(samples):
        try:
            data = av2.build(log, u, root)
            if (log, data["t0_ns"]) in done:
                continue
            path = av2.pack_data(data, processor, out)
        except Exception as e:  # keep going; failures are listed for a later retry
            with open(out / "failures.jsonl", "a") as f:
                f.write(json.dumps({"clip_id": log, "u": u, "error": repr(e)}) + "\n")
            continue
        with open(meta, "a") as f:
            f.write(json.dumps({"clip_id": log, "t0_ns": data["t0_ns"], "camera_indices": data["camera_indices"].tolist(),
                                "frame_timestamps_ns": data["frame_timestamps_ns"], "tele_crop": data["tele_crop"]}) + "\n")
        print(f"[{k + 1}/{len(samples)}] {path.name}", flush=True)


if __name__ == "__main__":
    main()
