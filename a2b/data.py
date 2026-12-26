import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file, save_file

EGO_KEYS = ("ego_history_xyz", "ego_history_rot", "ego_future_xyz", "ego_future_rot")


# Adapted from NVlabs/alpamayo1.5 (Apache-2.0): Alpamayo1_5.from_pretrained setup
def load_model(model_dir: str, device: str = "cuda"):
    """Alpamayo1_5 in bf16 with sdpa attention (flash-attn is not installed), eval mode."""
    from alpamayo1_5.config import Alpamayo1_5Config
    from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5

    config = Alpamayo1_5Config.from_pretrained(model_dir)
    # the config defaults to flash_attention_2 and the VLM is built from config.attn_implementation
    config.attn_implementation = "sdpa"
    model = Alpamayo1_5.from_pretrained(
        model_dir, config=config, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": device},
    )
    return model.eval()


def select_train(
    meta_dir: str,
    n_clips: int = 200,
    t0s_us: tuple[int, ...] = (2_000_000, 5_100_000, 8_000_000, 11_000_000),
    seed: int = 0,
) -> list[tuple[str, int]]:
    meta = Path(meta_dir)
    split = pd.read_parquet(meta / "splits/alpamayo_aligned.parquet")
    valid = pd.read_parquet(meta / "clip_index.parquet")["clip_is_valid"]
    ids = sorted(i for i in split.index[split["split"] == "train"] if i in valid.index and valid[i])
    chosen = np.random.default_rng(seed).choice(ids, n_clips, replace=False)
    return [(str(c), int(t)) for c in chosen for t in t0s_us]


def select_eval(meta_dir: str, n: int = 100, seed: int = 0) -> list[tuple[str, int]]:
    df = pd.read_parquet(Path(meta_dir) / "splits/challenging_scenarios.parquet")
    pairs = sorted((str(c), int(t)) for c, ts in df["t0"].items() for t in ts)
    idx = np.random.default_rng(seed).choice(len(pairs), n, replace=False)
    return [pairs[i] for i in idx]


# Adapted from NVlabs/alpamayo1.5 (Apache-2.0): ReasoningVLA._build_tokenizer and helper.get_processor
def get_processor(model_dir: str):
    from alpamayo1_5 import helper
    from alpamayo1_5.config import Alpamayo1_5Config
    from alpamayo1_5.models.base_model import ReasoningVLA

    config = Alpamayo1_5Config.from_pretrained(model_dir)
    # _build_tokenizer does not use self, so it runs unbound and no weights are loaded
    tokenizer = ReasoningVLA._build_tokenizer(None, config)
    return helper.get_processor(tokenizer)


def save_pack(tensors: dict, path: str | Path, meta: dict) -> None:
    """tensors: {"tokenized_data": {...}, "ego_history_xyz": ..., ...}; meta: clip_id, t0_us."""
    flat = {}
    for k, v in tensors["tokenized_data"].items():
        v = torch.as_tensor(v).cpu()
        flat[f"tok.{k}"] = (v.to(torch.bfloat16) if v.is_floating_point() else v).contiguous()
    for k in EGO_KEYS:
        flat[k] = tensors[k].cpu().float().contiguous()
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    save_file(flat, str(tmp), metadata={"clip_id": str(meta["clip_id"]), "t0_us": str(meta["t0_us"])})
    os.replace(tmp, path)


def load_pack(path: str | Path) -> dict:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        md = f.metadata()
    sd = load_file(str(path))
    pack = {"tokenized_data": {k[4:]: v for k, v in sd.items() if k.startswith("tok.")}}
    pack.update({k: sd[k] for k in EGO_KEYS})
    pack["meta"] = {"clip_id": md["clip_id"], "t0_us": int(md["t0_us"])}
    return pack


def mirror(pack: dict) -> dict:
    """The same scene seen in a mirror: every image flipped left-right, cross-left and cross-right cameras swapped, y negated."""
    tok = dict(pack["tokenized_data"])
    grids = tok["image_grid_thw"].tolist()
    assert len(grids) == 16 and grids[:4] == grids[8:12], "expects 4 frames of cross_left, front, cross_right, tele"
    flipped = []
    for img, (t, h, w) in zip(tok["pixel_values"].split([t * h * w for t, h, w in grids]), grids):
        x = img.reshape(t, h // 2, w // 2, 2, 2, 3, 2, 16, 16)  # patch order of the Qwen-VL processor (merge size 2)
        flipped.append(x.flip(2, 4, 8).reshape(img.shape))
    tok["pixel_values"] = torch.cat(flipped[8:12] + flipped[4:8] + flipped[:4] + flipped[12:])
    m = torch.tensor([1.0, -1.0, 1.0])
    ego = {k: pack[k] * m if k.endswith("xyz") else pack[k] * m[:, None] * m for k in EGO_KEYS}
    return {**pack, **ego, "tokenized_data": tok}


# Adapted from NVlabs/alpamayo1.5 (Apache-2.0): examples/inference code (create_message, apply_chat_template)
def pack_one(clip_id: str, t0_us: int, processor, out_dir: str | Path, avdi=None) -> Path:
    from alpamayo1_5 import helper
    from alpamayo1_5.load_physical_aiavdataset import load_physical_aiavdataset

    data = load_physical_aiavdataset(clip_id, t0_us, avdi=avdi)
    messages = helper.create_message(
        frames=data["image_frames"].flatten(0, 1), camera_indices=data["camera_indices"]
    )
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        continue_final_message=True,
        return_dict=True,
        return_tensors="pt",
    )
    path = Path(out_dir) / f"{clip_id}_{t0_us}.safetensors"
    save_pack(
        {"tokenized_data": dict(inputs), **{k: data[k] for k in EGO_KEYS}},
        path,
        {"clip_id": clip_id, "t0_us": t0_us},
    )
    return path


def _pack_cli(a: argparse.Namespace) -> None:
    import physical_ai_av

    samples = select_train(a.meta) if a.which == "train" else select_eval(a.meta)
    if a.limit:
        samples = samples[: a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    processor = get_processor(a.model)
    avdi = physical_ai_av.PhysicalAIAVDatasetInterface()
    done = 0
    t_start = time.time()
    for i, (clip_id, t0_us) in enumerate(samples):
        if (out / f"{clip_id}_{t0_us}.safetensors").exists():
            continue
        try:
            pack_one(clip_id, t0_us, processor, out, avdi=avdi)
            done += 1
        except Exception as e:  # keep going; failures are listed for a later retry
            with open(out / "failures.jsonl", "a") as f:
                f.write(json.dumps({"clip_id": clip_id, "t0_us": t0_us, "error": repr(e)}) + "\n")
        print(f"[{i + 1}/{len(samples)}] {(time.time() - t_start) / max(done, 1):.1f} s/sample", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("pack")
    s.add_argument("--which", choices=["train", "eval"], required=True)
    s.add_argument("--meta", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--limit", type=int)
    s.set_defaults(fn=_pack_cli)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
