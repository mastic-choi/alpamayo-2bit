"""Argoverse 2 Sensor (val) samples as Alpamayo model inputs.

Images: Argoverse 2 (Argo AI), CC BY-NC-SA 4.0, https://www.argoverse.org/about.html (Terms of Use, section License).
Downloads only city_SE3_egovehicle.feather, calibration/ and the camera jpgs a sample needs (anonymous HTTPS, no aws CLI).
    python -m a2b.av2 pack --model $M --data $A/data/av2 --out $A/packs/av2 [--n 100 --seed 0]

Camera mapping (indices as the official loader): 0 cross_left <- ring_front_left, 1 front_wide <- ring_front_center,
2 cross_right <- ring_front_right, 6 front_tele <- center crop of ring_front_center with a 30 degree horizontal FOV.
AV2 images are undistorted pinhole images (av2-api ignores k1..k3), so the crop and the overlays use fx, fy, cx, cy only.
"""
import argparse
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.spatial.transform as spt
import torch

from a2b.data import EGO_KEYS, get_processor, save_pack

BASE = "https://s3.amazonaws.com/argoverse"
VAL = "datasets/av2/sensor/val/"
CAMS = {0: "ring_front_left", 1: "ring_front_center", 2: "ring_front_right", 6: "ring_front_center"}  # idx -> source
HIST, FUT, DT_NS = 16, 64, 100_000_000
TELE_FOV_DEG = 30.0


def ls(prefix: str, delimiter: str = "") -> list[str]:
    keys, token = [], ""
    while True:
        url = f"{BASE}?list-type=2&prefix={prefix}" + (f"&delimiter={delimiter}" if delimiter else "") + token
        root = ET.fromstring(urllib.request.urlopen(url, timeout=60).read())
        ns = {"s": root.tag.split("}")[0][1:]}
        keys += [e.text for e in root.findall("s:Contents/s:Key", ns) + root.findall("s:CommonPrefixes/s:Prefix", ns)]
        if root.findtext("s:IsTruncated", namespaces=ns) != "true":
            return keys
        token = "&continuation-token=" + urllib.request.quote(root.findtext("s:NextContinuationToken", namespaces=ns))


def fetch(key: str, dst: Path) -> Path:
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        tmp.write_bytes(urllib.request.urlopen(f"{BASE}/{key}", timeout=60).read())
        tmp.replace(dst)
    return dst


def t0_window(ts_ns: np.ndarray) -> tuple[int, int]:
    """Earliest and latest t0 with 16 history points (1.5 s) and 64 future points (6.4 s) inside the pose range."""
    return int(ts_ns[0]) + (HIST - 1) * DT_NS, int(ts_ns[-1]) - FUT * DT_NS


def to_ego(poses: pd.DataFrame, t0_ns: int) -> dict[str, torch.Tensor]:
    """Same output as load_physical_aiavdataset: xyz and rot in the ego frame at t0 (x forward, y left, z up)."""
    ts = poses.timestamp_ns.to_numpy()
    rot = spt.Rotation.from_quat(poses[["qx", "qy", "qz", "qw"]].to_numpy())
    slerp = spt.Slerp(ts, rot)
    xyz = poses[["tx_m", "ty_m", "tz_m"]].to_numpy()

    def at(t):
        t = np.asarray(t)
        assert t.min() >= ts[0] and t.max() <= ts[-1], "time window outside the pose range"
        return np.stack([np.interp(t, ts, xyz[:, d]) for d in range(3)], 1), slerp(t)

    h_xyz, h_rot = at(t0_ns + np.arange(-(HIST - 1), 1) * DT_NS)
    f_xyz, f_rot = at(t0_ns + np.arange(1, FUT + 1) * DT_NS)
    t0_xyz, inv = h_xyz[-1], h_rot[-1].inv()
    out = {
        "ego_history_xyz": inv.apply(h_xyz - t0_xyz), "ego_history_rot": (inv * h_rot).as_matrix(),
        "ego_future_xyz": inv.apply(f_xyz - t0_xyz), "ego_future_rot": (inv * f_rot).as_matrix(),
    }
    return {k: torch.from_numpy(v).float()[None, None] for k, v in out.items()}


def select(n: int, seed: int) -> list[tuple[str, float]]:
    """n logs of the val split (seed) and a uniform draw u in [0,1) that places t0 inside the valid window."""
    logs = sorted(p.split("/")[-2] for p in ls(VAL, "/"))
    rng = np.random.default_rng(seed)
    return [(logs[i], float(rng.random())) for i in rng.choice(len(logs), n, replace=False)]


def nearest(names: list[int], t_ns: int) -> int:
    return names[int(np.abs(np.asarray(names) - t_ns).argmin())]


def build(log: str, u: float, root: Path) -> dict:
    """Download what the sample needs and return the model input dict (plus timestamps and intrinsics)."""
    d = root / log
    pre = VAL + log + "/"
    poses = pd.read_feather(fetch(pre + "city_SE3_egovehicle.feather", d / "city_SE3_egovehicle.feather"))
    calib = {n: pd.read_feather(fetch(f"{pre}calibration/{n}.feather", d / "calibration" / f"{n}.feather"))
             for n in ("intrinsics", "egovehicle_SE3_sensor")}
    lo, hi = t0_window(poses.timestamp_ns.to_numpy())
    stamps = {}
    for cam in sorted(set(CAMS.values())):
        stamps[cam] = sorted(int(re.search(r"(\d+)\.jpg$", k).group(1)) for k in ls(f"{pre}sensors/cameras/{cam}/"))
    # snap t0 to a front-center frame; the 4 frames need t0-0.3 s too
    t0 = nearest(stamps["ring_front_center"], int(lo + u * (hi - lo)))
    assert lo <= t0 <= hi, (log, t0, lo, hi)
    want = t0 + np.arange(-3, 1) * DT_NS
    ts = {cam: [nearest(stamps[cam], int(t)) for t in want] for cam in stamps}
    from PIL import Image

    def load(cam, t):
        key = f"{pre}sensors/cameras/{cam}/{t}.jpg"
        return np.asarray(Image.open(fetch(key, d / "sensors" / cam / f"{t}.jpg")).convert("RGB"))

    intr = calib["intrinsics"].set_index("sensor_name").loc["ring_front_center"]
    half_w = intr.fx_px * np.tan(np.radians(TELE_FOV_DEG / 2))
    w, h = int(round(2 * half_w)), int(round(2 * half_w * 9 / 16))  # 16:9 like the front tele camera
    x0, y0 = int(round(intr.cx_px - w / 2)), int(round(intr.cy_px - h / 2))
    frames, idx, stamp_rows = [], sorted(CAMS), []
    for i in idx:
        cam = CAMS[i]
        imgs = [load(cam, t) for t in ts[cam]]
        if i == 6:
            imgs = [im[y0:y0 + h, x0:x0 + w] for im in imgs]
        frames.append([torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1) for im in imgs])
        stamp_rows.append(ts[cam])
    return {
        **to_ego(poses, t0), "image_frames": frames, "camera_indices": torch.tensor(idx), "t0_ns": t0, "clip_id": log,
        "frame_timestamps_ns": stamp_rows, "tele_crop": [x0, y0, w, h],
    }


def pack_data(data: dict, processor, out_dir: Path) -> Path:
    from alpamayo1_5 import helper

    # create_message wants one (N,C,H,W) tensor; the AV2 cameras differ in size, so put the real images in afterwards
    msgs = helper.create_message(frames=torch.zeros(sum(map(len, data["image_frames"])), 3, 1, 1), camera_indices=data["camera_indices"],
                                 num_frames_per_camera=len(data["image_frames"][0]))
    imgs = iter(f for cam in data["image_frames"] for f in cam)
    for part in msgs[1]["content"]:
        if part["type"] == "image":
            part["image"] = next(imgs)
    inputs = processor.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=False, continue_final_message=True, return_dict=True, return_tensors="pt")
    t0_us = data["t0_ns"] // 1000
    path = out_dir / f"{data['clip_id']}_{t0_us}.safetensors"
    save_pack({"tokenized_data": dict(inputs), **{k: data[k] for k in EGO_KEYS}}, path,
              {"clip_id": data["clip_id"], "t0_us": t0_us})
    return path


def _pack_cli(a: argparse.Namespace) -> None:
    out, root = Path(a.out), Path(a.data)
    out.mkdir(parents=True, exist_ok=True)
    samples = select(a.n, a.seed)
    processor = get_processor(a.model)
    meta = out / "samples.jsonl"
    done = {json.loads(line)["clip_id"] for line in meta.read_text().splitlines()} if meta.exists() else set()
    for k, (log, u) in enumerate(samples):
        if log in done:
            continue
        try:
            data = build(log, u, root)
            data["image_frames"] = [cam[-a.frames:] for cam in data["image_frames"]]  # t0 에 가까운 것만 남긴다
            data["frame_timestamps_ns"] = [ts[-a.frames:] for ts in data["frame_timestamps_ns"]]
            path = pack_data(data, processor, out)
        except Exception as e:  # keep going; failures are listed for a later retry
            with open(out / "failures.jsonl", "a") as f:
                f.write(json.dumps({"clip_id": log, "error": repr(e)}) + "\n")
            continue
        with open(meta, "a") as f:
            f.write(json.dumps({"clip_id": log, "t0_ns": data["t0_ns"], "camera_indices": data["camera_indices"].tolist(),
                                "frame_timestamps_ns": data["frame_timestamps_ns"], "tele_crop": data["tele_crop"]}) + "\n")
        print(f"[{k + 1}/{len(samples)}] {path.name}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["pack"])
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frames", type=int, default=4, choices=[1, 2, 3, 4], help="frames per camera")
    _pack_cli(p.parse_args())


if __name__ == "__main__":
    main()
