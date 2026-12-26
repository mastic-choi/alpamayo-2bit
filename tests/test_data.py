import numpy as np
import pandas as pd
import torch

from a2b.data import load_pack, save_pack, select_eval, select_train


def _meta(tmp_path):
    (tmp_path / "splits").mkdir()
    ids = [f"clip{i:03d}" for i in range(30)]
    split = ["train"] * 20 + ["test"] * 6 + ["alpasim"] * 4
    pd.DataFrame({"split": split}, index=pd.Index(ids, name="clip_id")).to_parquet(
        tmp_path / "splits/alpamayo_aligned.parquet")
    valid = [i % 5 != 0 for i in range(30)]  # clips 0, 5, 10, ... invalid
    pd.DataFrame({"clip_is_valid": valid, "chunk": 0}, index=pd.Index(ids, name="clip_id")).to_parquet(
        tmp_path / "clip_index.parquet")
    pd.DataFrame(
        {"split": "test", "t0": [[1_000_000 * (j + 1) for j in range(i % 4 + 1)] for i in range(10)]},
        index=pd.Index(ids[20:30], name="clip_id"),
    ).to_parquet(tmp_path / "splits/challenging_scenarios.parquet")
    return str(tmp_path)


def test_select_train(tmp_path):
    meta = _meta(tmp_path)
    t0s = (2_000_000, 5_100_000)
    out = select_train(meta, n_clips=8, t0s_us=t0s, seed=0)
    assert len(out) == 16
    clips = {c for c, _ in out}
    assert len(clips) == 8
    split = pd.read_parquet(tmp_path / "splits/alpamayo_aligned.parquet")
    valid = pd.read_parquet(tmp_path / "clip_index.parquet")["clip_is_valid"]
    assert all(split.loc[c, "split"] == "train" and valid[c] for c in clips)
    assert all(sum(1 for c, t in out if c == k) == 2 for k in clips)
    assert out == select_train(meta, n_clips=8, t0s_us=t0s, seed=0)
    assert out != select_train(meta, n_clips=8, t0s_us=t0s, seed=1)


def test_select_eval(tmp_path):
    meta = _meta(tmp_path)
    df = pd.read_parquet(tmp_path / "splits/challenging_scenarios.parquet")
    total = sum(len(t) for t in df["t0"])
    assert len(select_eval(meta, n=total)) == total  # t0 lists are exploded
    out = select_eval(meta, n=7, seed=0)
    assert len(out) == len(set(out)) == 7
    assert out == select_eval(meta, n=7, seed=0)
    allowed = {(c, t) for c, ts in df["t0"].items() for t in ts}
    assert set(out) <= allowed and all(isinstance(t, int) for _, t in out)


def test_pack_roundtrip(tmp_path):
    tok = {"input_ids": torch.arange(10)[None], "pixel_values": torch.randn(4, 6),
           "image_grid_thw": torch.tensor([[1, 2, 2]])}
    ego = {"ego_history_xyz": torch.randn(1, 1, 16, 3), "ego_history_rot": torch.randn(1, 1, 16, 3, 3),
           "ego_future_xyz": torch.randn(1, 1, 64, 3), "ego_future_rot": torch.randn(1, 1, 64, 3, 3)}
    p = tmp_path / "a_5100000.safetensors"
    save_pack({"tokenized_data": tok, **ego}, p, {"clip_id": "a", "t0_us": 5_100_000})
    assert [x.name for x in tmp_path.iterdir()] == [p.name]  # temp file renamed away
    got = load_pack(p)
    assert got["meta"] == {"clip_id": "a", "t0_us": 5_100_000}
    td = got["tokenized_data"]
    assert td["pixel_values"].dtype == torch.bfloat16
    assert torch.equal(td["pixel_values"], tok["pixel_values"].bfloat16())
    assert td["input_ids"].dtype == torch.int64 and torch.equal(td["input_ids"], tok["input_ids"])
    assert td["image_grid_thw"].dtype == torch.int64
    for k, v in ego.items():
        assert got[k].dtype == torch.float32 and torch.equal(got[k], v)


def test_mirror_flips_pixels_swaps_side_cameras_and_undoes_itself():
    import torch

    from a2b.data import EGO_KEYS, mirror

    grids = [[1, 4, 6]] * 4 + [[1, 6, 4]] * 4 + [[1, 4, 6]] * 4 + [[1, 2, 8]] * 4

    def patches(img):  # as the Qwen-VL processor: [2, 3, H, W] -> one row per patch
        h, w = img.shape[2] // 16, img.shape[3] // 16
        return img.reshape(1, 2, 3, h // 2, 2, 16, w // 2, 2, 16).permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(h * w, -1)

    imgs = [torch.randn(2, 3, h * 16, w * 16) for _, h, w in grids]
    pack = {"tokenized_data": {"pixel_values": torch.cat([patches(i) for i in imgs]), "image_grid_thw": torch.tensor(grids)},
            **{k: torch.randn(1, 1, 5, 3) if k.endswith("xyz") else torch.randn(1, 1, 5, 3, 3) for k in EGO_KEYS}}
    m = mirror(pack)
    want = [i.flip(-1) for i in imgs[8:12] + imgs[4:8] + imgs[:4] + imgs[12:]]
    assert torch.equal(m["tokenized_data"]["pixel_values"], torch.cat([patches(i) for i in want]))
    assert torch.equal(m["ego_future_xyz"][..., 1], -pack["ego_future_xyz"][..., 1])
    v = torch.randn(3)
    s = torch.tensor([1.0, -1, 1])
    assert torch.allclose(m["ego_future_rot"][0, 0, 0] @ (v * s), (pack["ego_future_rot"][0, 0, 0] @ v) * s, atol=1e-5)
    back = mirror(m)
    assert all(torch.equal(back[k], pack[k]) for k in EGO_KEYS) and torch.equal(back["tokenized_data"]["pixel_values"], pack["tokenized_data"]["pixel_values"])
