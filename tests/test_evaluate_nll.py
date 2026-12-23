import json

import torch

from a2b.evaluate import cot_nll
from a2b.train import _scan_packs


def test_cot_nll_targets_are_last_cot_len_tokens():
    V, L, cot_len = 7, 12, 4
    ids = torch.randint(0, V, (1, L))
    logits = torch.full((cot_len, V), -50.0)
    for j in range(cot_len):  # row j predicts token L - cot_len + j
        logits[j, ids[0, L - cot_len + j]] = 50.0
    assert cot_nll(logits, ids, cot_len) < 1e-3
    # the old off-by-one target (cot_len + 1 tokens) cannot match the row count
    shifted = ids[0, -(cot_len + 1):-1]
    assert cot_nll(logits, ids, cot_len) < torch.nn.functional.cross_entropy(logits, shifted)


def test_scan_packs_matches_by_file_name(tmp_path):
    (tmp_path / "abc-def_123.safetensors").write_bytes(b"not a real pack")
    (tmp_path / "other_9.safetensors").write_bytes(b"x")
    cot = tmp_path / "cot.jsonl"
    cot.write_text(json.dumps({"clip_id": "abc-def", "t0_us": 123, "ids": [1, 2], "ok": True}) + "\n")
    items = _scan_packs(str(tmp_path), str(cot))
    assert [(p.name, ids) for p, ids in items] == [("abc-def_123.safetensors", [1, 2])]
