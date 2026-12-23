import json

import numpy as np

from a2b.evaluate import summary_text
from a2b.metrics import ade, bootstrap_ci, min_ade


def test_ade_hand_computed():
    gt = np.zeros((64, 2))
    pred = np.zeros((2, 64, 2))
    pred[0, :, 0] = 3.0  # constant 3 m offset
    pred[1, :, 1] = 1.0
    pred[1, 50:, 1] = 11.0  # larger error only after 5 s
    full = ade(pred, gt)
    assert np.allclose(full[0], 3.0)
    assert np.allclose(full[1], (50 * 1.0 + 14 * 11.0) / 64)
    at5 = ade(pred, gt, horizon=50)
    assert np.allclose(at5, [3.0, 1.0])
    assert min_ade(pred, gt, horizon=50) == 1.0
    assert np.isclose(min_ade(pred, gt), 3.0)  # candidate 0 wins over the full horizon


def test_bootstrap_ci_constant_and_coverage():
    m, lo, hi = bootstrap_ci(np.full(20, 2.5))
    assert lo == hi == m == 2.5
    x = np.random.default_rng(1).normal(1.0, 0.5, 100)
    m, lo, hi = bootstrap_ci(x, n_boot=2000)
    assert lo < m < hi and np.isclose(m, x.mean())
    assert bootstrap_ci(x, n_boot=200) == bootstrap_ci(x, n_boot=200)


def _row(cond, i, a6, a5, fail, **kw):
    return {"clip_id": f"c{i}", "t0_us": 1, "cond": cond, "min_ade_6p4": a6, "min_ade_5": a5,
            "cot_fail": fail, "n_cand": 6, **kw}


def test_summary_paired(tmp_path):
    rows = [_row("bf16", i, 1.0 + i, 0.5 + i, 0) for i in range(4)]
    rows += [_row("w2", i, 2.0 + i, 1.5 + i, 3) for i in range(4)]
    rows += [_row("w2", 9, 5.0, 5.0, 0)]  # unmatched sample is excluded from the pair stats
    rows += [{"clip_id": f"c{i}", "t0_us": 1, "cond": c, "nll": n}
             for i in range(4) for c, n in (("bf16", 0.5), ("w2", 0.75))]
    f = tmp_path / "r.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows))
    text = summary_text([str(f)])
    lines = text.splitlines()
    bf, w2 = [l for l in lines if l.startswith("| bf16")][0], [l for l in lines if l.startswith("| w2 |")]
    assert "| 4 | 2.500 [" in bf and "| 0.000 | 0.500 [" in bf
    first = w2[0]
    assert "| 5 |" in first and "| 0.400 |" in first  # 12 failures / 30 candidates
    paired = w2[1]
    assert "| 4 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.250 [0.250, 0.250] |" in paired
