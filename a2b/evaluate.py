import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from a2b import heal
from a2b.metrics import ade, bootstrap_ci, min_ade
from a2b.quant import DEPLOY

CONDS = ["bf16", "w4", "w3", "w2", "w2_down16", *DEPLOY]


def _layers(model):
    return model.vlm.model.language_model.layers


def _prepare(model, cond: str, lora: str | None, low: str | None = None, awq: str | None = None,
             shift: str | None = None) -> None:
    from safetensors.torch import load_file

    from a2b.quant import fake_quant_named, materialize_cache, quantize_layers

    if awq:
        from a2b.awq import apply

        assert cond != "bf16", "--awq needs a quantized cond"
        print(f"awq: {apply(model, awq, low or '')} groups", flush=True)
    if shift:
        from a2b import shift as sh

        means = sh.load(shift)
        mlp = set(sh.linears(model, ""))  # names only: a kept module keeps its BF16 weights on the GPU
        want = sh.outputs(sh.linears(model, low or ""), means)
    if cond != "bf16":
        quantize_layers(_layers(model), "w2" if cond in DEPLOY else cond, lora_r=0)  # deploy_*: MLP is w2
        if shift:
            print(f"MLP: relative shift removed {sh.correct(sh.linears(model, ''), means, want):.4f}", flush=True)
        # dequantize once and merge the adapter on the fly; same numbers as packed, no extra GPU copies
        materialize_cache(_layers(model), lora_sd=load_file(lora) if lora else None)
        if cond in DEPLOY:  # INT8 round trip in place: same numbers as the packed INT8 modules
            fake_quant_named(model, cond)
    elif lora:
        raise ValueError("--lora needs a quantized cond")
    for parts, bits in heal.parse(low or ""):  # extra non-MLP parts at this many bits (accuracy only, in place)
        print(f"low {parts}:{bits}: {len(fake_quant_named(model, parts, bits))} modules", flush=True)
    if shift:  # before the non-MLP LoRA is merged: it was trained on weights without this
        rest = {n: m for n, m in sh.linears(model, low or "").items() if n not in mlp}
        if rest:
            print(f"{low}: relative shift removed {sh.correct(rest, means, want):.4f}", flush=True)
    if lora:  # LoRA of the non-MLP parts, if the file has any
        n = heal.merge(model, load_file(lora))
        print(f"merged {n} non-MLP LoRA modules", flush=True)
    import gc

    import torch

    gc.collect()
    torch.cuda.empty_cache()  # return the fragmented cache; the last GiB matters on 24GB


def _done_keys(out: Path) -> set[tuple[str, int]]:
    if not out.exists():
        return set()
    rows = (json.loads(line) for line in out.read_text().splitlines() if line.strip())
    return {(r["clip_id"], r["t0_us"]) for r in rows}


def _pack_files(packs: str) -> list[Path]:
    return sorted(Path(packs).glob("*.safetensors"))


def _skip_cot(model) -> None:
    """Force the two closing tokens right away, so the VLM writes no reasoning text before the trajectory."""
    import torch
    from transformers import LogitsProcessorList

    ids = model.tokenizer.convert_tokens_to_ids(["<|cot_end|>", "<|traj_future_start|>"])
    assert ids == [155678, 155681], ids  # the tail of every teacher CoT in results/av2/cot_av2.jsonl
    orig = model.vlm.generate

    def generate(*args, **kw):
        start = kw["input_ids"].shape[1]

        def force(input_ids, scores):
            out = torch.full_like(scores, float("-inf"))
            out[:, ids[min(input_ids.shape[1] - start, 1)]] = 0
            return out

        kw["logits_processor"] = LogitsProcessorList([*(kw.get("logits_processor") or []), force])
        return orig(*args, **kw)

    model.vlm.generate = generate


# Adapted from NVlabs/alpamayo1.5 (Apache-2.0): sample_trajectories_from_data_with_vlm_rollout call and _find_eos_offset
def _sample(model, pack: dict, n_cand: int, chunk: int, seed: int, idx: int):
    """Returns pred_xy [n_cand,64,2], cot texts, per-candidate bool 'has anchor'."""
    import torch
    from alpamayo1_5 import helper

    inputs = helper.to_device(
        {
            "tokenized_data": pack["tokenized_data"],
            "ego_history_xyz": pack["ego_history_xyz"],
            "ego_history_rot": pack["ego_history_rot"],
        },
        "cuda",
    )
    has_anchor: list[bool] = []
    orig = type(model)._find_eos_offset

    def spy(sequences, eos_token_id, device, warn=True):
        has_anchor.extend((sequences == eos_token_id).any(dim=1).tolist())
        return orig(sequences, eos_token_id, device, warn)

    model._find_eos_offset = spy
    preds, cots = [], []
    try:
        for c in range(n_cand // chunk):
            torch.cuda.manual_seed_all(seed * 1000003 + idx * 101 + c)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred_xyz, _, extra = model.sample_trajectories_from_data_with_vlm_rollout(
                    data=inputs, top_p=0.98, temperature=0.6, num_traj_samples=chunk,
                    max_generation_length=256, return_extra=True,
                )
            preds.append(pred_xyz.float().cpu().numpy()[0, 0, :, :, :2])  # [chunk,64,2]
            cots += [str(t) for t in extra["cot"].reshape(-1)]
    finally:
        del model._find_eos_offset  # back to the class staticmethod
    return np.concatenate(preds), cots, has_anchor


def _sample_oom(model, pack: dict, n_cand: int, chunk: int, seed: int, idx: int):
    """_sample, but out of memory (a CoT that never ends) is retried: same draw with an empty cache, then one candidate at a time.

    Returns (*_sample, chunk used). chunk 1 draws other candidates than chunk 2, so the row records it.
    """
    import gc

    import torch

    for c in (chunk, chunk, 1):
        try:
            return *_sample(model, pack, n_cand, c, seed, idx), c
        except torch.OutOfMemoryError as e:
            print(f"OOM idx={idx} chunk={c}: {str(e)[:80]}", flush=True)
        gc.collect()  # outside the except block, so the traceback no longer holds the tensors
        torch.cuda.empty_cache()
    raise RuntimeError(f"out of memory at idx={idx} even with chunk 1")


def _row(pack, pred_xy, cots, has_anchor, cond, n_cand, sec) -> dict:
    gt = pack["ego_future_xyz"][0, 0, :, :2].numpy()
    return {
        "clip_id": pack["meta"]["clip_id"], "t0_us": pack["meta"]["t0_us"], "cond": cond,
        "min_ade_6p4": min_ade(pred_xy, gt), "min_ade_5": min_ade(pred_xy, gt, 50),
        "ade": ade(pred_xy, gt).tolist(), "cot_fail": int(sum(not h for h in has_anchor)),
        "n_cand": n_cand, "cot": cots, "sec": sec,
    }


def _load(a: argparse.Namespace):
    """The model of `run` and `traj`: --compact, or --cond with --low and --lora; then --prune."""
    from a2b.data import load_model

    if a.compact:
        from a2b import compact

        model = compact.load(a.compact)
    else:
        model = load_model(a.model)
        _prepare(model, a.cond, a.lora, a.low, a.awq, getattr(a, "shift", None))
    if a.prune:
        from a2b.prune import install

        install(model, a.prune, a.keep)
    if getattr(a, "steps", None):
        assert model.diffusion.num_inference_steps == 10, model.diffusion.num_inference_steps
        model.diffusion.num_inference_steps = a.steps
    return model


def run(a: argparse.Namespace) -> None:
    import torch

    from a2b.data import load_pack

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = _done_keys(out)
    if len(done) >= len(_pack_files(a.packs)) > 0:
        print(f"{out}: all {len(done)} done", flush=True)
        return
    model = _load(a)
    if a.no_cot:
        _skip_cot(model)
    for idx, f in enumerate(_pack_files(a.packs)):
        pack = load_pack(f)
        m = pack["meta"]
        if (m["clip_id"], m["t0_us"]) in done:
            continue
        t = time.time()
        pred_xy, cots, has_anchor, chunk = _sample_oom(model, pack, a.n_cand, a.chunk, a.seed, idx)
        row = _row(pack, pred_xy, cots, has_anchor, a.cond, a.n_cand, time.time() - t)
        row["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        row["xy"] = np.round(pred_xy.astype(float), 2).tolist()  # [n_cand, 64, 2], to draw any scene later without a GPU
        if chunk != a.chunk:
            row["chunk"] = chunk
        if a.lora:
            row["lora"] = True
        if a.prune:
            row["removed_tokens"] = model._prune_state["removed"]
        for tag in (a.low, "awq" if a.awq else None, "shift" if a.shift else None, "nocot" if a.no_cot else None, f"{a.prune}{round(a.keep * 100)}" if a.prune else None, f"steps{a.steps}" if a.steps else None, a.tag):
            if tag:
                row["cond"] += "+" + tag
        with open(out, "a") as fo:
            fo.write(json.dumps(row) + "\n")
        print(f"{f.name} minADE={row['min_ade_6p4']:.3f} fail={row['cot_fail']} {row['sec']:.1f}s peak={row['peak_gib']:.2f}GiB", flush=True)


def nll(a: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F

    from a2b.data import load_model, load_pack
    from a2b.train import build_tf_inputs

    cots = {}
    for line in Path(a.cot).read_text().splitlines():
        r = json.loads(line)
        if r["ok"]:
            cots[(r["clip_id"], r["t0_us"])] = r["ids"]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = _done_keys(out)
    model = load_model(a.model)
    _prepare(model, a.cond, a.lora)
    for f in _pack_files(a.packs):
        pack = load_pack(f)
        key = (pack["meta"]["clip_id"], pack["meta"]["t0_us"])
        if key in done or key not in cots:
            continue
        inputs = build_tf_inputs(model, pack, cots[key], "cuda")
        cot_len = inputs.pop("cot_len")
        inputs.pop("cot_start")
        ids = inputs["input_ids"]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model.vlm(**inputs, logits_to_keep=cot_len + 1).logits[0, :-1].float()
        loss = cot_nll(logits, ids, cot_len)
        row = {"clip_id": key[0], "t0_us": key[1], "cond": a.cond, "nll": float(loss)}
        if a.lora:
            row["lora"] = True
        with open(out, "a") as fo:
            fo.write(json.dumps(row) + "\n")
        print(f"{f.name} nll={row['nll']:.4f}", flush=True)


def cot_nll(logits, ids, cot_len: int):
    """Mean NLL of the last cot_len tokens (CoT incl. anchor). logits: [cot_len, V] rows that predict them."""
    import torch.nn.functional as F

    assert logits.shape[0] == cot_len
    return F.cross_entropy(logits, ids[0, -cot_len:])


def _label(r: dict) -> str:
    return r["cond"] + ("+lora" if r.get("lora") else "")


def _fmt(values) -> str:
    m, lo, hi = bootstrap_ci(np.asarray(values))
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def summary_text(paths: list[str]) -> str:
    """Rows with minADE and rows with `nll` (possibly in other files) are merged by label."""
    ade_rows: dict[str, dict] = defaultdict(dict)
    nll_rows: dict[str, dict] = defaultdict(dict)
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["clip_id"], r["t0_us"])
            if "nll" in r:
                nll_rows[_label(r)][key] = r["nll"]
            else:
                ade_rows[_label(r)][key] = r
    labels = sorted(set(ade_rows) | set(nll_rows), key=lambda c: (c != "bf16", c))
    lines = [
        "| cond | n | minADE@6.4 mean [95% CI] | minADE@5 mean [95% CI] | CoT fail rate | NLL |",
        "|---|---|---|---|---|---|",
    ]
    for c in labels:
        rows = list(ade_rows[c].values())
        nl = list(nll_rows[c].values())
        if rows:
            fail = sum(r["cot_fail"] for r in rows) / sum(r["n_cand"] for r in rows)
            cells = [str(len(rows)), _fmt([r["min_ade_6p4"] for r in rows]),
                     _fmt([r["min_ade_5"] for r in rows]), f"{fail:.3f}"]
        else:
            cells = ["0", "-", "-", "-"]
        lines.append(f"| {c} | " + " | ".join(cells) + f" | {_fmt(nl) if nl else '-'} |")
    if "bf16" in labels:
        lines += ["", "Paired difference vs bf16 (cond - bf16, same clip_id and t0_us)", "",
                  "| cond | n pairs | Δ minADE@6.4 [95% CI] | Δ minADE@5 [95% CI] | Δ NLL [95% CI] |",
                  "|---|---|---|---|---|"]
        for c in labels:
            if c == "bf16":
                continue
            keys = ade_rows[c].keys() & ade_rows["bf16"].keys()
            nkeys = nll_rows[c].keys() & nll_rows["bf16"].keys()
            if not keys and not nkeys:
                continue

            def d(field):
                return _fmt([ade_rows[c][k][field] - ade_rows["bf16"][k][field] for k in sorted(keys)]) if keys else "-"

            dn = _fmt([nll_rows[c][k] - nll_rows["bf16"][k] for k in sorted(nkeys)]) if nkeys else "-"
            lines.append(f"| {c} | {len(keys)} | {d('min_ade_6p4')} | {d('min_ade_5')} | {dn} |")
    return "\n".join(lines)


def summary(a: argparse.Namespace) -> None:
    print(summary_text(a.files))


def _gpu_mem_of_this_pid() -> int | None:
    import os

    r = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    for line in r.stdout.splitlines():
        pid, mib = (x.strip() for x in line.split(","))
        if int(pid) == os.getpid():
            return int(mib)
    return None


# Adapted from NVlabs/alpamayo1.5 (Apache-2.0): Alpamayo1_5 / from_pretrained model construction
def _empty_model(model_dir: str, vlm_dir: str | None = None):
    """Alpamayo1_5 with meta parameters (buffers are real), eval mode."""
    import torch
    from accelerate import init_empty_weights

    from alpamayo1_5.config import Alpamayo1_5Config
    from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5

    config = Alpamayo1_5Config.from_pretrained(model_dir)
    if vlm_dir:
        config.vlm_name_or_path = vlm_dir
    config.attn_implementation = "sdpa"
    config._attn_implementation = "sdpa"  # PreTrainedModel.__init__ checks this one (default would be flash_attention_2)
    torch.set_default_dtype(torch.bfloat16)  # as from_pretrained(dtype=bf16) does while building
    with init_empty_weights():  # buffers stay real
        model = Alpamayo1_5(config)
    torch.set_default_dtype(torch.float32)
    return model.eval()


def _build_without_bf16_mlp(model_dir: str, packed: str, lora: str, cond: str = "w2"):
    """Load everything except the quantized weights (MLP, and the INT8 parts of deploy_*); those come from the packed file."""
    import torch
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open
    from safetensors.torch import load_file

    from a2b.quant import (QuantEmbedding, QuantLinear, load_lora_state_dict, load_packed, make_skeleton,
                           quantize_named)

    model = _empty_model(model_dir)
    layers = _layers(model)
    make_skeleton(layers, "w2", device="cuda")
    if cond in DEPLOY:
        quantize_named(model, cond, skeleton=True)
    load_packed(layers, packed, "cuda", model)
    skip = {n + ".weight" for n, m in model.named_modules() if isinstance(m, (QuantLinear, QuantEmbedding))}
    load_lora_state_dict(layers, load_file(lora))

    names = set(model.state_dict().keys())
    for shard in sorted(Path(model_dir).glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cuda") as f:
            for k in f.keys():
                if k in skip:
                    continue
                if k not in names:
                    raise KeyError(f"checkpoint key not in model: {k}")
                t = f.get_tensor(k)
                dtype = torch.bfloat16 if t.is_floating_point() else t.dtype
                set_module_tensor_to_device(model, k, "cuda", value=t, dtype=dtype)
                del t
    for n, _ in list(model.named_buffers()):
        set_module_tensor_to_device(model, n, "cuda")
    model.tie_weights()
    meta = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    assert not meta, f"meta tensors remain: {meta[:5]}"
    return model


def _bf16_probe(model_dir: str, cap_gib: float) -> dict:
    code = (
        "import torch; from a2b.data import load_model;"
        f"p=torch.cuda.get_device_properties(0).total_memory;"
        f"torch.cuda.set_per_process_memory_fraction({cap_gib}*2**30/p);"
        f"load_model({model_dir!r}); print('LOADED')"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    text = r.stdout + r.stderr
    return {"loaded": "LOADED" in r.stdout, "oom": "OutOfMemoryError" in text, "tail": text[-600:]}


class _Timeline:
    """Samples torch.cuda memory every `dt` seconds in a thread; `phase` is set by the caller."""

    def __init__(self, dt: float = 0.2):
        import threading

        self.dt, self.phase, self.rows, self.t0 = dt, "load", [], time.time()
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        import torch

        while not self._stop.is_set():
            self.rows.append({"t": time.time() - self.t0, "allocated": torch.cuda.memory_allocated(),
                              "reserved": torch.cuda.memory_reserved(), "phase": self.phase})
            time.sleep(self.dt)

    def start(self) -> None:
        self._th.start()

    def stop(self) -> None:
        self._stop.set()
        self._th.join()


def _mark_phases(model, tl: "_Timeline") -> None:
    """prefill = first VLM forward of generate, decode = later ones, diffusion = after generate returns."""
    orig = model.vlm.generate

    def generate(*a, **k):
        tl.phase, tl.calls = "prefill", 0
        tl.marks.append(("prefill", time.time() - tl.t0))
        out = orig(*a, **k)
        tl.phase = "diffusion"
        tl.marks.append(("diffusion", time.time() - tl.t0))
        return out

    def after_forward(_m, _i, _o):
        tl.calls += 1
        if tl.calls == 2 and tl.phase == "prefill":
            tl.phase = "decode"
            tl.marks.append(("decode", time.time() - tl.t0))

    tl.marks, tl.calls = [], 0
    model.vlm.generate = generate
    model.vlm.register_forward_hook(after_forward)


def _nvidia_smi_text() -> str:
    return subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout


def demo16(a: argparse.Namespace) -> None:
    import torch

    from a2b.data import load_pack

    report: dict = {"cap_gib": a.cap_gib, "cond": a.cond}
    if a.bf16_check:  # before this process takes any GPU memory
        report["bf16_check"] = _bf16_probe(a.model, a.cap_gib)
        print("bf16 check:", json.dumps({k: v for k, v in report["bf16_check"].items() if k != "tail"}), flush=True)
    cap = int(a.cap_gib * 2**30)
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory)
    tl = _Timeline()
    tl.start()
    model = _build_without_bf16_mlp(a.model, a.packed, a.lora, a.cond)
    tl.phase = "idle"
    tl.marks = []
    _mark_phases(model, tl)
    weight_bytes = sum(t.numel() * t.element_size() for t in [*model.parameters(), *model.buffers()])
    print(f"loaded {a.cond}+LoRA: weights {weight_bytes / 2**30:.3f} GiB, allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
    samples = []
    for idx, f in enumerate(_pack_files(a.packs)[: a.n]):
        pack = load_pack(f)
        t = time.time()
        t_rel = t - tl.t0
        n_marks = len(tl.marks)
        pred_xy, cots, has_anchor = _sample(model, pack, 1, 1, 0, idx)
        tl.phase = "idle"
        row = _row(pack, pred_xy, cots, has_anchor, a.cond, 1, time.time() - t)
        row["t_start"], row["marks"] = t_rel, tl.marks[n_marks:]
        samples.append({k: row[k] for k in ("clip_id", "t0_us", "min_ade_6p4", "cot_fail", "cot", "sec", "t_start", "marks")})
        print(f"{f.name} minADE={row['min_ade_6p4']:.3f} cot_fail={row['cot_fail']} {row['sec']:.1f}s "
              f"peak allocated={torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
        print("  CoT:", cots[0], flush=True)
    tl.stop()
    report.update({
        "weight_bytes": weight_bytes,
        "max_memory_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "max_memory_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "nvidia_smi_pid_mib": _gpu_mem_of_this_pid(),
        "nvidia_smi_text": _nvidia_smi_text(),
        "samples": samples,
        "timeline": tl.rows,
    })
    out = Path(a.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=1))
    tmp.replace(out)
    print(json.dumps({k: v for k, v in report.items() if k not in ("samples", "timeline", "nvidia_smi_text")}, indent=1))
    print(report["nvidia_smi_text"])


# Adapted from NVlabs/alpamayo1.5 (Apache-2.0): sample_trajectories_from_data_with_vlm_rollout (VLM rollout replaced by prefill)
def _teacher_cot(model, cot_ids: list[int]) -> None:
    """Replace the VLM rollout by a teacher-forced prefill of prompt + fixed CoT (incl. anchor); one sequence."""
    import torch
    from types import SimpleNamespace

    def generate(input_ids, generation_config=None, **tok):
        tok.pop("attention_mask", None)
        ids = torch.cat([input_ids, torch.tensor([cot_ids], device=input_ids.device)], 1)
        with torch.no_grad():
            out = model.vlm(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True, logits_to_keep=1, **tok)
        return SimpleNamespace(sequences=ids, past_key_values=out.past_key_values)

    model.vlm.generate = generate


def trajcheck(a: argparse.Namespace) -> None:
    """w2+LoRA with `--int8` parts rounded to INT8; teacher CoT and diffusion noise (seeds) fixed. Saves trajectories."""
    import torch
    from alpamayo1_5 import helper

    from a2b.data import load_model, load_pack
    from a2b.quant import fake_quant_named

    cots = {}
    for line in Path(a.cot).read_text().splitlines():
        r = json.loads(line)
        if r["ok"]:
            cots[(r["clip_id"], r["t0_us"])] = r["ids"]
    model = load_model(a.model)
    _prepare(model, "w2", a.lora)
    if a.int8 != "none":
        fake_quant_named(model, a.int8)
    pred, names = [], []
    for f in _pack_files(a.packs):
        pack = load_pack(f)
        key = (pack["meta"]["clip_id"], pack["meta"]["t0_us"])
        if key not in cots:
            continue
        if len(names) == a.n:
            break
        _teacher_cot(model, cots[key])
        inputs = helper.to_device({"tokenized_data": pack["tokenized_data"], "ego_history_xyz": pack["ego_history_xyz"],
                                   "ego_history_rot": pack["ego_history_rot"]}, "cuda")
        rows = []
        for seed in range(a.seeds):
            for _rep in range(2):  # same seed twice: the difference is the GPU nondeterminism floor
                torch.cuda.manual_seed_all(1000 + len(names) * 10 + seed)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    xyz, _ = model.sample_trajectories_from_data_with_vlm_rollout(
                        data=inputs, num_traj_samples=1, max_generation_length=256)
                rows.append(xyz.float().cpu().numpy()[0, 0, 0, :, :2])
        pred.append(rows)
        names.append(f.stem)
        print(f.name, "done", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out) + ".tmp.npz", pred=np.array(pred).reshape(len(names), a.seeds, 2, 64, 2), names=np.array(names))
    Path(str(out) + ".tmp.npz").replace(out)


def trajdiff(a: argparse.Namespace) -> None:
    """Mean/max L2 (m) over the 64 waypoints between two trajcheck files (all packs and seeds)."""
    x, y = (np.load(p)["pred"] for p in (a.base, a.other))
    d = np.linalg.norm(x[:, :, 0] - y[:, :, 0], axis=-1)  # [pack, seed, 64], first repeat of each
    print(f"{Path(a.other).stem} vs {Path(a.base).stem}: n={d.shape[0] * d.shape[1]} "
          f"mean L2 {d.mean():.4f} m, max L2 {d.max():.4f} m, mean of per-sample max {d.max(-1).mean():.4f} m")
    floor = np.linalg.norm(x[:, :, 0] - x[:, :, 1], axis=-1)
    print(f"  repeat noise floor of {Path(a.base).stem}: mean {floor.mean():.4f} m, max {floor.max():.4f} m")


def traj(a: argparse.Namespace) -> None:
    """Save all candidates, GT, history and CoT texts for the scenes in --scenes (same seeds as `run`)."""
    from a2b.data import load_pack, mirror

    files = _pack_files(a.packs)
    scenes = json.loads(Path(a.scenes).read_text())
    model = _load(a)
    for flip in (False, True) if a.mirror else (False,):
        pred, gt, hist, cots_all = [], [], [], []
        for name in scenes:
            idx = [f.name for f in files].index(name + ".safetensors")
            pack = load_pack(files[idx])
            if flip:
                pack = mirror(pack)
            pred_xy, cots, _, _ = _sample_oom(model, pack, a.n_cand, a.chunk, a.seed, idx)
            pred.append(pred_xy)
            gt.append(pack["ego_future_xyz"][0, 0].numpy())
            hist.append(pack["ego_history_xyz"][0, 0].numpy())
            cots_all.append(cots)
            print(name, "done", flush=True)
        out = Path(a.out)
        out = out.with_name(out.stem + ("_mirror" if flip else "") + out.suffix)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(out) + ".tmp.npz", pred_xy=np.stack(pred), gt_xyz=np.stack(gt), hist_xyz=np.stack(hist),
                 scenes=np.array(scenes))
        Path(str(out) + ".tmp.npz").replace(out.with_suffix(".npz"))
        out.with_suffix(".json").write_text(json.dumps({"scenes": scenes, "cot": cots_all, "cond": a.cond}))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(s):
        s.add_argument("--model", required=True)
        s.add_argument("--packs", required=True)
        s.add_argument("--cond", choices=CONDS, required=True)
        s.add_argument("--lora")
        s.add_argument("--out", required=True)

    s = sub.add_parser("run")
    common(s)
    s.add_argument("--no-cot", action="store_true")
    s.add_argument("--prune", choices=["temporal", "random"], help="drop image tokens before the language model")
    s.add_argument("--keep", type=float, default=0.5)
    s.add_argument("--steps", type=int, help="flow-matching steps (default: the model's 10)")
    s.add_argument("--tag", help="extra label, e.g. f1 for one-frame packs")
    s.add_argument("--low", help="parts:bits, e.g. kv,qo:2 (parts from quant.PARTS)")
    s.add_argument("--awq", help="scales from a2b.awq, used on the 2-bit parts")
    s.add_argument("--shift", help="mean inputs from a2b.shift: take the constant output shift of the quantization out")
    s.add_argument("--compact", help="folder written by a2b.compact: the real packed model; --cond, --low, --lora only label the rows")
    s.add_argument("--n-cand", type=int, default=6)
    s.add_argument("--chunk", type=int, default=2)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=run)
    s = sub.add_parser("nll")
    common(s)
    s.add_argument("--cot", required=True)
    s.set_defaults(fn=nll)
    s = sub.add_parser("traj")
    common(s)
    s.add_argument("--scenes", required=True, help="json list of pack file stems")
    s.add_argument("--mirror", action="store_true", help="also run every scene flipped left-right -> <out>_mirror.npz (a2b.worst bias)")
    s.add_argument("--low", help="as in run")
    s.add_argument("--awq", help="as in run")
    s.add_argument("--shift", help="as in run")
    s.add_argument("--compact", help="as in run")
    s.add_argument("--prune", choices=["temporal", "random"])
    s.add_argument("--keep", type=float, default=0.5)
    s.add_argument("--n-cand", type=int, default=6)
    s.add_argument("--chunk", type=int, default=2)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=traj)
    s = sub.add_parser("trajcheck")
    s.add_argument("--model", required=True)
    s.add_argument("--packs", required=True)
    s.add_argument("--lora", required=True)
    s.add_argument("--cot", required=True)
    s.add_argument("--int8", default="none", help="none, a deploy config, or comma list of parts (quant.PARTS)")
    s.add_argument("--n", type=int, default=20)
    s.add_argument("--seeds", type=int, default=2)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=trajcheck)
    s = sub.add_parser("trajdiff")
    s.add_argument("base")
    s.add_argument("other")
    s.set_defaults(fn=trajdiff)
    s = sub.add_parser("summary")
    s.add_argument("files", nargs="+")
    s.set_defaults(fn=summary)
    s = sub.add_parser("demo16")
    s.add_argument("--model", required=True)
    s.add_argument("--packed", required=True)
    s.add_argument("--lora", required=True)
    s.add_argument("--packs", required=True)
    s.add_argument("--n", type=int, default=3)
    s.add_argument("--cond", choices=["w2", *DEPLOY], default="w2")
    s.add_argument("--cap-gib", type=float, default=16)
    s.add_argument("--bf16-check", action="store_true")
    s.add_argument("--report", default="results/demo16.json")
    s.set_defaults(fn=demo16)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
