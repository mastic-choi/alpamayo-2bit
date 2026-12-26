"""Teacher CoT generation and K/V + KL distillation for the Recover-LoRA stage."""
import argparse
import copy
import gc
import json
import math
import random
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from a2b import heal
from a2b.quant import (load_lora_state_dict, lora_parameters, lora_state_dict,
                       quantize_layers, set_mode)

EOS_TOKEN = "<|traj_future_start|>"


def _to_device(x, device):
    if isinstance(x, dict):
        return {k: _to_device(v, device) for k, v in x.items()}
    return x.to(device) if torch.is_tensor(x) else x


def _lm_layers(model):
    return model.vlm.model.language_model.layers


def _pack_paths(packs_dir: str) -> list[Path]:
    return sorted(Path(packs_dir).glob("*.safetensors"))


# ---------------------------------------------------------------- teacher CoT

@torch.no_grad()
# Adapted from NVlabs/alpamayo1.5 (Apache-2.0): sample_trajectories_from_data_with_vlm_rollout (VLM rollout part)
def generate_cot_ids(model, pack: dict, seed: int, temperature: float = 0.6, top_p: float = 0.98,
                     max_new: int = 256) -> tuple[list[int], bool]:
    from alpamayo1_5.models.alpamayo1_5 import ExpertLogitsProcessor
    from alpamayo1_5.models.token_utils import StopAfterEOS
    from transformers import LogitsProcessorList, StoppingCriteriaList

    device = next(model.vlm.parameters()).device
    tok = dict(_to_device(pack["tokenized_data"], device))
    input_ids = model.fuse_traj_tokens(tok.pop("input_ids"), {
        "ego_history_xyz": pack["ego_history_xyz"].to(device),
        "ego_history_rot": pack["ego_history_rot"].to(device)})
    eos = model.tokenizer.convert_tokens_to_ids(EOS_TOKEN)

    gc_ = copy.deepcopy(model.vlm.generation_config)
    gc_.top_p, gc_.temperature, gc_.top_k = top_p, temperature, None
    gc_.do_sample, gc_.num_return_sequences, gc_.max_new_tokens = True, 1, max_new
    gc_.pad_token_id = model.tokenizer.pad_token_id

    torch.manual_seed(seed)
    out = model.vlm.generate(
        input_ids=input_ids, generation_config=gc_,
        stopping_criteria=StoppingCriteriaList([StopAfterEOS(eos_token_id=eos)]),
        logits_processor=LogitsProcessorList([ExpertLogitsProcessor(
            traj_token_offset=model.config.traj_token_start_idx,
            traj_vocab_size=model.config.traj_vocab_size)]),
        **tok)
    ids = out[0, input_ids.shape[1]:].tolist()
    if eos in ids:
        return ids[:ids.index(eos) + 1], True
    return ids, False


def gen_cot(args) -> None:
    from a2b.data import load_model, load_pack

    out = Path(args.out)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["clip_id"], r["t0_us"]))
    model = load_model(args.model, device="cuda")
    model.eval()
    with out.open("a") as f:
        for i, path in enumerate(_pack_paths(args.packs)):
            pack = load_pack(path)
            key = (pack["meta"]["clip_id"], pack["meta"]["t0_us"])
            if key in done:
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ids, ok = generate_cot_ids(model, pack, args.seed * 1000003 + i)
            row = {"clip_id": key[0], "t0_us": key[1], "ids": ids, "ok": ok,
                   "text": model.tokenizer.decode(ids)}
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"[{i}] {key} ok={ok} len={len(ids)}", flush=True)


# ---------------------------------------------------------------- teacher-forced inputs

def build_tf_inputs(model, pack: dict, cot_ids: list[int], device) -> dict:
    tok = dict(_to_device(pack["tokenized_data"], device))
    prompt = model.fuse_traj_tokens(tok.pop("input_ids"), {
        "ego_history_xyz": pack["ego_history_xyz"].to(device),
        "ego_history_rot": pack["ego_history_rot"].to(device)})
    tok.pop("attention_mask", None)
    cot = torch.tensor([cot_ids], dtype=prompt.dtype, device=device)
    input_ids = torch.cat([prompt, cot], dim=1)
    # transformers 4.57.1 Qwen3-VL has no per-token processor tensors besides these two.
    return {**tok, "input_ids": input_ids, "attention_mask": torch.ones_like(input_ids),
            "use_cache": False, "cot_start": prompt.shape[1], "cot_len": len(cot_ids)}


# ---------------------------------------------------------------- KD machinery

class KVCollector:
    """Collects k_norm and v_proj outputs of layers[1:] while `active`."""

    def __init__(self, layers):
        self.active = False
        self.k: list[torch.Tensor] = []
        self.v: list[torch.Tensor] = []
        self._hooks = []
        for layer in list(layers)[1:]:
            a = layer.self_attn
            self._hooks.append(a.k_norm.register_forward_hook(self._store(self.k)))
            self._hooks.append(a.v_proj.register_forward_hook(self._store(self.v)))

    def _store(self, bucket):
        def hook(_m, _i, out):
            if self.active:
                bucket.append(out)
        return hook

    def clear(self) -> None:
        self.k.clear()
        self.v.clear()

    def remove(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []


def cot_logprobs(forward_fn, inputs: dict, cot_len: int) -> torch.Tensor:
    """fp32 log-probs [cot_len, V] of the rows that predict the CoT tokens."""
    logits = forward_fn(**inputs, logits_to_keep=cot_len + 1).logits[0, :-1]
    return torch.log_softmax(logits.float(), dim=-1)


def kd_loss(forward_fn, layers, collector: KVCollector, inputs: dict, cot_len: int,
            lam: float = 1.0, prune: dict | None = None) -> tuple[torch.Tensor, float, float]:
    """`prune` (state of a2b.prune.install): the teacher sees every token, the student the kept ones; K/V are compared on those."""
    if prune:
        prune["on"] = False
    collector.clear()
    set_mode(layers, "teacher")
    if isinstance(forward_fn, torch.nn.Module):
        heal.set_mode(forward_fn, "teacher")
    collector.active = True
    with torch.no_grad():
        lp_t = cot_logprobs(forward_fn, inputs, cot_len)
    collector.active = False
    kt, vt = [x.detach() for x in collector.k], [x.detach() for x in collector.v]

    if prune:
        prune["on"] = True
    collector.clear()
    set_mode(layers, "student")
    if isinstance(forward_fn, torch.nn.Module):
        heal.set_mode(forward_fn, "student")
    collector.active = True
    lp_s = cot_logprobs(forward_fn, inputs, cot_len)
    collector.active = False
    ks, vs = list(collector.k), list(collector.v)
    collector.clear()
    if prune:
        kt, vt = [x[:, prune["keep"]] for x in kt], [x[:, prune["keep"]] for x in vt]

    def rel(s, t):
        s, t = s.float(), t.float()
        return ((s - t) ** 2).sum() / (t ** 2).sum()

    kv = torch.stack([rel(a, b) + rel(c, d) for a, b, c, d in zip(ks, kt, vs, vt)]).mean()
    kl = (lp_t.exp() * (lp_t - lp_s)).sum(-1).mean()
    return kv + lam * kl, kv.item(), kl.item()


# ---------------------------------------------------------------- training

def _scan_packs(packs_dir: str, cot_path: str):
    cot = {}
    for line in Path(cot_path).read_text().splitlines():
        r = json.loads(line)
        if r["ok"]:
            cot[(r["clip_id"], r["t0_us"])] = r["ids"]
    items = []
    for path in _pack_paths(packs_dir):
        clip_id, _, t0 = path.stem.rpartition("_")  # pack_one names files f"{clip_id}_{t0_us}.safetensors"
        key = (clip_id, int(t0))
        if key in cot:
            items.append((path, cot[key]))
    return items


def _lr_factor(step: int, total: int) -> float:
    warm = max(1, round(0.03 * total))
    if step < warm:
        return (step + 1) / warm
    return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def train(args) -> None:
    from a2b.data import load_model, load_pack

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = _scan_packs(args.packs, args.cot)
    spe = len(items) // args.accum
    if spe == 0:
        raise SystemExit(f"{len(items)} usable samples < accum {args.accum}")
    total = args.epochs * spe

    device = "cuda"
    model = load_model(args.model, device=device)
    for name in ("expert", "action_in_proj", "action_out_proj", "diffusion", "action_space"):
        if hasattr(model, name):
            delattr(model, name)
    gc.collect()
    torch.cuda.empty_cache()
    for p in model.parameters():
        p.requires_grad_(False)
    layers = _lm_layers(model)
    if args.awq:
        from a2b.awq import apply

        print(f"awq: {apply(model, args.awq, args.low)} groups", flush=True)
    if args.shift:
        from a2b import shift

        means = shift.load(args.shift)
        want = shift.outputs(shift.linears(model, args.low), means)
    quantize_layers(layers, args.config, lora_r=32, lora_alpha=64, teacher=True)
    if args.low:
        print(f"low {args.low}: {heal.convert(model, args.low)} modules", flush=True)
    if args.shift:
        print(f"relative shift removed {shift.correct(shift.linears(model, args.low), means, want):.4f}", flush=True)
    model.vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.vlm.train()  # checkpointing is only applied in train mode

    params = lora_parameters(layers) + heal.parameters(model)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: _lr_factor(s, total))
    collector = KVCollector(layers)
    prune = None
    if args.prune:
        from a2b.prune import install

        prune = install(model, args.prune, args.keep)

    def load_lora(path) -> None:
        sd = load_file(path)
        load_lora_state_dict(layers, {k: v for k, v in sd.items() if not k.startswith("M.")})
        heal.load_state_dict(model, sd)

    step, epoch, pos = 0, 0, 0
    if args.resume:
        st = torch.load(out / "state.pt", weights_only=False)
        step, epoch, pos = st["step"], st["epoch"], st["pos"]
        load_lora(out / f"lora_step{step}.safetensors")
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        torch.set_rng_state(st["rng_cpu"])
        torch.cuda.set_rng_state(st["rng_cuda"])
        random.setstate(st["rng_py"])
    elif args.init:
        load_lora(args.init)

    def save() -> None:
        save_file({k: v.contiguous().cpu() for k, v in {**lora_state_dict(layers), **heal.state_dict(model)}.items()},
                  str(out / f"lora_step{step}.safetensors"))
        state = {"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "step": step,
                 "epoch": epoch, "pos": pos, "rng_cpu": torch.get_rng_state(),
                 "rng_cuda": torch.cuda.get_rng_state(), "rng_py": random.getstate()}
        torch.save(state, out / "state.tmp")
        (out / "state.tmp").replace(out / "state.pt")

    stop = total if args.max_steps is None else min(total, args.max_steps)
    while step < stop:
        order = torch.randperm(len(items), generator=torch.Generator().manual_seed(args.seed + epoch)).tolist()
        while pos < spe and step < stop:
            t0 = time.time()
            tot = kv_sum = kl_sum = 0.0
            for idx in order[pos * args.accum:(pos + 1) * args.accum]:
                path, cot_ids = items[idx]
                inputs = build_tf_inputs(model, load_pack(path), cot_ids, device)
                cot_len = inputs.pop("cot_len")
                inputs.pop("cot_start")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, kv, kl = kd_loss(model.vlm, layers, collector, inputs, cot_len, args.lam, prune)
                (loss / args.accum).backward()
                tot += loss.item() / args.accum
                kv_sum += kv / args.accum
                kl_sum += kl / args.accum
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            lr = sched.get_last_lr()[0]
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            pos += 1
            if pos == spe:
                epoch, pos = epoch + 1, 0
            peak = torch.cuda.max_memory_allocated() / 2**30
            if step == 1:
                print(f"peak memory after first optimizer step: {peak:.2f} GiB", flush=True)
            row = {"step": step, "loss": tot, "kv": kv_sum, "kl": kl_sum, "lr": lr,
                   "sec_per_sample": (time.time() - t0) / args.accum, "peak_mem_gib": peak}
            print(json.dumps(row), flush=True)
            with (out / "train_log.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            if step % args.save_every == 0 or step == stop:
                save()
    collector.remove()


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m a2b.train")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen-cot")
    g.add_argument("--model", required=True)
    g.add_argument("--packs", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("--model", required=True)
    t.add_argument("--packs", required=True)
    t.add_argument("--cot", required=True)
    t.add_argument("--config", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--accum", type=int, default=8)
    t.add_argument("--lam", type=float, default=1.0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--save-every", type=int, default=50)
    t.add_argument("--max-steps", type=int, default=None)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--low", default="", help="MLP 밖을 낮추는 spec (a2b/heal.py)")
    t.add_argument("--awq", help="scales from a2b.awq, used on the 2-bit parts; the LoRA then only fits a model with the same scales")
    t.add_argument("--shift", help="mean inputs from a2b.shift (made with the same --awq); the LoRA then only fits a model with it")
    t.add_argument("--init", help="start from this LoRA file")
    t.add_argument("--prune", choices=["temporal", "random"], help="the student sees only --keep of the image tokens")
    t.add_argument("--keep", type=float, default=0.5)
    args = ap.parse_args()
    gen_cot(args) if args.cmd == "gen-cot" else train(args)


if __name__ == "__main__":
    main()
