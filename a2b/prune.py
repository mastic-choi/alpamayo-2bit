"""Image token pruning at the entry of the language model. `temporal` follows the temporal stage of ST-Prune
(arXiv 2604.19145, no official code): per camera, prefer patches that change over the frames and recent frames,
then pick dissimilar ones. Differences from the paper: it prunes inside the LLM, here before layer 0 (so one
KV cache length serves every layer and the action expert); the two score terms are averaged, not summed.

Positions of the kept tokens are unchanged. The action expert counts positions and KV indices from the full
prompt length, so its pos-id builder is wrapped with the number of removed tokens.
"""
import math

import torch
import torch.nn.functional as F

CAMS, FRAMES = 4, 4
LAMBDA, ALPHA = 0.6, 2.0


def select_temporal(x: torch.Tensor, keep: int) -> torch.Tensor:
    """x [cams, frames, patches, dim] -> [cams, keep] indices into frames*patches. All cameras in one loop: the
    loop is `keep` small GPU calls long, and one camera at a time costs about as much as the pruning saves."""
    c, t, p, _ = x.shape
    x = x.float()
    vol = ((x - x.mean(1, keepdim=True)) ** 2).sum(-1).flatten(1)
    rec = torch.exp(ALPHA * torch.arange(t, device=x.device) / t).repeat_interleave(p)

    def mm(v):
        lo, hi = v.amin(-1, keepdim=True), v.amax(-1, keepdim=True)
        return (v - lo) / (hi - lo).clamp_min(1e-6)

    score = (mm(vol) + mm(rec)) / 2
    flat = x.reshape(c, t * p, -1)
    unit = F.normalize(flat, dim=-1)
    cam = torch.arange(c, device=x.device)
    pick = torch.empty(c, keep, dtype=torch.long, device=x.device)
    taken = torch.zeros(c, t * p, dtype=torch.bool, device=x.device)
    nearest = torch.full((c, t * p), -1.0, device=x.device)  # highest cosine to anything already picked
    i = (flat.norm(dim=-1) + LAMBDA * score).argmax(-1)
    for m in range(keep):
        pick[:, m] = i
        taken[cam, i] = True
        nearest = torch.maximum(nearest, (unit @ unit[cam, i].unsqueeze(-1)).squeeze(-1))
        i = (nearest + LAMBDA * (1 - score)).masked_fill(taken, math.inf).argmin(-1)
    return pick


def keep_mask(visual: torch.Tensor, mode: str, ratio: float) -> torch.Tensor:
    """visual [CAMS*FRAMES*P, dim], in prompt order (camera by camera, oldest frame first) -> bool mask."""
    n = visual.shape[0]
    assert n % (CAMS * FRAMES) == 0, n
    per_cam, p = n // CAMS, n // (CAMS * FRAMES)
    k = round(per_cam * ratio)
    mask = torch.zeros(n, dtype=torch.bool, device=visual.device)
    gen = torch.Generator().manual_seed(0)
    if mode == "temporal":
        idx = select_temporal(visual.reshape(CAMS, FRAMES, p, -1), k)
    else:
        idx = torch.stack([torch.randperm(per_cam, generator=gen)[:k] for _ in range(CAMS)]).to(visual.device)
    mask[(idx + per_cam * torch.arange(CAMS, device=visual.device)[:, None]).flatten()] = True
    return mask


def install(model, mode: str, ratio: float) -> dict:
    """Returns the state: set `on` to False to run with every token, `mode` to switch; `keep` is the last mask over the full prompt."""
    assert mode in ("temporal", "random")
    state = {"removed": 0, "on": True, "keep": None, "mode": mode}

    def pre(_module, args, kw):
        vis = kw.get("visual_pos_masks")
        emb = kw.get("inputs_embeds")
        if not state["on"] or vis is None or emb is None or emb.shape[1] == 1:
            return None
        rows = vis.shape[0]
        assert (vis == vis[0]).all(), "every row must be the same prompt"
        chosen = keep_mask(emb[0][vis[0]].detach(), state["mode"], ratio)
        keep = torch.ones(emb.shape[1], dtype=torch.bool, device=emb.device)
        keep[vis[0].nonzero()[:, 0][~chosen]] = False
        length = int(keep.sum())
        state["removed"], state["keep"] = emb.shape[1] - length, keep
        kw["inputs_embeds"] = emb[:, keep]
        kw["visual_pos_masks"] = vis[:, keep]
        kw["deepstack_visual_embeds"] = [d[chosen.repeat(rows)] for d in kw["deepstack_visual_embeds"]]
        kw["position_ids"] = kw["position_ids"][..., keep]
        if kw.get("attention_mask") is not None:
            kw["attention_mask"] = kw["attention_mask"][:, keep]
        if kw.get("cache_position") is not None:
            kw["cache_position"] = kw["cache_position"][:length]
        return args, kw

    model.vlm.model.language_model.register_forward_pre_hook(pre, with_kwargs=True)
    build = type(model)._build_expert_pos_ids_and_attn_mask

    def build_pruned(offset, rope_deltas, kv_cache_seq_len, n_diffusion_tokens, b_star, device, prefix_mask=None):
        n = state["removed"]
        assert n > 0, "pruning hook did not run"
        if prefix_mask is not None:
            assert prefix_mask.all(), "padding is not supported"
            prefix_mask = prefix_mask[:, :-n]
        return build(offset=offset - n, rope_deltas=rope_deltas + n, kv_cache_seq_len=kv_cache_seq_len,
                     n_diffusion_tokens=n_diffusion_tokens, b_star=b_star, device=device, prefix_mask=prefix_mask)

    model._build_expert_pos_ids_and_attn_mask = build_pruned
    model._prune_state = state
    return state
