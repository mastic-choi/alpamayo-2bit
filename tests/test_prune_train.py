import types

import pytest
import torch

from a2b.prune import install
from a2b.quant import lora_parameters, quantize_layers
from a2b.train import KVCollector, kd_loss
from tests.test_train import Tiny

N_IMG, N_TEXT = 64, 8  # 4 cameras x 4 frames x 4 patches, then text


class PromptTiny(Tiny):
    def forward(self, embeds, logits_to_keep=0):
        n = embeds.shape[1]
        vis = (torch.arange(n) < N_IMG)[None]
        h = self.model(inputs_embeds=embeds, attention_mask=torch.ones(1, n, dtype=torch.long), use_cache=False,
                       position_ids=torch.arange(n).expand(3, 1, n), visual_pos_masks=vis,
                       deepstack_visual_embeds=[torch.ones(N_IMG, embeds.shape[2])]).last_hidden_state
        return types.SimpleNamespace(logits=self.lm_head(h[:, -logits_to_keep:]))


class Wrap:
    @staticmethod
    def _build_expert_pos_ids_and_attn_mask(**kw):
        return kw


def make(ratio, mode="temporal"):
    torch.manual_seed(0)
    m = PromptTiny()
    for p in m.parameters():
        p.requires_grad_(False)
    w = Wrap()
    w.vlm = types.SimpleNamespace(model=types.SimpleNamespace(language_model=m.model))
    x = {"embeds": torch.randn(1, N_IMG + N_TEXT, 128)}
    return m, install(w, mode, ratio), KVCollector(m.model.layers), x


def test_keeping_every_token_changes_nothing():
    m, state, c, x = make(1.0)
    loss, _, _ = kd_loss(m, m.model.layers, c, x, 4, prune=state)
    assert loss.item() == 0.0 and state["removed"] == 0


@pytest.mark.parametrize("mode", ["temporal", "random"])
def test_student_is_pruned_teacher_is_not(mode):
    m, state, c, x = make(0.5, mode)
    seen = []
    m.model.layers[0].register_forward_pre_hook(lambda _m, a: seen.append(a[0].shape[1]))
    quantize_layers(m.model.layers, "w2", teacher=True)
    loss, kv, kl = kd_loss(m, m.model.layers, c, x, 4, prune=state)
    assert seen == [N_IMG + N_TEXT, N_IMG // 2 + N_TEXT]
    assert state["keep"][N_IMG:].all() and kv > 0 and kl > 0
    loss.backward()
    grads = [p.grad for p in lora_parameters(m.model.layers) if p.grad is not None]
    assert grads and all(g.isfinite().all() for g in grads) and any(g.abs().sum() > 0 for g in grads)


def test_temporal_mask_matches_one_camera_at_a_time():
    """Reference: the greedy rule written per camera and per token."""
    from a2b.prune import ALPHA, LAMBDA, keep_mask

    v = torch.randn(4 * 4 * 6, 32, generator=torch.Generator().manual_seed(3))
    want = torch.zeros(96, dtype=torch.bool)
    for c in range(4):
        x = v[c * 24:(c + 1) * 24]
        vol = ((x.reshape(4, 6, 32) - x.reshape(4, 6, 32).mean(0)) ** 2).sum(-1).flatten()
        rec = torch.exp(ALPHA * torch.arange(4) / 4).repeat_interleave(6)
        score = sum((s - s.min()) / (s.max() - s.min()) for s in (vol, rec)) / 2
        u = torch.nn.functional.normalize(x, dim=-1)
        picked = [int((x.norm(dim=-1) + LAMBDA * score).argmax())]
        while len(picked) < 12:
            left = [j for j in range(24) if j not in picked]
            picked.append(min(left, key=lambda j: float((u[picked] @ u[j]).max() + LAMBDA * (1 - score[j]))))
        want[[c * 24 + j for j in picked]] = True
    assert torch.equal(keep_mask(v, "temporal", 0.5), want)
