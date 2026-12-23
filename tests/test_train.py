import types

import torch
from torch import nn
from transformers import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

from a2b.quant import lora_parameters, quantize_layers
from a2b.train import KVCollector, cot_logprobs, kd_loss

V = 50


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = Qwen3VLTextConfig(
            vocab_size=V, hidden_size=128, intermediate_size=128, num_hidden_layers=3,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            max_position_embeddings=64, rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3]})
        self.model = Qwen3VLTextModel(cfg)
        self.lm_head = nn.Linear(128, V, bias=False)

    def forward(self, input_ids, attention_mask=None, logits_to_keep=0, **kw):
        h = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
        return types.SimpleNamespace(logits=self.lm_head(h[:, -logits_to_keep:] if logits_to_keep else h))


def make():
    torch.manual_seed(0)
    m = Tiny()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, m.model.layers


def batch(L=12):
    ids = torch.randint(0, V, (1, L), generator=torch.Generator().manual_seed(1))
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def test_collector():
    m, layers = make()
    c = KVCollector(layers)
    m(**batch())
    assert c.k == [] and c.v == []
    c.active = True
    m(**batch())
    assert len(c.k) == len(c.v) == 2
    assert c.k[0].shape == (1, 12, 2, 16) and c.v[0].shape == (1, 12, 32)
    c.remove()
    c.clear()
    m(**batch())
    assert c.k == []


def test_cot_logprobs_slicing():
    L, cot_len = 10, 3
    logits = torch.randn(1, L, V)
    fn = lambda logits_to_keep, **kw: types.SimpleNamespace(logits=logits[:, -logits_to_keep:])
    lp = cot_logprobs(fn, {}, cot_len)
    # rows predicting tokens L-3..L-1 are positions L-4..L-2
    assert lp.shape == (cot_len, V)
    assert torch.allclose(lp, torch.log_softmax(logits[0, L - 4:L - 1], -1))


def test_kd_zero_then_positive_and_grads_only_lora():
    m, layers = make()
    c = KVCollector(layers)
    x = batch()
    loss, kv, kl = kd_loss(m, layers, c, x, 4)
    assert loss.item() == 0.0
    quantize_layers(layers, "w2", teacher=True)
    loss, kv, kl = kd_loss(m, layers, c, x, 4)
    assert loss.item() > 0 and kv > 0 and kl > 0
    loss.backward()
    lora = {id(p) for p in lora_parameters(layers)}
    graded = [p for p in m.parameters() if p.grad is not None]
    assert graded and all(id(p) in lora for p in graded)
    assert any(p.grad.abs().sum() > 0 for p in graded)


def test_checkpointing_equal():
    m, layers = make()
    quantize_layers(layers, "w2", teacher=True)
    c = KVCollector(layers)
    x = batch()
    m.train()

    def run():
        for p in lora_parameters(layers):
            p.grad = None
        loss, _, _ = kd_loss(m, layers, c, x, 4)
        loss.backward()
        return loss.item(), [p.grad.clone() for p in lora_parameters(layers)]

    # make B nonzero so A gets gradient too
    for p in lora_parameters(layers):
        nn.init.normal_(p, std=0.05)
    l0, g0 = run()
    m.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.train()
    l1, g1 = run()
    assert abs(l0 - l1) < 1e-5 * max(1, abs(l0))
    assert all(torch.allclose(a, b, rtol=1e-4, atol=1e-6) for a, b in zip(g0, g1))
    assert c.k == [] and c.v == []


def test_adamw_decreases_loss():
    m, layers = make()
    quantize_layers(layers, "w2", teacher=True)
    c = KVCollector(layers)
    x = batch()
    opt = torch.optim.AdamW(lora_parameters(layers), lr=2e-3, weight_decay=0)
    losses = []
    for _ in range(10):
        loss, _, _ = kd_loss(m, layers, c, x, 4)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
