"""Group-wise RTN weight quantization of the LM MLPs, with a LoRA branch on gate/up."""
import json
import math
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

CONFIGS = {
    "w4": {"gate_proj": (4, 128), "up_proj": (4, 128), "down_proj": (4, 128)},
    "w3": {"gate_proj": (3, 32), "up_proj": (3, 32), "down_proj": (4, 128)},
    "w2": {"gate_proj": (2, 32), "up_proj": (2, 32), "down_proj": (4, 128)},  # main
    "w2_down16": {"gate_proj": (2, 32), "up_proj": (2, 32)},  # paper accuracy setup
}
TEACHER = (8, 128)
# Non-MLP parts that can be INT8 (g128). Regexes match module names of Alpamayo1_5.
PARTS = {
    "expert": r"^(expert|action_in_proj|action_out_proj)\.",
    "kv": r"\.language_model\.layers\.\d+\.self_attn\.[kv]_proj$",
    "qo": r"\.language_model\.layers\.\d+\.self_attn\.[qo]_proj$",
    "lm_head": r"(^|\.)lm_head$",
    "embed": r"\.language_model\.embed_tokens$",
    "vision": r"\.visual\.(blocks|merger|deepstack_merger_list)\.",  # not patch_embed / pos_embed
}
# MLP is w2 in both. deploy_mixed keeps k/v (the KV cache the expert reads), embed, vision in BF16.
DEPLOY = {
    "deploy_int8": ("expert", "kv", "qo", "lm_head", "embed", "vision"),
    "deploy_mixed": ("expert", "qo", "lm_head"),
}
LORA_TARGETS = ("gate_proj", "up_proj")


def _qparams(mn: torch.Tensor, mx: torch.Tensor, bits: int):
    # fp16 round-trip so codes are computed against the scale/zero that are stored
    scale = ((mx - mn).clamp_min(1e-5) / (2**bits - 1)).half()
    return scale.float(), mn.half().float(), scale, mn.half()


def _codes(wg: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, bits: int) -> torch.Tensor:
    return ((wg - zero) / scale).round().clamp_(0, 2**bits - 1)


def quantize(w: torch.Tensor, bits: int, group: int, clip_search: bool = False):
    out, inp = w.shape
    assert inp % group == 0, f"in_features {inp} not divisible by group {group}"
    wg = w.float().reshape(out, inp // group, group)
    mn = wg.amin(-1, keepdim=True)
    mx = wg.amax(-1, keepdim=True)
    if not clip_search:
        s32, z32, s16, z16 = _qparams(mn, mx, bits)
        codes = _codes(wg, s32, z32, bits)
    else:
        best_err = torch.full_like(mn, float("inf"))
        codes = torch.empty_like(wg)
        s16 = torch.empty_like(mn, dtype=torch.float16)
        z16 = torch.empty_like(s16)
        for r in torch.linspace(1.0, 0.5, 11).tolist():
            s32, z32, s, z = _qparams(mn * r, mx * r, bits)
            c = _codes(wg, s32, z32, bits)
            err = ((c * s32 + z32 - wg) ** 2).sum(-1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            codes = torch.where(better, c, codes)
            s16 = torch.where(better, s, s16)
            z16 = torch.where(better, z, z16)
    return codes.reshape(out, inp).to(torch.uint8), s16.squeeze(-1), z16.squeeze(-1)


def dequantize(codes, scale, zero, group: int, dtype=torch.bfloat16) -> torch.Tensor:
    out, inp = codes.shape
    c = codes.float().reshape(out, inp // group, group)
    w = c * scale.float().unsqueeze(-1) + zero.float().unsqueeze(-1)
    return w.reshape(out, inp).to(dtype)


def _per_byte(bits: int) -> int:
    return {2: 4, 3: 2, 4: 2, 8: 1}[bits]  # 3-bit is stored as 4-bit nibbles


def _store_bits(bits: int) -> int:
    return 8 // _per_byte(bits)


def pack(codes: torch.Tensor, bits: int) -> torch.Tensor:
    n, sb = _per_byte(bits), _store_bits(bits)
    out, inp = codes.shape
    assert inp % n == 0
    c = codes.to(torch.uint8).reshape(out, inp // n, n)
    packed = torch.zeros(out, inp // n, dtype=torch.uint8, device=codes.device)
    for k in range(n):
        packed |= c[..., k] << (sb * k)
    return packed


def unpack(packed: torch.Tensor, bits: int, in_features: int) -> torch.Tensor:
    n, sb = _per_byte(bits), _store_bits(bits)
    mask = (1 << sb) - 1
    parts = [(packed >> (sb * k)) & mask for k in range(n)]
    return torch.stack(parts, -1).reshape(packed.shape[0], in_features)


def to_3bit_stream(nib: torch.Tensor, in_features: int) -> torch.Tensor:
    """3-bit codes stored as nibbles in memory -> 8 codes per 3 bytes on disk (in_features % 8 == 0)."""
    c = unpack(nib, 3, in_features).to(torch.int32).reshape(nib.shape[0], -1, 8)
    v = sum(c[..., k] << (3 * k) for k in range(8))
    return torch.stack([(v >> (8 * j)) & 255 for j in range(3)], -1).to(torch.uint8).reshape(nib.shape[0], -1)


def from_3bit_stream(b: torch.Tensor, in_features: int) -> torch.Tensor:
    b = b.to(torch.int32).reshape(b.shape[0], -1, 3)
    v = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
    return pack(torch.stack([(v >> (3 * k)) & 7 for k in range(8)], -1).reshape(b.shape[0], in_features), 3)


def _group(inp: int, group: int) -> int:
    return inp if inp <= group else math.gcd(inp, group)  # e.g. 4304 -> 16, 60 -> 60


class QuantLinear(nn.Module):
    def __init__(self, in_features, out_features, bits, group, lora_r=0, lora_alpha=0,
                 teacher=False, device=None, bias=False):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        group = _group(in_features, group)
        self.bits, self.group = bits, group
        self.bias = nn.Parameter(torch.empty(out_features, dtype=torch.bfloat16, device=device),
                                 requires_grad=False) if bias else None
        self.mode = "student"
        self.cache = False
        self._cached = None
        self._alloc("", bits, group, device)
        self.has_teacher = teacher
        if teacher:
            self.t_group = _group(in_features, TEACHER[1])
            self._alloc("t_", TEACHER[0], self.t_group, device)
        self.lora_r = lora_r
        if lora_r > 0:
            self.scaling = lora_alpha / lora_r
            self.lora_A = nn.Parameter(torch.empty(lora_r, in_features, device=device))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            self.lora_B = nn.Parameter(torch.zeros(out_features, lora_r, device=device))

    def _alloc(self, prefix, bits, group, device):
        o, i = self.out_features, self.in_features
        self.register_buffer(prefix + "qweight",
                             torch.empty(o, i // _per_byte(bits), dtype=torch.uint8, device=device))
        self.register_buffer(prefix + "scale", torch.empty(o, i // group, dtype=torch.float16, device=device))
        self.register_buffer(prefix + "zero", torch.empty(o, i // group, dtype=torch.float16, device=device))

    @classmethod
    def from_linear(cls, linear, bits, group, lora_r=0, lora_alpha=0, teacher=False, clip_search=False):
        w = linear.weight.data
        m = cls(linear.in_features, linear.out_features, bits, group, lora_r, lora_alpha, teacher, w.device,
                linear.bias is not None)
        if linear.bias is not None:
            m.bias.data = linear.bias.data.clone()
        codes, m.scale, m.zero = _quantize_chunked(w, bits, m.group, clip_search)
        m.qweight = pack(codes, bits)
        if teacher:
            codes, m.t_scale, m.t_zero = _quantize_chunked(w, TEACHER[0], m.t_group, clip_search)
            m.t_qweight = pack(codes, TEACHER[0])
        return m

    def _weight(self, prefix, bits, group, dtype, rows=slice(None)):
        codes = unpack(getattr(self, prefix + "qweight")[rows], bits, self.in_features)
        return dequantize(codes, getattr(self, prefix + "scale")[rows], getattr(self, prefix + "zero")[rows], group, dtype)

    def forward(self, x):
        if self.mode == "teacher":
            if not self.has_teacher:
                raise RuntimeError("teacher mode requested but no teacher buffers")
            bias = None if self.bias is None else self.bias.to(x.dtype)
            if self.out_features > 16384:  # lm_head: 나눠서 푼다
                y = torch.cat([F.linear(x, self._weight("t_", TEACHER[0], self.t_group, x.dtype, slice(r, r + 8192)))
                               for r in range(0, self.out_features, 8192)], -1)
                return y if bias is None else y + bias
            return F.linear(x, self._weight("t_", TEACHER[0], self.t_group, x.dtype), bias)
        if self.cache:
            if self._cached is None:
                self._cached = self._weight("", self.bits, self.group, x.dtype)
                # eval only: keep the dequantized copy, drop the packed one (both do not fit in 24GB)
                self.qweight = self.scale = self.zero = None
            w = self._cached.to(x.dtype)
        elif self.out_features > 16384:  # lm_head: a full fp32 dequant temp would be ~5 GB
            y = torch.cat([F.linear(x, self._weight("", self.bits, self.group, x.dtype, slice(r, r + 8192)))
                           for r in range(0, self.out_features, 8192)], -1)
            return self._add_lora(x, y if self.bias is None else y + self.bias.to(x.dtype))
        else:
            w = self._weight("", self.bits, self.group, x.dtype)
        return self._add_lora(x, F.linear(x, w, None if self.bias is None else self.bias.to(x.dtype)))

    def _add_lora(self, x, y):
        if self.lora_r > 0:
            y = y + ((x @ self.lora_A.to(x.dtype).T) @ self.lora_B.to(x.dtype).T) * self.scaling
        return y


class QuantEmbedding(nn.Module):
    """INT8 (or 2/4-bit) embedding: packed codes + per-row-group fp16 scale/zero, dequantized to BF16 on lookup."""

    def __init__(self, num: int, dim: int, group: int = 128, device=None, bits: int = 8):
        super().__init__()
        self.num, self.dim, self.group, self.bits = num, dim, _group(dim, group), bits
        self.register_buffer("qweight", torch.empty(num, dim // _per_byte(bits), dtype=torch.uint8, device=device))
        self.register_buffer("scale", torch.empty(num, dim // self.group, dtype=torch.float16, device=device))
        self.register_buffer("zero", torch.empty(num, dim // self.group, dtype=torch.float16, device=device))

    @classmethod
    def from_embedding(cls, emb, group: int = 128, bits: int = 8):
        w = emb.weight.data
        m = cls(emb.num_embeddings, emb.embedding_dim, group, w.device, bits)
        codes, m.scale, m.zero = _quantize_chunked(w, bits, m.group)
        m.qweight = pack(codes, bits)
        return m

    def forward(self, ids):
        codes = unpack(self.qweight[ids].reshape(-1, self.qweight.shape[1]), self.bits, self.dim)
        return dequantize(codes, self.scale[ids].reshape(-1, self.dim // self.group),
                          self.zero[ids].reshape(-1, self.dim // self.group), self.group).reshape(*ids.shape, self.dim)


def _quantize_chunked(w, bits, group, clip_search=False, rows=4096):
    """Rows are independent, so chunks give the same result; the fp32 temporaries stay small (lm_head, embedding)."""
    parts = [quantize(w[r:r + rows], bits, group, clip_search) for r in range(0, w.shape[0], rows)]
    return tuple(torch.cat(p) for p in zip(*parts))


def int8_targets(model, parts) -> dict[str, nn.Module]:
    """Linear/Embedding modules of `parts` (names in PARTS, or a DEPLOY config name), by module name."""
    if isinstance(parts, str):
        parts = DEPLOY.get(parts) or parts.split(",")
    pat = re.compile("|".join(PARTS[p] for p in parts))
    return {n: m for n, m in model.named_modules()
            if isinstance(m, (nn.Linear, nn.Embedding)) and pat.search(n)}


def _replace(model, name, new) -> None:
    parent, _, leaf = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, leaf, new)


def quantize_named(model, parts, skeleton=False, device="cuda", bits: int = 8) -> list[str]:
    """Replace the modules of `parts` by QuantLinear/QuantEmbedding, default INT8 (skeleton: empty buffers). Groups as in fake_quant_named."""
    group = 32 if bits == 2 else 128
    targets = int8_targets(model, parts)
    n_all = list(targets)
    while targets:  # pop: the BF16 weight is freed right after its module is replaced
        n, m = targets.popitem()
        if isinstance(m, nn.Embedding):
            q = QuantEmbedding(m.num_embeddings, m.embedding_dim, group, device, bits) if skeleton else QuantEmbedding.from_embedding(m, group, bits)
        elif skeleton:
            q = QuantLinear(m.in_features, m.out_features, bits, group, device=device, bias=m.bias is not None)
        else:
            q = QuantLinear.from_linear(m, bits, group)
        _replace(model, n, q)
        del m
        _empty_cuda_cache(q.qweight.device)
    return n_all


@torch.no_grad()
def fake_quant_named(model, parts, bits: int = 8) -> list[str]:
    """Eval only: `bits` (default INT8; 2-bit uses group 32) round trip of the weights in place (same numbers as QuantLinear/QuantEmbedding, no packing)."""
    targets = int8_targets(model, parts)
    for n, m in targets.items():
        w = m.weight.data
        g = _group(w.shape[1], 32 if bits == 2 else 128)
        for r in range(0, w.shape[0], 4096):
            c, s, z = quantize(w[r:r + 4096], bits, g)
            w[r:r + 4096] = dequantize(c, s, z, g, w.dtype)
    return list(targets)


def round_int8(x: torch.Tensor) -> torch.Tensor:
    """Symmetric INT8 with one scale per token (its largest value), as an integer kernel would see it."""
    f = x.float()
    s = f.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127
    return ((f / s).round() * s).to(x.dtype)


def int8_inputs(model, parts: str) -> int:
    """Accuracy check of integer compute: rounds the inputs of the Linears of `parts` ("mlp" or names in PARTS)."""
    pats = {**PARTS, "mlp": r"\.language_model\.layers\.\d+\.mlp\.(gate|up|down)_proj$"}
    pat = re.compile("|".join(pats[p] for p in parts.split(",")))
    mods = [m for n, m in model.named_modules() if isinstance(m, (nn.Linear, QuantLinear)) and pat.search(n)]
    for m in mods:
        m.register_forward_pre_hook(lambda _m, x: (round_int8(x[0]), *x[1:]))
    return len(mods)


def _qlinears(layers):
    for i, layer in enumerate(layers):
        for name, m in layer.mlp.named_children():
            if isinstance(m, QuantLinear):
                yield i, name, m


def _empty_cuda_cache(device):
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()


def quantize_layers(layers, config, lora_r=32, lora_alpha=64, teacher=False, clip_search=False) -> None:
    for layer in layers:
        for name, (bits, group) in CONFIGS[config].items():
            lin = getattr(layer.mlp, name)
            r = lora_r if name in LORA_TARGETS else 0
            q = QuantLinear.from_linear(lin, bits, group, r, lora_alpha, teacher, clip_search)
            device = lin.weight.device
            setattr(layer.mlp, name, q)
            del lin
            _empty_cuda_cache(device)


def make_skeleton(layers, config, lora_r=32, lora_alpha=64, device="cuda") -> None:
    for layer in layers:
        for name, (bits, group) in CONFIGS[config].items():
            lin = getattr(layer.mlp, name)
            r = lora_r if name in LORA_TARGETS else 0
            q = QuantLinear(lin.in_features, lin.out_features, bits, group, r, lora_alpha, False, device)
            setattr(layer.mlp, name, q)
            del lin
            _empty_cuda_cache(device)


def set_mode(layers, mode: str) -> None:
    assert mode in ("student", "teacher")
    for _, _, m in _qlinears(layers):
        m.mode = mode


def set_cache(layers, flag: bool) -> None:
    for _, _, m in _qlinears(layers):
        m.cache = flag
        m._cached = None


def materialize_cache(layers, dtype=torch.bfloat16, lora_sd: dict | None = None, lora_scaling: float = 2.0) -> None:
    """Eval only: replace the packed weights of every QuantLinear by one dequantized copy, layer by layer.
    Rows are dequantized in chunks so the fp32 temporaries stay small on a nearly full GPU."""
    for i, name, m in _qlinears(layers):
        sd_A = lora_sd.get(f"L{i}.{name}.lora_A") if lora_sd else None
        sd_B = lora_sd.get(f"L{i}.{name}.lora_B") if lora_sd else None
        w = torch.empty(m.out_features, m.in_features, dtype=dtype, device=m.qweight.device)
        for r in range(0, m.out_features, 1024):
            codes = unpack(m.qweight[r:r + 1024], m.bits, m.in_features)
            blk = dequantize(codes, m.scale[r:r + 1024], m.zero[r:r + 1024], m.group, torch.float32)
            if m.lora_r > 0:  # merge the adapter into the eval copy; saves its memory and compute
                blk += (m.lora_B[r:r + 1024].float() @ m.lora_A.float()) * m.scaling
            if sd_A is not None:  # adapter from a file: moved to the GPU one module at a time
                blk += (sd_B[r:r + 1024].to(blk.device).float() @ sd_A.to(blk.device).float()) * lora_scaling
            w[r:r + 1024] = blk.to(dtype)
        m.cache, m._cached = True, w
        m.qweight = m.scale = m.zero = None
        if m.lora_r > 0:
            del m.lora_A, m.lora_B
            m.lora_r = 0
        _empty_cuda_cache(w.device)


def lora_parameters(layers) -> list[nn.Parameter]:
    return [p for _, _, m in _qlinears(layers) if m.lora_r > 0 for p in (m.lora_A, m.lora_B)]


def lora_state_dict(layers) -> dict[str, torch.Tensor]:
    sd = {}
    for i, name, m in _qlinears(layers):
        if m.lora_r > 0:
            sd[f"L{i}.{name}.lora_A"] = m.lora_A.detach().clone()
            sd[f"L{i}.{name}.lora_B"] = m.lora_B.detach().clone()
    return sd


def load_lora_state_dict(layers, sd) -> None:
    params = {}
    for i, name, m in _qlinears(layers):
        if m.lora_r > 0:
            params[f"L{i}.{name}.lora_A"] = m.lora_A
            params[f"L{i}.{name}.lora_B"] = m.lora_B
    if set(params) != set(sd):
        raise KeyError(f"lora keys mismatch: missing {set(params) - set(sd)}, unexpected {set(sd) - set(params)}")
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(sd[k])


def _layout(layers) -> dict[str, list[int]]:
    return {name: [m.bits, m.group] for _, name, m in _qlinears(layers[:1])}


def _extras(model, layers) -> dict[str, nn.Module]:
    mlp = {id(m) for _, _, m in _qlinears(layers)}
    return {n: m for n, m in model.named_modules()
            if isinstance(m, (QuantLinear, QuantEmbedding)) and id(m) not in mlp} if model is not None else {}


def save_packed(layers, path, model=None, shard_bytes: int = 3 * 2**30) -> list[str]:
    """MLP buffers as `L{i}.{name}.*`; with `model`, also its other quantized modules as `M.{name}.*`.
    Above `shard_bytes` the file is split into `{stem}-00001-of-0000N{suffix}` (host RAM is 9GB on the server)."""
    extras = _extras(model, layers)
    def disk(m, b):  # 3-bit weights are written as a true 3-bit stream
        t = getattr(m, b)
        return to_3bit_stream(t, m.in_features) if b == "qweight" and getattr(m, "bits", 0) == 3 else t

    items = [(f"M.{n}.{b}", disk(m, b)) for n, m in extras.items() for b in ("qweight", "scale", "zero")]
    items += [(f"L{i}.{name}.{b}", disk(m, b)) for i, name, m in _qlinears(layers) for b in ("qweight", "scale", "zero")]
    shards, cur, size = [], [], 0
    for k, t in items:
        if cur and size + t.numel() * t.element_size() > shard_bytes:
            shards.append(cur)
            cur, size = [], 0
        cur.append((k, t))
        size += t.numel() * t.element_size()
    shards.append(cur)
    layout = _layout(layers)
    config = next((c for c, v in CONFIGS.items() if {k: list(t) for k, t in v.items()} == layout), "custom")
    meta = {"config": config, "layout": json.dumps(layout),
            "extras": json.dumps({n: type(m).__name__ for n, m in extras.items()})}
    path = Path(path)
    paths = [path] if len(shards) == 1 else [
        path.with_name(f"{path.stem}-{i + 1:05d}-of-{len(shards):05d}{path.suffix}") for i in range(len(shards))]
    for p, sh in zip(paths, shards):
        save_file({k: t.detach().contiguous().cpu() for k, t in sh}, str(p), metadata=meta)
    return [str(p) for p in paths]


def packed_files(path) -> list[Path]:
    path = Path(path)
    if path.exists():
        return [path]
    return sorted(path.parent.glob(f"{path.stem}-*-of-*{path.suffix}"))


def load_packed(layers, path, device, model=None) -> None:
    """`path` is a single packed file or the base name of its shards (see save_packed)."""
    mods = {f"L{i}.{name}": m for i, name, m in _qlinears(layers)}
    mods.update({f"M.{n}": m for n, m in _extras(model, layers).items()})
    files = packed_files(path)
    if not files:
        raise FileNotFoundError(path)
    expected = {f"{p}.{b}" for p in mods for b in ("qweight", "scale", "zero")}
    seen = set()
    for fn in files:
        with safe_open(str(fn), framework="pt", device=str(device)) as f:
            md = f.metadata()
            if json.loads(md["layout"]) != _layout(layers):
                raise ValueError(f"layout mismatch: file {md['layout']}, model {_layout(layers)}")
            if json.loads(md.get("extras", "{}")) != {n: type(m).__name__ for n, m in _extras(model, layers).items()}:
                raise ValueError("quantized non-MLP modules of the file and the model differ")
            for k in f.keys():
                if k not in expected:
                    raise KeyError(f"packed file key not in the model: {k}")
                p, _, b = k.rpartition(".")
                t, dst = f.get_tensor(k), getattr(mods[p], b)
                if b == "qweight" and getattr(mods[p], "bits", 0) == 3 and t.shape != dst.shape:  # true 3-bit stream (old files: nibbles)
                    t = from_3bit_stream(t, mods[p].in_features)
                dst.copy_(t)
                seen.add(k)
    if seen != expected:
        raise KeyError(f"packed files miss {len(expected - seen)} keys")
    set_cache(layers, False)


def packed_nbytes(layers, model=None) -> int:
    mods = [m for _, _, m in _qlinears(layers)] + list(_extras(model, layers).values())
    return sum(getattr(m, b).numel() * getattr(m, b).element_size() for m in mods for b in ("qweight", "scale", "zero"))
