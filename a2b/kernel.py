"""QuantLinear 의 packed weight 를 kernel/gemv_lowbit.cu 로 바로 계산한다 (2/4-bit).

토큰 1개(decode)는 읽으면서 곱하고, 여러 토큰(prefill)은 GPU 에서 BF16 으로 풀어 F.linear 로 곱한다.
    nvcc -O3 --use_fast_math -arch=sm_86 -shared -Xcompiler -fPIC kernel/gemv_lowbit.cu -o kernel/gemv_lowbit.so
"""
import ctypes
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from a2b.quant import QuantLinear

SO = Path(__file__).resolve().parents[1] / "kernel" / "gemv_lowbit.so"
_lib = None


def _kernel():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(str(SO))
        _lib.gemv_lowbit.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4
        _lib.unpack_lowbit.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3
    return _lib


class KernelLinear(nn.Module):
    def __init__(self, q: QuantLinear):
        super().__init__()
        assert q.bits in (2, 4) and q.bias is None and q.in_features % q.group == 0 and q.group * q.bits % 64 == 0
        self.bits, self.group, self.in_features, self.out_features = q.bits, q.group, q.in_features, q.out_features
        self.words = q.group * q.bits // 64
        # 한 row 의 byte 를 8개씩 묶으면 code 순서가 그대로인 64-bit word 가 된다 (little-endian). [ng*words, out] 로 눕힌다
        self.register_buffer("codes", q.qweight.contiguous().view(torch.int64).t().contiguous())
        self.register_buffer("scale", q.scale.t().contiguous())
        self.register_buffer("zero", q.zero.t().contiguous())
        self.slices = 16 if q.bits == 2 else 8  # RTX 3090 에서 고른 값
        self.lora = (q.lora_A.data, q.lora_B.data, q.scaling) if q.lora_r > 0 else None

    def forward(self, x):
        ng, out = self.scale.shape
        if x.numel() == self.in_features:
            xf = x.reshape(-1).float().contiguous()
            sx = xf.reshape(ng, self.group).sum(1)
            y = torch.zeros(out, device=x.device)
            _kernel().gemv_lowbit(self.bits, *(t.data_ptr() for t in (self.codes, self.scale, self.zero, xf, sx, y)),
                                  out, ng, self.words, self.slices)
            y = y.to(x.dtype).reshape(*x.shape[:-1], out)
        else:
            w = torch.empty(out, self.in_features, dtype=torch.bfloat16, device=x.device)
            _kernel().unpack_lowbit(self.bits, *(t.data_ptr() for t in (self.codes, self.scale, self.zero, w)),
                                    out, ng, self.words)
            y = F.linear(x, w.to(x.dtype))
        if self.lora is None:
            return y
        a, b, scaling = self.lora
        return y + F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype)) * scaling


def use_kernel(layers) -> int:
    """decoder layer 의 MLP QuantLinear 를 KernelLinear 로 바꾼다. 바꾼 수를 돌려준다."""
    n = 0
    for layer in layers:
        for name, m in list(layer.mlp.named_children()):
            if isinstance(m, QuantLinear):
                setattr(layer.mlp, name, KernelLinear(m))
                n += 1
    return n
