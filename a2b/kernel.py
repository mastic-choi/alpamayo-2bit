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


def supported(q: QuantLinear) -> bool:
    return q.bits in (2, 4) and q.in_features % q.group == 0 and q.group * q.bits % 64 == 0


class KernelLinear(nn.Module):
    def __init__(self, q: QuantLinear):
        super().__init__()
        assert supported(q)
        self.bias = q.bias
        self.bits, self.group, self.in_features, self.out_features = q.bits, q.group, q.in_features, q.out_features
        self.words = q.group * q.bits // 64
        # 한 row 의 byte 를 8개씩 묶으면 code 순서가 그대로인 64-bit word 가 된다 (little-endian). [ng*words, out] 로 눕힌다
        self.register_buffer("codes", q.qweight.contiguous().view(torch.int64).t().contiguous())
        self.register_buffer("scale", q.scale.t().contiguous())
        self.register_buffer("zero", q.zero.t().contiguous())
        self.slices = 16 if q.bits == 2 else 8  # RTX 3090 에서 고른 값
        self.scaling = q.scaling if q.lora_r > 0 else None
        if q.lora_r > 0:  # BF16: the forward uses the dtype of x anyway
            self.register_buffer("lora_A", q.lora_A.data.to(torch.bfloat16))
            self.register_buffer("lora_B", q.lora_B.data.to(torch.bfloat16))

    def _gemv(self, x):
        ng, out = self.scale.shape
        xf = x.float().contiguous()
        sx = xf.reshape(ng, self.group).sum(1)
        y = torch.zeros(out, device=x.device)
        _kernel().gemv_lowbit(self.bits, *(t.data_ptr() for t in (self.codes, self.scale, self.zero, xf, sx, y)),
                              out, ng, self.words, self.slices)
        return y.to(x.dtype)

    def forward(self, x):
        ng, out = self.scale.shape
        if x.numel() == self.in_features or out > 16384:  # lm_head: the whole BF16 weight would be 1.2 GiB
            y = torch.stack([self._gemv(r) for r in x.reshape(-1, self.in_features)]).reshape(*x.shape[:-1], out)
        else:
            w = torch.empty(out, self.in_features, dtype=torch.bfloat16, device=x.device)
            _kernel().unpack_lowbit(self.bits, *(t.data_ptr() for t in (self.codes, self.scale, self.zero, w)),
                                    out, ng, self.words)
            y = F.linear(x, w.to(x.dtype))
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        if self.scaling is None:
            return y
        return y + F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * self.scaling


def use_kernel(root) -> int:
    """root 안의 2/4-bit QuantLinear 를 KernelLinear 로 바꾼다 (8-bit, 나누어떨어지지 않는 크기는 그대로). 바꾼 수를 돌려준다."""
    n = 0
    # QuantLinear 를 목록에 담으면 다 바꿀 때까지 옛 weight 가 남아 메모리가 두 배로 든다
    for parent in [p for p in root.modules() if not isinstance(p, QuantLinear)]:
        for name, m in list(parent.named_children()):
            if isinstance(m, QuantLinear) and supported(m):
                setattr(parent, name, KernelLinear(m))
                n += 1
    return n
