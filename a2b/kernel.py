"""QuantLinear 의 packed weight 를 kernel/gemv_lowbit.cu 로 바로 계산한다 (2/4-bit).

토큰 1개(decode)는 읽으면서 곱하고, 여러 토큰(prefill)은 GPU 에서 BF16 으로 풀어 F.linear 로 곱한다.
int8=True 면 입력을 토큰마다 INT8 로 바꿔 정수로 곱한다 (LoRA 와 bias 는 BF16). 여러 토큰은 INT8 weight 로 풀어 cuBLAS 로.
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
        _lib.gemv_int8.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 8 + [ctypes.c_int, ctypes.c_float] + [ctypes.c_int] * 5
        _lib.unpack_int8.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3
        _lib.quant_tokens.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2
        _lib.finish_int8.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2
    return _lib


_blas = _tmp = None  # _tmp: work space of the one-token kernel, shared by all layers
CHUNK = 1024  # tokens per INT32 result


def _gemm_int8(w, q):
    """q [T, in] INT8 x w [out, in] INT8 -> [T, out] INT32, with the cuBLAS that PyTorch already loaded."""
    global _blas
    if _blas is None:
        paths = {l.split()[-1] for l in open("/proc/self/maps") if "libcublas.so" in l}
        assert paths, "PyTorch has not loaded cuBLAS"
        lib, handle = ctypes.CDLL(paths.pop()), ctypes.c_void_p()
        assert lib.cublasCreate_v2(ctypes.byref(handle)) == 0
        _blas = lib, handle
    lib, handle = _blas
    (out, inp), T = w.shape, q.shape[0]
    y = torch.empty(T, out, dtype=torch.int32, device=q.device)
    one, zero, p, i = ctypes.c_int32(1), ctypes.c_int32(0), ctypes.c_void_p, ctypes.c_int
    # enums: transpose 1/0, CUDA_R_8I 3, CUDA_R_32I 10, CUBLAS_COMPUTE_32I 72, CUBLAS_GEMM_DEFAULT -1
    rc = lib.cublasGemmEx(handle, i(1), i(0), i(out), i(T), i(inp), ctypes.byref(one), p(w.data_ptr()), i(3), i(inp),
                          p(q.data_ptr()), i(3), i(inp), ctypes.byref(zero), p(y.data_ptr()), i(10), i(out), i(72), i(-1))
    assert rc == 0, f"cublasGemmEx INT8: status {rc}"
    return y


def supported(q: QuantLinear) -> bool:
    return q.bits in (2, 4) and q.in_features % q.group == 0 and q.group * q.bits % 64 == 0


class KernelLinear(nn.Module):
    int8 = False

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
        lo, hi = q.zero.float(), q.zero.float() + q.scale.float() * (2**q.bits - 1)
        self.register_buffer("row_scale", torch.maximum(lo.abs(), hi.abs()).amax(1).clamp_min(1e-8) / 127)  # INT8 weight 의 scale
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

    def _gemv_int8(self, x):
        global _tmp
        ng, out = self.scale.shape
        x = x.to(torch.bfloat16).contiguous()
        lora = (self.lora_A.data_ptr(), self.lora_B.data_ptr(), len(self.lora_A), self.scaling) if self.scaling else (None, None, 0, 0.0)
        n = self.in_features // 4 + ng + 1 + out + lora[2]
        if _tmp is None or _tmp.numel() < n:
            _tmp = torch.empty(n, dtype=torch.int32, device=x.device)
        y = torch.empty(out, dtype=torch.bfloat16, device=x.device)
        _kernel().gemv_int8(self.bits, *(t.data_ptr() for t in (self.codes, self.scale, self.zero, x, _tmp, y)), *lora,
                            self.in_features, out, ng, self.words, self.slices)
        return y

    def _gemm_int8(self, x):
        ng, out = self.scale.shape
        k, inp = _kernel(), self.in_features
        w = torch.empty(out, inp, dtype=torch.int8, device=x.device)
        k.unpack_int8(self.bits, *(t.data_ptr() for t in (self.codes, self.scale, self.zero, self.row_scale, w)), out, ng, self.words)
        x2 = x.to(torch.bfloat16).contiguous().view(-1, inp)
        y = torch.empty(x2.shape[0], out, dtype=torch.bfloat16, device=x.device)
        for c, d in zip(x2.split(CHUNK), y.split(CHUNK)):
            q = torch.empty_like(c, dtype=torch.int8)
            s = torch.empty(len(c), device=x.device)
            k.quant_tokens(c.data_ptr(), q.data_ptr(), s.data_ptr(), len(c), inp)
            k.finish_int8(_gemm_int8(w, q).data_ptr(), s.data_ptr(), self.row_scale.data_ptr(), d.data_ptr(), len(c), out)
        return y.view(*x.shape[:-1], out)

    def forward(self, x):
        ng, out = self.scale.shape
        gemv = self._gemv_int8 if self.int8 else self._gemv
        one = x.numel() == self.in_features or out > 16384  # lm_head: the whole BF16 weight would be 1.2 GiB
        if one:
            rows = [gemv(r) for r in x.reshape(-1, self.in_features)]
            y = (rows[0] if len(rows) == 1 else torch.stack(rows)).view(*x.shape[:-1], out).to(x.dtype)
        elif self.int8:
            y = self._gemm_int8(x)
        else:
            w = torch.empty(out, self.in_features, dtype=torch.bfloat16, device=x.device)
            _kernel().unpack_lowbit(self.bits, *(t.data_ptr() for t in (self.codes, self.scale, self.zero, w)),
                                    out, ng, self.words)
            y = F.linear(x, w.to(x.dtype))
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        if self.scaling is None or gemv == self._gemv_int8 and one:  # that kernel adds the LoRA itself
            return y
        return y + F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * self.scaling


def use_int8(root, vision: bool = False) -> int:
    """KernelLinear 를 정수 계산으로 바꾼다. 비전 (토큰 적고 층이 작다) 은 따로 켠다.

    action expert 는 BF16 으로 둔다: 한 번에 64토큰이라 weight 를 푸는 시간이 대부분이어서 정수가 더 느렸다 (A5000).
    """
    mods = [m for n, m in root.named_modules() if isinstance(m, KernelLinear)
            and not n.startswith(("expert.", "action_")) and (vision or "visual" not in n)]
    for m in mods:
        m.int8 = True
    return len(mods)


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
