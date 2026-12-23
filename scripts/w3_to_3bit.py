"""Rewrite a packed w3 file (3-bit codes as nibbles) with true 3-bit streams. CPU, tensor by tensor.
Usage: w3_to_3bit.py IN OUT"""
import os
import sys
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

from a2b.quant import from_3bit_stream, to_3bit_stream

src, dst = sys.argv[1:3]
out = {}
with safe_open(src, framework="pt") as f:
    md = f.metadata()
    for k in f.keys():
        t = f.get_tensor(k)
        if k.endswith((".gate_proj.qweight", ".up_proj.qweight")):  # the 3-bit layers of config w3
            n = t.shape[1] * 2
            s = to_3bit_stream(t, n)
            assert (from_3bit_stream(s, n) == t).all(), k
            t = s
        out[k] = t
tmp = Path(dst + ".tmp")
save_file(out, str(tmp), metadata=md)
os.replace(tmp, dst)
print("saved", dst, os.path.getsize(src) / 2**30, "->", os.path.getsize(dst) / 2**30, "GiB")
