"""Quantize the LM MLPs (and, for deploy_* conds, the INT8 parts) of the BF16 model and write the packed weights.
Usage: save_packed.py MODEL_DIR COND OUT"""
import os
from pathlib import Path
import sys

from a2b.data import load_model
from a2b.quant import DEPLOY, quantize_layers, quantize_named, save_packed

model_dir, cond, out = sys.argv[1:4]
model = load_model(model_dir)
layers = model.vlm.model.language_model.layers
quantize_layers(layers, "w2" if cond in DEPLOY else cond, lora_r=0)
if cond in DEPLOY:
    quantize_named(model, cond)
out = Path(out)
tmp = out.parent / (out.name + ".tmp")  # shards are written in a .tmp dir, then renamed one by one
tmp.mkdir(parents=True, exist_ok=True)
files = [Path(f) for f in save_packed(layers, tmp / out.name, model)]
for f in files:
    os.replace(f, out.parent / f.name)
tmp.rmdir()
print("saved", [f.name for f in files], sum((out.parent / f.name).stat().st_size for f in files) / 2**30, "GiB")
