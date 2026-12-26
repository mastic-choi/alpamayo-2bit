#!/bin/bash
# 밤새 돌리기 전 확인: 가장 빡빡한 설정(전부 2-bit)으로 학습 2 step, 그 LoRA 로 평가 2장면, pruning 2장면, kernel latency
. /mnt/srv/home/dlpc.4200/a2e/env.sh
PY=$A/lowbits/venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD:$PYTHONPATH
S=/tmp/smoke; rm -rf $S; mkdir -p $S/train $S/eval
for f in $(ls $A/packs/av2_train/*.safetensors | head -60); do ln -s $f $S/train/; done
for f in $(ls $A/packs/av2/*.safetensors | head -2); do ln -s $f $S/eval/; done
LOW="kv,qo:2;vision:2;lm_head:2;embed:4"
$PY -u -m a2b.train train --model $M --packs $S/train --cot $A/runs/w2_av2/cot.jsonl --config w2 --low "$LOW" --out $S/run --accum 2 --epochs 1 --max-steps 2; echo "SMOKE train rc=$?"
L=$(ls $S/run/lora_step*.safetensors | tail -1)
$PY -u -m a2b.evaluate run --model $M --packs $S/eval --cond w2 --low "$LOW" --lora $L --out $S/eval.jsonl; echo "SMOKE eval rc=$?"
$PY -u -m a2b.evaluate run --model $M --packs $S/eval --cond bf16 --prune temporal --keep 0.5 --out $S/prune.jsonl; echo "SMOKE prune rc=$?"
nvcc -O3 --use_fast_math -arch=sm_86 -shared -Xcompiler -fPIC kernel/gemv_lowbit.cu -o kernel/gemv_lowbit.so
$PY -u -m a2b.latency --model $M --pack $(ls $S/eval/*.safetensors | head -1) --reps 3 --out $S/latency.json; echo "SMOKE latency rc=$?"
