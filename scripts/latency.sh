#!/bin/bash
# bash scripts/latency.sh [기다릴 pid] : 앞 작업이 끝난 뒤 kernel 을 build 하고 속도를 잰다
while [ -n "$1" ] && kill -0 "$1" 2>/dev/null; do sleep 60; done
[ -f "$(dirname "$0")/../results/latency/a5000.json" ] && exit  # 이미 쟀다
. /mnt/srv/home/dlpc.4200/a2e/env.sh
PY=$A/lowbits/venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD:$PYTHONPATH
nvcc -O3 --use_fast_math -arch=sm_86 -shared -Xcompiler -fPIC kernel/gemv_lowbit.cu -o kernel/gemv_lowbit.so || exit 1
$PY -u -m a2b.latency --model $M --pack "$(ls $A/packs/av2/*.safetensors | head -1)" --out results/latency/a5000.json; rc=$?
echo "$(date) latency rc=$rc"
