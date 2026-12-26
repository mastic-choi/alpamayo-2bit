#!/bin/bash
# bash scripts/prune.sh [기다릴 pid] : BF16 에서 image token 50% 만 남긴다 (시간 방식, 무작위). 다시 실행하면 이어서 돈다.
while [ -n "$1" ] && kill -0 "$1" 2>/dev/null; do sleep 60; done
. /mnt/srv/home/dlpc.4200/a2e/env.sh
PY=$A/lowbits/venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD:$PYTHONPATH
OUT=results/low_bits
for m in temporal random; do
  for try in 1 2 3; do
    echo "$(date) $m try $try"
    $PY -u -m a2b.evaluate run --model $M --packs $A/packs/av2 --cond bf16 --prune $m --keep 0.5 --out $OUT/bf16_${m}50.jsonl >> $OUT/bf16_${m}50.log 2>&1; rc=$?
    echo "$(date) $m rc=$rc"
    [ $rc = 0 ] && break
  done
done
