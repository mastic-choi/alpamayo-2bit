#!/bin/bash
# MLP 만 2-bit 인 w2 를 AWQ 배율로 다시 양자화하고 healing 을 처음부터 한다. 다시 실행하면 이어서 돈다.
cd "$(dirname "$0")/.."
. /mnt/srv/home/dlpc.4200/a2e/env.sh
PY=$A/lowbits/venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PYTHONPATH
AWQ=$(cat runs/awq/use.txt); RUN=runs/w2_awq; L=$RUN/lora_step279.safetensors; mkdir -p $RUN
for try in 1 2; do
  [ -f $L ] && break
  R=; [ -f $RUN/state.pt ] && R=--resume
  $PY -u -m a2b.train train --model $M --packs $A/packs/av2_train --cot $A/runs/w2_av2/cot.jsonl --config w2 $AWQ --out $RUN $R >> $RUN/train.log 2>&1; rc=$?
  echo "$(date) W2AWQ train rc=$rc"
done
[ -f $L ] || { echo "$(date) W2AWQ training did not finish"; exit 1; }
for try in 1 2 3; do
  $PY -u -m a2b.evaluate run --model $M --packs $A/packs/av2 --cond w2 $AWQ --lora $L --out results/low_bits/w2_awq_lora.jsonl >> results/low_bits/w2_awq_lora.log 2>&1; rc=$?
  echo "$(date) W2AWQ eval rc=$rc"
  [ $rc = 0 ] && break
done
bash scripts/bias.sh
