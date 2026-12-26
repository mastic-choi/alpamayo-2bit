#!/bin/bash
# 전부 2-bit (MLP down 만 4-bit): healing 학습 -> 압축 폴더 -> 6.5 GiB 한도 -> 100장면. healing 전 결과는 w2_all2.jsonl (AWQ 를 쓰면 w2_all2_awq.jsonl).
# bash scripts/all2.sh [기다릴 pid]   다시 실행하면 이어서 돈다.
while [ -n "$1" ] && kill -0 "$1" 2>/dev/null; do sleep 60; done
cd "$(dirname "$0")/.."
. /mnt/srv/home/dlpc.4200/a2e/env.sh
PY=$A/lowbits/venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
export PYTHONPATH=$PWD:$PYTHONPATH
LOW="kv,qo:2;vision:2;lm_head:2;embed:2;expert:2"
RUN=runs/all2; D=compact/all2; R=results/compact_all2
AWQ=$(cat runs/awq/use.txt 2>/dev/null)  # "--awq 파일" 또는 빈 값 (scripts/awq.sh)
LORA=$RUN/lora_step279.safetensors
mkdir -p $RUN $R
for try in 1 2; do
  [ -f $LORA ] && break
  X=; [ -f $RUN/state.pt ] && X=--resume
  echo "$(date) all2 train try $try"
  $PY -u -m a2b.train train --model $M --packs $A/packs/av2_train --cot $A/runs/w2_av2/cot.jsonl --config w2 --low "$LOW" $AWQ --out $RUN $X >> $RUN/train.log 2>&1; rc=$?
  echo "$(date) all2 train rc=$rc"
done
[ -f $LORA ] || { echo "$(date) all2 training did not finish"; exit 1; }
[ -f $D/compact.json ] || { $PY -u -m a2b.compact save --model $M --low "$LOW" $AWQ --lora $LORA --out $D; rc=$?; echo "$(date) all2 save rc=$rc"; }
$PY -u -m a2b.compact demo --dir $D --packs $A/packs/av2 --n 10 --cap-gib 6.5 --report $R/full.json; rc=$?; echo "$(date) all2 demo rc=$rc"
for try in 1 2 3; do
  $PY -u -m a2b.evaluate run --model $M --packs $A/packs/av2 --cond w2 --compact $D --tag all2_healed --out results/low_bits/compact_all2.jsonl >> $R/eval.log 2>&1; rc=$?
  echo "$(date) all2 eval rc=$rc"
  [ $rc = 0 ] && break
done
$PY -m a2b.evaluate summary results/low_bits/*.jsonl > results/low_bits/summary.md
echo "$(date) ALL2 DONE"
bash scripts/worst.sh all2
