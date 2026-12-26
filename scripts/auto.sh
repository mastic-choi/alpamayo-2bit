#!/bin/bash
# 남은 것을 순서대로: 2/4-bit 부분별 평가 -> latency -> pruning -> 조합 선택 -> 조합 평가 -> healing 학습 -> 재평가.
# 끝난 것은 건너뛰므로 끊기면 다시 실행하면 된다.   bash scripts/auto.sh [기다릴 pid]
while [ -n "$1" ] && kill -0 "$1" 2>/dev/null; do sleep 60; done
cd "$(dirname "$0")/.."
bash scripts/low_bits.sh
bash scripts/latency.sh
bash scripts/prune.sh
. /mnt/srv/home/dlpc.4200/a2e/env.sh
PY=$A/lowbits/venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
export PYTHONPATH=$PWD:$PYTHONPATH
OUT=results/low_bits
RUN=runs/combo
mkdir -p $RUN
[ -s $RUN/spec.txt ] || $PY -m a2b.choose $OUT > $RUN/spec.txt || { rm -f $RUN/spec.txt; echo "$(date) choose failed"; exit 1; }
LOW=$(cat $RUN/spec.txt)
echo "$(date) spec $LOW"
run() {
  n=$1; shift
  for try in 1 2 3; do
    echo "$(date) $n try $try"
    $PY -u -m a2b.evaluate run --model $M --packs $A/packs/av2 --out $OUT/$n.jsonl "$@" >> $OUT/$n.log 2>&1; rc=$?
    echo "$(date) $n rc=$rc"
    [ $rc = 0 ] && break
  done
}
run combo --cond w2 --low "$LOW"
for try in 1 2; do  # 한 번 죽으면 저장한 step 부터 다시
  [ -f $RUN/lora_step279.safetensors ] && break
  R=; [ -f $RUN/state.pt ] && R=--resume
  echo "$(date) train try $try"
  $PY -u -m a2b.train train --model $M --packs $A/packs/av2_train --cot $A/runs/w2_av2/cot.jsonl --config w2 --low "$LOW" --out $RUN $R >> $RUN/train.log 2>&1; rc=$?
  echo "$(date) train rc=$rc"
done
L=$(ls -v $RUN/lora_step*.safetensors 2>/dev/null | tail -1)
[ -n "$L" ] || { echo "$(date) no LoRA"; exit 1; }
run combo_lora --cond w2 --low "$LOW" --lora $L
$PY -m a2b.evaluate summary $OUT/*.jsonl > $OUT/summary.md
$PY -m a2b.breakdown --packs $A/packs/av2 --base $OUT/bf16.jsonl --hard $A/results/av2/hard.json $OUT/*.jsonl > $OUT/breakdown.md 2>&1
echo "$(date) ALL DONE"
bash scripts/worst.sh mix
