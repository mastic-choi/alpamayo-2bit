#!/bin/bash
# auto.sh 다음: 이미지 토큰 50% 만 보는 student 로 combo LoRA 를 이어서 학습한다. 다시 실행하면 이어서 돈다.
# bash scripts/prune_heal.sh        학습 전 평가 -> 학습 -> 학습 후 평가
# bash scripts/prune_heal.sh smoke  학습 코드 확인만 (1 step 씩 두 번, 평가 2장면)
cd "$(dirname "$0")/.."
. /mnt/srv/home/dlpc.4200/a2e/env.sh
PY=$A/lowbits/venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
export PYTHONPATH=$PWD:$PYTHONPATH
COT=$A/runs/w2_av2/cot.jsonl
if [ "$1" = smoke ]; then
  S=/tmp/smoke_prune; rm -rf $S; mkdir -p $S/train $S/eval
  for f in $(ls $A/packs/av2_train/*.safetensors | head -60); do ln -s $f $S/train/; done
  for f in $(ls $A/packs/av2/*.safetensors | head -2); do ln -s $f $S/eval/; done
  LOW="kv,qo:2;vision:2;lm_head:2;embed:4"
  T="$PY -u -m a2b.train train --model $M --packs $S/train --cot $COT --config w2 --low $LOW --prune temporal --accum 2 --epochs 1 --max-steps 1"
  $T --out $S/a; echo "SMOKE prune train rc=$?"
  $T --out $S/b --init $S/a/lora_step1.safetensors; echo "SMOKE prune train init rc=$?"
  $PY -u -m a2b.evaluate run --model $M --packs $S/eval --cond w2 --low "$LOW" --lora $S/b/lora_step1.safetensors --prune temporal --keep 0.5 --out $S/eval.jsonl; echo "SMOKE prune eval rc=$?"
  exit
fi
bash scripts/extra.sh
OUT=results/low_bits
RUN=runs/combo_prune
INIT=runs/combo/lora_step279.safetensors
[ -f $INIT ] || { echo "$(date) no finished combo LoRA"; exit 1; }
LOW=$(cat runs/combo/spec.txt)
AWQ=$(cat runs/awq/use.txt 2>/dev/null)  # "--awq 파일" 또는 빈 값 (scripts/awq.sh)
mkdir -p $RUN
[ -s $RUN/mode.txt ] || $PY -c "
from a2b.choose import load
m = {k: load(f'$OUT/bf16_{k}50.jsonl') for k in ('temporal', 'random')}
assert all(len(v) >= 100 for v in m.values()), {k: len(v) for k, v in m.items()}
print(min(m, key=lambda k: sum(m[k].values()) / len(m[k])))" > $RUN/mode.txt || { rm -f $RUN/mode.txt; echo "$(date) choosing the pruning mode failed"; exit 1; }
MODE=$(cat $RUN/mode.txt)
echo "$(date) prune $MODE, spec $LOW"
run() {
  n=$1; shift
  for try in 1 2 3; do
    echo "$(date) $n try $try"
    $PY -u -m a2b.evaluate run --model $M --packs $A/packs/av2 --cond w2 --low "$LOW" $AWQ --prune $MODE --keep 0.5 --out $OUT/$n.jsonl "$@" >> $OUT/$n.log 2>&1; rc=$?
    echo "$(date) $n rc=$rc"
    [ $rc = 0 ] && break
  done
}
run combo_lora_prune50 --lora $INIT --tag before
for try in 1 2; do
  [ -f $RUN/lora_step279.safetensors ] && break
  R="--init $INIT"; [ -f $RUN/state.pt ] && R=--resume
  echo "$(date) train try $try"
  $PY -u -m a2b.train train --model $M --packs $A/packs/av2_train --cot $COT --config w2 --low "$LOW" $AWQ --prune $MODE --keep 0.5 --out $RUN $R >> $RUN/train.log 2>&1; rc=$?
  echo "$(date) train rc=$rc"
done
[ -f $RUN/lora_step279.safetensors ] || { echo "$(date) training did not finish"; exit 1; }
run combo_prune50_lora --lora $RUN/lora_step279.safetensors --tag after
$PY -m a2b.evaluate summary $OUT/*.jsonl > $OUT/summary.md
$PY -m a2b.breakdown --packs $A/packs/av2 --base $OUT/bf16.jsonl --hard $A/results/av2/hard.json $OUT/*.jsonl > $OUT/breakdown.md 2>&1
echo "$(date) PRUNE HEAL DONE"
bash scripts/worst.sh prune50
