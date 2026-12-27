#!/bin/bash
# prune_heal.sh 다음: 고른 조합을 진짜 2/4-bit 폴더로 저장하고, 6.5 GiB 한도에서 돌려 보고, 정수 계산으로 100장면을 평가한다.
# bash scripts/compact.sh        runs/combo 의 조합 + 마지막 LoRA
# bash scripts/compact.sh smoke  코드와 메모리 확인만 (prune_heal.sh smoke 의 LoRA)
cd "$(dirname "$0")/.."
. /mnt/srv/home/dlpc.4200/a2e/env.sh
PY=$A/lowbits/venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
export PYTHONPATH=$PWD:$PYTHONPATH
P=$A/packs/av2
nvcc -O3 --use_fast_math -arch=sm_86 -shared -Xcompiler -fPIC kernel/gemv_lowbit.cu -o kernel/gemv_lowbit.so || exit 1
if [ "$1" = smoke ]; then
  AWQ=; LOW="kv,qo:4;vision:4;lm_head:4;embed:4;expert:2"
  LORA=/tmp/smoke_prune/b/lora_step1.safetensors; [ -f $LORA ] && LORA="--lora $LORA" || LORA=
  D=compact/smoke; R=results/compact_smoke; N=2; MODE=temporal; rm -rf $D $R
  rm -f /tmp/smoke_prune/*/state.pt  # /tmp 는 RAM 이다
else
  LOW=$(cat runs/combo/spec.txt) || exit 1
  AWQ=$(cat runs/awq/use.txt 2>/dev/null)  # "--awq 파일" 또는 빈 값 (scripts/awq.sh)
  LORA=runs/combo_prune/lora_step279.safetensors; MODE=$(cat runs/combo_prune/mode.txt)
  [ -f $LORA ] || { echo "$(date) no pruned LoRA, using the healed one"; LORA=runs/combo/lora_step279.safetensors; MODE=${MODE:-temporal}; }
  [ -f $LORA ] || { echo "$(date) no LoRA"; exit 1; }
  LORA="--lora $LORA"; D=compact/combo; R=results/compact; N=10
fi
$PY -c "from a2b.latency import _check; _check()"; rc=$?; echo "$(date) COMPACT kernel check rc=$rc"
[ -f $D/compact.json ] || { $PY -u -m a2b.compact save --model $M --low "$LOW" $AWQ $LORA --out $D; rc=$?; echo "$(date) COMPACT save rc=$rc"; }
$PY -u -m a2b.compact demo --dir $D --packs $P --n $N --cap-gib 6.5 --report $R/full.json; rc=$?; echo "$(date) COMPACT demo all tokens rc=$rc"
$PY -u -m a2b.compact demo --dir $D --packs $P --n $N --cap-gib 6.5 --prune $MODE --report $R/prune50.json; rc=$?; echo "$(date) COMPACT demo prune50 rc=$rc"
$PY -u -m a2b.compact demo --dir $D --packs $P --n $N --cap-gib 6.5 --prune $MODE --int8 llm --report $R/prune50_int8.json; rc=$?; echo "$(date) COMPACT demo prune50 int8 rc=$rc"
[ "$1" = smoke ] && { rm -rf $D /tmp/smoke_prune; exit; }
for try in 1 2 3; do
  $PY -u -m a2b.evaluate run --model $M --packs $P --cond w2 --compact $D --prune $MODE --keep 0.5 --a8 mlp,kv,qo,lm_head --tag packed --out results/low_bits/compact_prune50_int8.jsonl >> $R/eval.log 2>&1; rc=$?
  echo "$(date) COMPACT eval rc=$rc"
  [ $rc = 0 ] && break
done
$PY -m a2b.evaluate summary results/low_bits/*.jsonl > results/low_bits/summary.md
echo "$(date) COMPACT DONE"
