#!/bin/bash
# Argoverse 2 100장면 minADE, LoRA 없음. 앞: BF16 에서 CoT 생략, 프레임 줄이기. 뒤: MLP w2 위에서 나머지를 2/4-bit 로.
# 다시 실행하면 이어서 돈다.   bash scripts/low_bits.sh
. /mnt/srv/home/dlpc.4200/a2e/env.sh
PY=$A/lowbits/venv/bin/python  # 새 image 에는 원래 venv 의 python 이 없다
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD:$PYTHONPATH
P=$A/packs/av2
OUT=results/low_bits
mkdir -p $OUT
run() {
  n=$1; shift
  for try in 1 2 3; do
    echo "$(date) $n try $try"
    $PY -u -m a2b.evaluate run --model $M --out $OUT/$n.jsonl "$@" >> $OUT/$n.log 2>&1; rc=$?
    echo "$(date) $n rc=$rc"
    [ $rc = 0 ] && break
  done
}
run bf16 --packs $P --cond bf16
run bf16_nocot --packs $P --cond bf16 --no-cot
for f in 2 1; do
  $PY -u -m a2b.av2 pack --model $M --data $A/data/av2 --out $A/packs/av2_f$f --frames $f > $OUT/pack_f$f.log 2>&1; rc=$?; echo "$(date) pack f$f rc=$rc"
  run bf16_f$f --packs $A/packs/av2_f$f --cond bf16 --tag f$f
done
$PY -m a2b.evaluate summary $OUT/*.jsonl > $OUT/summary.md
run w2 --packs $P --cond w2
run w2_attn2 --packs $P --cond w2 --low kv,qo:2
run w2_vision2 --packs $P --cond w2 --low vision:2
run w2_expert2 --packs $P --cond w2 --low expert:2
run w2_embhead2 --packs $P --cond w2 --low embed,lm_head:2
run w2_all2 --packs $P --cond w2 --low expert,kv,qo,lm_head,embed,vision:2
run w2_all4 --packs $P --cond w2 --low expert,kv,qo,lm_head,embed,vision:4
$PY -m a2b.evaluate summary $OUT/*.jsonl > $OUT/summary.md
