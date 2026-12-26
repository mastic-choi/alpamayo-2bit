#!/bin/bash
# README 그림에 필요한데 다른 스크립트가 재지 않는 값. 다시 실행하면 이어서 돈다. prune_heal.sh 가 맨 처음에 부른다.
#   압축한 새 조합 (healing 전과 후): 6.5 GiB 한도의 용량, 시간별 메모리, 단계별 시간 -> results/compact_mix/*.json
#   100장면: AWQ 를 쓴 expert 2-bit, 39장면에서 멈춘 AWQ 없는 vision 2-bit, 다른 seed 의 원본 (우연으로 생기는 차이),
#             diffusion 10 -> 5 단계 (combo_lora 와 비교)
cd "$(dirname "$0")/.."
. /mnt/srv/home/dlpc.4200/a2e/env.sh
PY=$A/lowbits/venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PYTHONPATH
P=$A/packs/av2; OUT=results/low_bits; R=results/compact_mix; D=compact/mix; N=compact/mix_nolora
AWQ=$(cat runs/awq/use.txt 2>/dev/null); LORA=runs/combo/lora_step279.safetensors
mkdir -p $R $N
nvcc -O3 --use_fast_math -arch=sm_86 -shared -Xcompiler -fPIC kernel/gemv_lowbit.cu -o kernel/gemv_lowbit.so || exit 1
[ -f $D/compact.json ] || { $PY -u -m a2b.compact save --model $M --low "$(cat runs/combo/spec.txt)" $AWQ --lora $LORA --out $D; rc=$?; echo "$(date) EXTRA save rc=$rc"; }
if [ -f $D/compact.json ]; then
  for f in $D/*; do case $f in */lora.safetensors|*/compact.json) ;; *) ln -sfn ../../$f $N/ ;; esac; done
  sed 's/"lora": true/"lora": false/' $D/compact.json > $N/compact.json
  for v in mix mix_nolora; do
    [ -f $R/$v.json ] && continue
    $PY -u -m a2b.compact demo --dir compact/$v --packs $P --n 10 --cap-gib 6.5 --report $R/$v.json; rc=$?; echo "$(date) EXTRA demo $v rc=$rc"
  done
fi
run() {
  n=$1; shift
  for try in 1 2 3; do
    $PY -u -m a2b.evaluate run --model $M --packs $P --out $OUT/$n.jsonl "$@" >> $OUT/$n.log 2>&1; rc=$?
    echo "$(date) EXTRA $n rc=$rc"
    [ $rc = 0 ] && break
  done
}
MIX=(--cond w2 --low "$(cat runs/combo/spec.txt)" $AWQ --lora $LORA)
# 정수 계산 (2/4-bit weight x INT8 입력) 이 정확도를 지키는지. 비전은 따로 본다
run combo_lora_a8 "${MIX[@]}" --a8 mlp,kv,qo,lm_head,expert
run combo_lora_a8_vision "${MIX[@]}" --a8 mlp,kv,qo,lm_head,expert,vision
run w2_expert2_awq --cond w2 --low expert:2 $AWQ
run w2_vision2 --cond w2 --low vision:2
run bf16_seed1 --cond bf16 --seed 1 --tag seed1
run combo_lora_steps5 "${MIX[@]}" --steps 5
echo "$(date) EXTRA DONE"
