#!/bin/bash
# 우측 치우침 보정(a2b/shift.py)을 넣고 healing 을 처음부터 다시 한다: MLP 2-bit(AWQ 없음), 그다음 새 조합(AWQ).
# bias.sh 에서 보정이 치우침을 절반 넘게 줄였을 때만 한다. 다시 실행하면 이어서 돈다.
cd "$(dirname "$0")/.."
. /mnt/srv/home/dlpc.4200/a2e/env.sh
PY=$A/lowbits/venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PYTHONPATH
W=results/worst/bias; OUT=results/low_bits; mkdir -p runs/shift
LOW=$(cat runs/combo/spec.txt); AWQ=$(cat runs/awq/use.txt 2>/dev/null)
$PY - <<P || { echo "$(date) FIX not used"; exit 1; }
import sys
import numpy as np
from a2b.worst import model_lean
a, b = model_lean("$W/all2_noawq.npz"), model_lean("$W/all2_shift.npz")
print(f"lean of the model at 3 s: {a:+.2f} m -> {b:+.2f} m with the correction")
sys.exit(0 if abs(b) < 0.5 * abs(a) else 1)
P
means() { [ -f $1 ] || { $PY -u -m a2b.shift --model $M --packs $A/packs/av2_train --out "$@" > $1.log 2>&1; rc=$?; echo "$(date) FIX means $1 rc=$rc"; }; }
means runs/shift/plain.safetensors
means runs/shift/awq.safetensors $AWQ --low "$LOW"
go() {  # 이름, 보정 파일, 양자화 옵션...
  n=$1; S=$2; shift 2; RUN=runs/$n; mkdir -p $RUN
  for try in 1 2; do
    [ -f $RUN/lora_step279.safetensors ] && break
    R=; [ -f $RUN/state.pt ] && R=--resume
    $PY -u -m a2b.train train --model $M --packs $A/packs/av2_train --cot $A/runs/w2_av2/cot.jsonl --config w2 "$@" --shift $S --out $RUN $R >> $RUN/train.log 2>&1; rc=$?
    echo "$(date) FIX train $n rc=$rc"
  done
  L=$RUN/lora_step279.safetensors; [ -f $L ] || return
  for try in 1 2 3; do
    $PY -u -m a2b.evaluate run --model $M --packs $A/packs/av2 --cond w2 "$@" --shift $S --lora $L --out $OUT/$n.jsonl >> $OUT/$n.log 2>&1; rc=$?
    echo "$(date) FIX eval $n rc=$rc"
    [ $rc = 0 ] && break
  done
  $PY -u -m a2b.evaluate traj --model $M --packs $A/packs/av2 --scenes $W/scenes.json --n-cand 2 --mirror --cond w2 "$@" --shift $S --lora $L --out $W/$n.npz > $W/$n.log 2>&1; rc=$?
  echo "$(date) FIX bias $n rc=$rc"
  T=; for k in bf16 all2_noawq all2_shift mlp mlp_healed before after combo_fix w2_fix; do [ -f $W/$k.npz ] && T="$T $k=$W/$k.npz"; done
  $PY -m a2b.worst bias --traj $T | tee $W/fix.txt
}
go w2_fix runs/shift/plain.safetensors
go combo_fix runs/shift/awq.safetensors --low "$LOW" $AWQ
bash scripts/worst.sh fix
echo "$(date) FIX DONE"
