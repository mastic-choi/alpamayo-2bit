#!/bin/bash
# AWQ 배율을 학습 데이터로 계산하고, 전체 2-bit 의 minADE 가 AWQ 없는 것보다 좋아질 때만 쓰기로 한다 (runs/awq/use.txt).
# 쓰기로 하면 조합 선택에 필요한 부분별 2-bit 평가까지 한다. 다시 실행하면 이어서 돈다.   bash scripts/awq.sh
cd "$(dirname "$0")/.."
. /mnt/srv/home/dlpc.4200/a2e/env.sh
PY=$A/lowbits/venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PYTHONPATH
RUN=runs/awq; OUT=results/low_bits; S=$RUN/scales.safetensors
mkdir -p $RUN
[ -f $S ] || { $PY -u -m a2b.awq --model $M --packs $A/packs/av2_train --out $S > $RUN/fit.log 2>&1; rc=$?; echo "$(date) AWQ fit rc=$rc"; grep PART $RUN/fit.log; }
[ -f $S ] || exit 1
run() {
  n=$1; shift
  for try in 1 2 3; do
    echo "$(date) $n try $try"
    $PY -u -m a2b.evaluate run --model $M --packs $A/packs/av2 --cond w2 --awq $S --out $OUT/$n.jsonl "$@" >> $OUT/$n.log 2>&1; rc=$?
    echo "$(date) $n rc=$rc"
    [ $rc = 0 ] && break
  done
}
if [ ! -f $RUN/use.txt ]; then
  T=$RUN/smoke; rm -rf $T  # 밤 학습 전에 AWQ 로 1 step 이 도는지 본다
  $PY -u -m a2b.train train --model $M --packs $A/packs/av2_train --cot $A/runs/w2_av2/cot.jsonl --config w2 --low "kv,qo:2;vision:2;lm_head:2;embed:2;expert:2" --awq $S --accum 2 --max-steps 1 --out $T > $RUN/smoke.log 2>&1; rc=$?
  echo "$(date) AWQ train smoke rc=$rc"; rm -rf $T
  [ $rc = 0 ] || exit 1
  run w2_all2_awq --low expert,kv,qo,lm_head,embed,vision:2
  $PY - > $RUN/use.tmp <<P || exit 1
import sys
from a2b.choose import load
a, b = load("$OUT/w2_all2_awq.jsonl"), load("$OUT/w2_all2.jsonl")
assert a.keys() == b.keys() and len(a) >= 100, (len(a), len(b))
d = sum(a[k] - b[k] for k in b) / len(b)
print(f"all 2-bit: AWQ minus no AWQ {d:+.3f} m", file=sys.stderr)
print("--awq $S" if d < 0 else "", end="")
P
  mv $RUN/use.tmp $RUN/use.txt
fi
echo "$(date) AWQ use: '$(cat $RUN/use.txt)'"
[ -s $RUN/use.txt ] || exit
run w2_awq
run w2_attn2_awq --low kv,qo:2
run w2_vision2_awq --low vision:2
run w2_embhead2_awq --low embed,lm_head:2
