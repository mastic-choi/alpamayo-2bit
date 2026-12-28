#!/bin/bash
# healing 한 전체 2-bit 가 새 조합(combo_lora)보다 평균 0.1 m 넘게 나쁘지 않으면, 정수 계산으로 6.5 GiB 시험과 100장면 평가를 한다.
# bash scripts/all2_int8.sh [기다릴 pid]   다시 실행하면 이어서 돈다.
while [ -n "$1" ] && kill -0 "$1" 2>/dev/null; do sleep 30; done
cd "$(dirname "$0")/.."
. /mnt/srv/home/dlpc.4200/a2e/env.sh
PY=$A/lowbits/venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PYTHONPATH
D=compact/all2; R=results/compact_all2; OUT=results/low_bits
$PY - <<P
import sys
from a2b.choose import LIMIT, load
a, b = load("$OUT/compact_all2.jsonl"), load("$OUT/combo_lora.jsonl")
assert a.keys() == b.keys() and len(a) >= 100, (len(a), len(b))
d = sum(a[k] - b[k] for k in b) / len(b)
print(f"all 2-bit healed minus new mix healed {d:+.3f} m (limit +{LIMIT})")
sys.exit(3 if d > LIMIT else 0)
P
rc=$?; echo "$(date) ALL2 INT8 gate rc=$rc (0 run, 3 too bad, else error)"
[ $rc = 0 ] || exit $rc
$PY -u -m a2b.compact demo --dir $D --packs $A/packs/av2 --n 10 --cap-gib 6.5 --int8 llm --report $R/full_int8.json; rc=$?; echo "$(date) ALL2 INT8 demo rc=$rc"
for try in 1 2 3; do
  $PY -u -m a2b.evaluate run --model $M --packs $A/packs/av2 --cond w2 --compact $D --a8 mlp,kv,qo,lm_head --tag all2_packed --out $OUT/compact_all2_int8.jsonl >> $R/eval_int8.log 2>&1; rc=$?
  echo "$(date) ALL2 INT8 eval rc=$rc"
  [ $rc = 0 ] && break
done
$PY -m a2b.evaluate summary $OUT/*.jsonl > $OUT/summary.md
echo "$(date) ALL2 INT8 DONE"
exit $rc
