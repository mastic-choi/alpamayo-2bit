#!/bin/bash
# healing 전 4-bit 혼합과 전체 2-bit 가 원본보다 가장 나빠진 장면 4개씩을 그린다 -> results/worst/*.png
cd "$(dirname "$0")/.."
. /mnt/srv/home/dlpc.4200/a2e/env.sh
PY=$A/lowbits/venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PYTHONPATH
R=results/low_bits; W=results/worst; ALL=expert,kv,qo,lm_head,embed,vision
$PY -m a2b.worst pick --base $R/bf16.jsonl --runs $R/w2_all4.jsonl $R/w2_all2.jsonl --out $W/scenes.json || exit 1
t() { n=$1; shift; [ -f $W/$n.npz ] && return; $PY -u -m a2b.evaluate traj --model $M --packs $A/packs/av2 --scenes $W/scenes.json --out $W/$n.npz "$@" > $W/$n.log 2>&1; rc=$?; echo "$(date) traj $n rc=$rc"; }
t bf16 --cond bf16
t all4 --cond w2 --low $ALL:4
t all2 --cond w2 --low $ALL:2
$PY -m a2b.worst draw --scenes $W/scenes.json --traj "original=$W/bf16.npz" "4-bit mixed=$W/all4.npz" "all 2-bit=$W/all2.npz" --data $A/data/av2 --out $W; rc=$?
echo "$(date) WORST rc=$rc"
