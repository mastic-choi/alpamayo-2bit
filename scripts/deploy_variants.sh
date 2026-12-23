#!/bin/bash
# DLPC 4200: nll, packed files, demo16, trajectory check and run for deploy_mixed / deploy_int8.
# Waits for GPU_FREE2 and no GPU process; always creates E_GPU_DONE (not GPU_RELEASE2: the next worker releases the GPU),
# and stops starting steps ~115 min after GPU_FREE2. Steps that already exited 0 are skipped, so the script can be restarted.
. /mnt/srv/home/dlpc.4200/a2e/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $A
L=$A/runs/w2/lora_step300.safetensors; P=$A/packs/eval; C=$A/results/cot_eval.jsonl; LOG=$A/logs
release() { date '+%F %T' > $A/E_GPU_DONE; echo "done $(date +%T)" >> $LOG/deploy.log; }
trap release EXIT
until [ -f $A/GPU_FREE2 ] && [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 20; done
while pgrep -f 'a2b.evaluate|scripts/save_packed' > /dev/null; do sleep 10; done  # a step of an earlier driver may still run
T0=$(date -d "$(cat $A/GPU_FREE2)" +%s); echo "start $(date '+%F %T') free2=$(cat $A/GPU_FREE2)" >> $LOG/deploy.log
left() { echo $(( 6900 - ($(date +%s) - T0) )); }
step() { n=$1; shift; [ -n "$OUT" ] && [ -e "$OUT" ] && return; grep -q "^$n exit 0" $LOG/deploy.log && return; r=$(left); [ $r -gt 120 ] || { echo "skip $n (no time)" >> $LOG/deploy.log; return; }
  timeout $r "$@" > $LOG/dep_$n.log 2>&1; echo "$n exit $? $(date +%T)" >> $LOG/deploy.log; }
cd $A/alpamayo-2bit
for V in deploy_mixed deploy_int8; do
  step nll_$V $PY -m a2b.evaluate nll --model $M --packs $P --cond $V --lora $L --cot $C --out $A/results/nll_${V}_lora.jsonl
done
for V in deploy_mixed deploy_int8; do
  mkdir -p $A/packed/$V
  step pack_$V $PY scripts/save_packed.py $M $V $A/packed/$V/model.safetensors
done
mkdir -p $A/results/deploy
for V in deploy_mixed deploy_int8; do for G in 16 12; do
  OUT=$A/results/deploy/demo16_${V}_$G.json step demo_${V}_$G $PY -m a2b.evaluate demo16 --model $M --packed $A/packed/$V/model.safetensors --lora $L --packs $P --cond $V --cap-gib $G --report $A/results/deploy/demo16_${V}_$G.json
done; done
for I in none expert kv deploy_int8; do
  step traj_$I $PY -m a2b.evaluate trajcheck --model $M --packs $P --lora $L --cot $C --int8 $I --n 20 --out $A/results/deploy/trajcheck_$I.npz
done
for V in deploy_mixed deploy_int8; do
  step run_$V $PY -m a2b.evaluate run --model $M --packs $P --cond $V --lora $L --n-cand 6 --out $A/results/${V}_lora.jsonl
done
