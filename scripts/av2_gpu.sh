#!/bin/bash
# DLPC 4200: Argoverse 2 evaluation (run x4, scene pick, traj of the picked scenes, optional teacher CoT + nll).
# Waits for E_GPU_DONE and no GPU process (gives up after 45 min), stops starting steps at 17:25 KST, and always
# creates F_GPU_DONE (another worker releases the GPU after it). Finished steps are skipped, so the script can be restarted.
. /mnt/srv/home/dlpc.4200/a2e/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
cd $A/av2code; export PYTHONPATH=$PWD
L=$A/runs/w2/lora_step300.safetensors; P=$A/packs/av2; R=$A/results/av2; LOG=$A/logs; mkdir -p $R/traj
END=$(date -d '17:25' +%s)
release() { pkill -P $$ 2>/dev/null; date '+%F %T' > $A/F_GPU_DONE; echo "release2 $(date +%T)" >> $LOG/av2.log; }
trap release EXIT
W0=$(date +%s)
until [ -f $A/E_GPU_DONE ] && [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do
  [ $(( $(date +%s) - W0 )) -gt 2700 ] && { echo "gate not open after 45 min" >> $LOG/av2.log; exit 1; }; sleep 20; done
echo "gpu start $(date '+%F %T')" >> $LOG/av2.log
step() { n=$1; shift; grep -q "^$n exit 0" $LOG/av2.log && return; r=$(( END - $(date +%s) )); [ $r -gt 120 ] || { echo "skip $n (no time)" >> $LOG/av2.log; return; }
  timeout $r "$@" > $LOG/av2_$n.log 2>&1; echo "$n exit $? $(date +%T)" >> $LOG/av2.log; }
step run_bf16 $PY -m a2b.evaluate run --model $M --packs $P --cond bf16 --out $R/bf16.jsonl
step run_w2 $PY -m a2b.evaluate run --model $M --packs $P --cond w2 --out $R/w2.jsonl
step run_w2_lora $PY -m a2b.evaluate run --model $M --packs $P --cond w2 --lora $L --out $R/w2_lora.jsonl
step pick $PY -m a2b.av2_scenes pick --packs $P --res $R
for c in bf16 w2 w2_lora; do
  case $c in bf16) X="--cond bf16";; w2) X="--cond w2";; w2_lora) X="--cond w2 --lora $L";; esac
  step traj_$c $PY -m a2b.evaluate traj --model $M --packs $P $X --scenes $R/traj/scenes.json --out $R/traj/$c
done
step run_int8 $PY -m a2b.evaluate run --model $M --packs $P --cond deploy_int8 --lora $L --out $R/deploy_int8_lora.jsonl
step gen_cot $PY -m a2b.train gen-cot --model $M --packs $P --out $R/cot_av2.jsonl
for c in bf16 w2 w2_lora; do
  case $c in bf16) X="--cond bf16";; w2) X="--cond w2";; w2_lora) X="--cond w2 --lora $L";; esac
  step nll_$c $PY -m a2b.evaluate nll --model $M --packs $P $X --cot $R/cot_av2.jsonl --out $R/nll_$c.jsonl
done
