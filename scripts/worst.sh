#!/bin/bash
# 원본보다 가장 나빠진 장면 4개씩을 그린다 -> results/worst/**/*.png, *.mp4
# bash scripts/worst.sh                    healing 전 4-bit 혼합과 전체 2-bit
# bash scripts/worst.sh mix|prune50|all2   healing 후: 전에 뽑은 장면 + 새 최악 장면, 원본/전/후 비교 (healing 뒤에 자동 실행)
cd "$(dirname "$0")/.."
. /mnt/srv/home/dlpc.4200/a2e/env.sh
PY=$A/lowbits/venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PYTHONPATH
R=results/low_bits; W=results/worst; ALL=expert,kv,qo,lm_head,embed,vision
pick() { $PY -m a2b.worst pick --base $R/bf16.jsonl --out $W/scenes.json "$@" || { echo "$(date) WORST pick failed"; exit 1; }; }
t() { n=$1; shift; [ -f $W/$n.npz ] && return; $PY -u -m a2b.evaluate traj --model $M --packs $A/packs/av2 --scenes $W/scenes.json --out $W/$n.npz "$@" > $W/$n.log 2>&1; rc=$?; echo "$(date) traj $n rc=$rc"; }
draw() { for c in draw video; do $PY -m a2b.worst $c --scenes $W/scenes.json --data $A/data/av2 --out $W --traj "$@"; rc=$?; echo "$(date) WORST $c $W rc=$rc"; done; }
if [ -z "$1" ]; then
  pick --runs $R/w2_all4.jsonl $R/w2_all2.jsonl
  t bf16 --cond bf16
  t all4 --cond w2 --low $ALL:4
  t all2 --cond w2 --low $ALL:2
  draw "original=$W/bf16.npz" "4-bit mixed=$W/all4.npz" "all 2-bit=$W/all2.npz"
  exit
fi
AWQ=$(cat runs/awq/use.txt 2>/dev/null)  # "--awq 파일" 또는 빈 값 (scripts/awq.sh)
OLD=$W/scenes.why.json; W=$W/healed_$1
LOW=$(cat runs/combo/spec.txt 2>/dev/null); LORA=$(ls -v runs/combo/lora_step*.safetensors 2>/dev/null | tail -1)
case $1 in
  mix) pick --old $OLD --old-run w2_all4 --runs $R/combo_lora.jsonl
    t before --cond w2 --low "$LOW" $AWQ
    t after --cond w2 --low "$LOW" $AWQ --lora $LORA ;;
  prune50) P="--prune $(cat runs/combo_prune/mode.txt)" || exit 1
    pick --old $OLD --old-run w2_all4 --runs $R/combo_prune50_lora.jsonl
    t before --cond w2 --low "$LOW" $AWQ --lora $LORA $P
    t after --cond w2 --low "$LOW" $AWQ --lora runs/combo_prune/lora_step279.safetensors $P ;;
  all2) pick --old $OLD --old-run w2_all2 --runs $R/compact_all2.jsonl
    t before --cond w2 --low $ALL:2 $AWQ
    t after --cond w2 --compact compact/all2 ;;
  *) echo "unknown: $1"; exit 1 ;;
esac
t bf16 --cond bf16
draw "original=$W/bf16.npz" "after healing=$W/after.npz" "before healing=$W/before.npz"  # 순서가 색을 정한다: 파랑, 초록, 빨강
if [ "$1" = mix ]; then  # 무작위 30장면에서 경로가 한쪽으로 치우치는지 잰다
  W=results/worst/bias; mkdir -p $W
  $PY -c "import json, random; k = sorted({f\"{r['clip_id']}_{r['t0_us']}\" for r in map(json.loads, open('$R/bf16.jsonl'))}); json.dump(random.Random(0).sample(k, 30), open('$W/scenes.json', 'w'))"
  t bf16 --cond bf16
  t before --cond w2 --low "$LOW" $AWQ
  t after --cond w2 --low "$LOW" $AWQ --lora $LORA
  # AWQ 없이 한 부분씩 2-bit: 어느 부분이 경로를 미는지
  t mlp --cond w2
  t attn --cond w2 --low kv,qo:2
  t vision --cond w2 --low vision:2
  t embhead --cond w2 --low embed,lm_head:2
  t all2_noawq --cond w2 --low $ALL:2
  T=; for n in bf16 before after mlp attn vision embhead all2_noawq; do [ -f $W/$n.npz ] && T="$T $n=$W/$n.npz"; done
  $PY -m a2b.worst bias --traj $T | tee $W/bias.txt
fi
