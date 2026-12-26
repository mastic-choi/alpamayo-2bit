#!/bin/bash
# 예측 경로가 한쪽으로 치우치는지, 왜 그런지 잰다: 무작위 30장면, 후보 2개 -> results/worst/bias/bias.txt. 다시 실행하면 이어서 돈다.
# 장면을 좌우로 뒤집어도 같은 쪽으로 가면 모델의 버릇, 반대쪽으로 가면 장면 때문이다.
cd "$(dirname "$0")/.."
. /mnt/srv/home/dlpc.4200/a2e/env.sh
PY=$A/lowbits/venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PYTHONPATH
W=results/worst/bias; ALL=expert,kv,qo,lm_head,embed,vision; mkdir -p $W
LOW=$(cat runs/combo/spec.txt); AWQ=$(cat runs/awq/use.txt 2>/dev/null); LORA=runs/combo/lora_step279.safetensors
$PY -c "import json, random; k = sorted({f\"{r['clip_id']}_{r['t0_us']}\" for r in map(json.loads, open('results/low_bits/bf16.jsonl'))}); json.dump(random.Random(0).sample(k, 30), open('$W/scenes.json', 'w'))"
t() {  # MIRROR= 이면 원래 장면만 (같은 난수를 쓴 원본과의 차이로 본다)
  n=$1; shift
  [ -f $W/$n${MIRROR:+_mirror}.npz ] && return
  $PY -u -m a2b.evaluate traj --model $M --packs $A/packs/av2 --scenes $W/scenes.json --n-cand 2 ${MIRROR:+--mirror} --out $W/$n.npz "$@" > $W/$n.log 2>&1; rc=$?; echo "$(date) BIAS $n rc=$rc"
  T=; for k in bf16 all2_noawq all2_awq attn attn_awq vision embhead expert mlp mlp_healed w2_awq_healed before after; do [ -f $W/$k.npz ] && T="$T $k=$W/$k.npz"; done
  $PY -m a2b.worst bias --traj $T > $W/bias.txt; grep "^$n:" -A1 $W/bias.txt
}
MIRROR=1
t bf16 --cond bf16
t all2_noawq --cond w2 --low $ALL:2
t after --cond w2 --low "$LOW" $AWQ --lora $LORA
MIRROR=  # AWQ 없이 한 부분씩 2-bit: 어느 부분이 경로를 미는지
MIRROR=1
t attn --cond w2 --low kv,qo:2
MIRROR=
t mlp --cond w2
t vision --cond w2 --low vision:2
# AWQ 가 치우침을 없애는지: 위의 attn, all2_noawq 와 AWQ 만 다르다
# (출력의 일정한 밀림 dW·E[x] 를 bias 로 빼는 방법은 효과가 없었다: 전체 2-bit 에서 +1.19 m -> +2.04 m)
MIRROR=1
t attn_awq --cond w2 --low kv,qo:2 $AWQ
t all2_awq --cond w2 --low $ALL:2 $AWQ
MIRROR=
t embhead --cond w2 --low embed,lm_head:2
t expert --cond w2 --low expert:2
MIRROR=1
t mlp_healed --cond w2 --lora $A/runs/w2_av2/lora_step279.safetensors
t before --cond w2 --low "$LOW" $AWQ
[ -f runs/w2_awq/lora_step279.safetensors ] && t w2_awq_healed --cond w2 $AWQ --lora runs/w2_awq/lora_step279.safetensors
echo "$(date) BIAS DONE"
