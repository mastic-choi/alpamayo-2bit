#!/usr/bin/env bash
# DLPC 서버에 Alpamayo 1.5 환경 준비. GPU를 쓰지 않는다. nice/ionice로 낮춘다.
# a2b 는 패키징하지 않는다: 실행할 때 PYTHONPATH=<이 repo 루트> 를 준다.
#   예) PYTHONPATH=$REPO $P/alpamayo1.5/.venv/bin/python -m a2b.evaluate run ...
set -euo pipefail
P=/mnt/srv/home/dlpc.4200/a2e
export UV_CACHE_DIR=$P/.uv_cache UV_PYTHON_INSTALL_DIR=$P/.uv_python UV_LINK_MODE=copy
export UV_PROJECT_ENVIRONMENT=$P/alpamayo1.5/.venv
export HF_ENDPOINT=https://huggingface.co HF_TOKEN_PATH=$HOME/.hf_token HF_HOME=$P/hf_home HF_HUB_DISABLE_TELEMETRY=1
unset VIRTUAL_ENV
export UV_NO_CONFIG=1
LOW="nice -n 19 ionice -c3"
COMMIT=36aeb4c5938cbc2eb2aed33b22434773da4ab639
REV=b12f967150b28ca76775aadc89a6dcc3140041bc
echo "[1/3] clone $(date +%T)"
if [ ! -d $P/alpamayo1.5 ]; then
  $LOW git clone https://github.com/NVlabs/alpamayo1.5 $P/alpamayo1.5
  git -C $P/alpamayo1.5 checkout $COMMIT
fi
echo "[2/3] uv sync $(date +%T)"
cd $P/alpamayo1.5
# flash-attn 은 빌드가 무거워 설치하지 않는다 (attn_implementation=sdpa).
$LOW uv sync --locked --no-install-package flash-attn
$UV_PROJECT_ENVIRONMENT/bin/python -c 'import torch, transformers; print("torch", torch.__version__, "cuda", torch.version.cuda, "| transformers", transformers.__version__)'
echo "[3/3] model download $(date +%T)"
$LOW $UV_PROJECT_ENVIRONMENT/bin/hf download nvidia/Alpamayo-1.5-10B --revision $REV --local-dir $P/models/Alpamayo-1.5-10B
echo "DONE $(date +%T)"
