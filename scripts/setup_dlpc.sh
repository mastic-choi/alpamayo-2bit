#!/usr/bin/env bash
# DLPC 서버 준비 (2026-12-20 실행, 23:52 -> 23:59). GPU를 쓰지 않는다.
# UROP 평가와 CPU를 나눠 쓰므로 nice/ionice로 낮춘다.
# 서버 위치: /mnt/srv/home/dlpc.4200/a2e/setup_a.sh
set -euo pipefail
P=/mnt/srv/home/dlpc.4200/a2e
export UV_CACHE_DIR=$P/.uv_cache UV_PYTHON_INSTALL_DIR=$P/.uv_python UV_LINK_MODE=copy
export UV_PROJECT_ENVIRONMENT=$P/alpamayo2-edge/.venv
# HF_HOME 을 SHARED 가 아닌 개인 폴더로 둔다 (gated 데이터와 token 이 남에게 보이지 않게).
export HF_ENDPOINT=https://huggingface.co HF_TOKEN_PATH=$HOME/.hf_token HF_HOME=$P/hf_home HF_HUB_DISABLE_TELEMETRY=1
unset VIRTUAL_ENV
# 서버 전역 uv 설정(학교 pypi proxy)이 uv.lock의 pypi.org registry와 달라 --locked 가 실패한다.
# lock 의 hash 로 검증하므로 pypi.org 를 쓴다.
export UV_NO_CONFIG=1
LOW="nice -n 19 ionice -c3"
# alpamayo2-edge commit 02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e
cd $P/alpamayo2-edge
echo "[1/4] uv sync $(date +%T)"
$LOW uv sync --locked --extra notebook --dev
$UV_PROJECT_ENVIRONMENT/bin/python -c 'import torch, transformers; print("torch", torch.__version__, "cuda", torch.version.cuda, "| transformers", transformers.__version__)'
HF=$UV_PROJECT_ENVIRONMENT/bin/hf
echo "[2/4] model download $(date +%T)"
# suryatmodulus/Alpamayo2-Edge 는 nvidia/Alpamayo2-Edge main(b92b6aa) 과 파일 hash 가 모두 같다 (2026-12-20 확인).
$LOW $HF download suryatmodulus/Alpamayo2-Edge --revision ff1cd9da4a155f03d99959f98b67ef62a5ce0de9 --local-dir $P/models/Alpamayo2-Edge
echo "[3/4] sha256 $(date +%T)"
cd $P/models/Alpamayo2-Edge
$LOW sha256sum -c - <<SUMS
d13c1a427218baf7b7d365098c0f5496c0e5e6a6bf662836b8eebbe7eb7cfe7f  00000.safetensors
cfe424a7320ce729cd927b5ceaab4323a62443b50f461a2f5c0dd0b10634e0b5  00001.safetensors
SUMS
echo "[4/4] dataset metadata $(date +%T)"
$LOW $HF download nvidia/PhysicalAI-Autonomous-Vehicles --repo-type dataset --include 'splits/*' --include 'clip_index.parquet' --include 'features.csv' --include 'navigation/navigation.parquet' --local-dir $P/data/pai_av_meta
ls -la $P/data/pai_av_meta $P/data/pai_av_meta/splits
echo "DONE $(date +%T)"
