# Jetson Orin NX 8GB에서 압축 모델 돌리기

**이 순서는 아직 보드에서 확인하지 않았습니다.** RTX A5000(24GB)에서 PyTorch 메모리를 6.5 GiB로 제한해 돌린 것까지만 확인했습니다. 막히면 어느 단계에서 어떤 메시지가 나왔는지 알려 주세요.

A5000 결과: 최대 5.34 GiB, 프로세스 전체 5.80 GiB, 요청당 2.31초. Orin은 이보다 훨씬 느릴 것으로 예상합니다.

## 1. 보드 준비

JetPack 7.2(Ubuntu 24.04, Python 3.12, CUDA 13.2)를 기준으로 합니다. 메모리를 CPU와 GPU가 나눠 쓰므로 화면을 끄고 시작합니다.

```bash
cat /etc/nv_tegra_release; free -m
sudo systemctl set-default multi-user.target && sudo reboot   # 끝나면 graphical.target 으로 되돌린다
export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH
nvcc --version
```

## 2. 설치

모델 코드는 torch 2.8.0을 요구하지만 Orin용 wheel은 버전이 다릅니다. 그래서 의존성을 직접 설치합니다.

```bash
python3.12 -m venv v && . v/bin/activate
pip install torch torchvision --extra-index-url https://download.pytorch.org/whl/cu132
python -c "import torch; print(torch.__version__, torch.cuda.get_arch_list()); print(torch.ones(2, device='cuda') * 2)"   # sm_87 이 있어야 한다
pip install accelerate==1.12.0 transformers==4.57.1 av einops hydra-core hydra-colorlog pandas pillow scipy==1.16.3 safetensors
git clone https://github.com/NVlabs/alpamayo1.5 && git -C alpamayo1.5 checkout 36aeb4c5938cbc2eb2aed33b22434773da4ab639
git clone -b low-bits https://github.com/mastic-choi/alpamayo-2bit && cd alpamayo-2bit
export PYTHONPATH=$PWD:$PWD/../alpamayo1.5/src
nvcc -O3 --use_fast_math -arch=sm_87 -shared -Xcompiler -fPIC kernel/gemv_lowbit.cu -o kernel/gemv_lowbit.so
python -c "from a2b.latency import _check; _check()"   # "kernel check ok"
```

`_check`가 실패하면 모델을 돌리지 말고 멈춥니다. 커널 계산이 틀렸다는 뜻입니다.

## 3. 모델과 장면

```bash
hf download mastic-choi/Alpamayo-1.5-10B-2bit-4bit-mixed --include "packed/*" --local-dir mix
```

장면 파일(`*.safetensors`, 1개 약 35 MB)은 따로 받아 `packs/`에 넣습니다. Argoverse 2 영상이 들어 있어 공개로 올리지 않습니다.

## 4. 측정

다른 터미널에서 `sudo tegrastats --interval 500 | tee tegrastats.log`를 켜 두고, 실행 전에 `sudo nvpmodel -q`로 전력 모드를 적습니다.

```bash
sudo jetson_clocks
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
python -m a2b.compact demo --dir mix/packed --packs packs --n 1 --cap-gib 6.5 --int8 llm --report orin.json
```

메모리가 조금 부족하면 전체 2-bit 모델 `mastic-choi/Alpamayo-1.5-10B-2bit`를 같은 방법으로 받아 씁니다(A5000에서 최대 5.24 GiB, 1.913 m, 2.31초). 그래도 부족하면 `--prune random`을 붙입니다. 이미지 토큰의 50%만 씁니다(A5000에서 2.31초 → 1.93초, 최대 5.34 → 5.04 GiB). 평균 오차는 1.917 → 2.005 m로 늘었고, 100장면으로는 우연과 구분되지 않습니다.

돌려줄 것: `orin.json`, `tegrastats.log`, 전력 모드, JetPack 버전. `orin.json`의 `latency_ms`가 단계별 시간이고, 보드에 `nvidia-smi`가 없으면 `process_gib`는 비어 있습니다.
