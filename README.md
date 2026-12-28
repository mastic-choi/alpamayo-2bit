<div align="center">

# Alpamayo 1.5 2-bit

**NVIDIA Alpamayo 1.5(10B) 주행 VLA를 weight 20.6 GiB에서 4.3 GiB로 줄여 Jetson Orin 8GB에 올리기**

[원본 모델](https://huggingface.co/nvidia/Alpamayo-1.5-10B) · [권장 모델 `2bit`](https://huggingface.co/mastic-choi/Alpamayo-1.5-10B-2bit) · [이전 모델 `W2-INT8`](https://huggingface.co/mastic-choi/Alpamayo-1.5-10B-W2-INT8) · [Orin 실행 순서](docs/ORIN_RUN.md)

</div>

## Introduction
[NVIDIA Alpamayo 1.5](https://huggingface.co/nvidia/Alpamayo-1.5-10B)는 카메라 4대의 영상과 ego 이력을 받아 추론 텍스트(CoT)와 6.4초 미래 궤적을 내는 10B 주행 VLA입니다. BF16 weight만 20.6 GiB라서 공식 최소 사양이 24GB GPU입니다. 이 저장소는 이 모델을 **Jetson Orin 8GB**에 들어갈 크기로 줄입니다.

- **2-bit weight**: 언어 모델, 임베딩, action expert, vision encoder가 모두 2-bit입니다(언어 모델의 MLP down만 4-bit). LoRA까지 **4.27 GiB**입니다. vision만 4-bit로 둔 4.36 GiB 모델(아래 표의 '새 조합')도 함께 공개합니다.
- **AWQ**: 채널마다 크기를 맞춘 뒤 2-bit로 반올림합니다. attention을 그냥 2-bit로 만들면 경로가 오른쪽으로 치우치는데, AWQ가 이를 없앱니다.
- **Healing**: 원본의 K/V와 CoT 분포를 따라가도록 LoRA(r=32)만 학습합니다. 정답 궤적은 쓰지 않습니다.
- **정수 계산**: 언어 모델은 2/4-bit weight와 INT8 입력을 CUDA 커널에서 바로 곱합니다. BF16으로 풀어서 계산할 때보다 요청 하나가 2.87초에서 2.31초로 빨라졌습니다.

**현재 상태**: RTX A5000에서 메모리를 6.5 GiB로 제한해 돌린 것까지 확인했습니다. **Orin 8GB 보드에서는 아직 재지 않았고**, 실시간 주행은 어려울 것으로 봅니다.

## Results

### Size and accuracy
<img src="figures/size_accuracy.png" width="100%">

공개 데이터 [Argoverse 2](https://www.argoverse.org/av2.html) val 100장면, 후보 6개, diffusion 10단계의 6.4초 minADE입니다. 낮을수록 좋습니다.

| 모델 | weight | 6.4초 minADE | 원본과의 차이 [95% CI] |
|---|---:|---:|---:|
| 원본 (BF16) | 20.6 GiB | 1.934 m | |
| 원본, 다른 난수 시드 | 20.6 GiB | 1.820 m | −0.113 [−0.323, +0.090] |
| `w2` (MLP만 2-bit) | 12.7 GiB | 1.866 m | −0.067 [−0.295, +0.150] |
| 새 조합, healing 전 | 4.25 GiB | 1.925 m | −0.008 [−0.263, +0.231] |
| 새 조합, healing 후 | 4.36 GiB | 1.864 m | −0.070 [−0.287, +0.137] |
| 위 모델을 실제 저장 형식 + 정수 계산으로 | 4.36 GiB | 1.917 m | −0.017 [−0.244, +0.218] |
| 전체 2-bit, AWQ 없음 | 4.16 GiB | 2.977 m | +1.044 [+0.645, +1.463] |
| 전체 2-bit, AWQ | 4.16 GiB | 1.966 m | +0.032 [−0.321, +0.408] |
| **전체 2-bit, AWQ + healing (권장)** | **4.27 GiB** | **1.860 m** | **−0.074 [−0.292, +0.136]** |
| **위 모델을 정수 계산으로** | **4.27 GiB** | **1.913 m** | **−0.021 [−0.248, +0.196]** |

- 원본도 난수 시드만 바꾸면 0.11 m 달라집니다. 그래서 0.1 m 안팎의 차이로는 순서를 가릴 수 없습니다. 압축 모델이 원본보다 **낫다는 뜻이 아니라** 100장면에서 차이가 보이지 않았다는 뜻입니다.
- 새 조합은 vision만 4-bit인 모델입니다. healing 뒤에는 전체 2-bit와 차이가 보이지 않아(−0.004 m [−0.180, +0.163]), 메모리를 0.1 GiB 덜 쓰는 전체 2-bit를 권장합니다.
- 카메라 배치와 해상도가 모델의 학습 데이터와 달라, 이 값을 NVIDIA 공식 값과 비교할 수는 없습니다.

### Where the weights are
<p align="center"><img src="figures/layer_bytes.png" width="70%"></p>

<sub>LoRA(0.11 GiB)는 뺀 크기입니다. 부분별 byte 수는 [`results/weight_sizes.json`](results/weight_sizes.json)에 있습니다.</sub>

### What AWQ fixes
<img src="figures/awq_effect.png" width="100%">

MLP를 2-bit로 둔 채 한 부분씩 2-bit로 더 내린 결과입니다. attention의 손상은 AWQ로 사라졌고, vision은 AWQ를 써도 평균 0.33 m 나빠서 새 조합에서는 4-bit로 두었습니다. 다른 부분과 함께 2-bit로 내리고 healing한 전체 2-bit에서는 원본과의 차이가 보이지 않았습니다.

손상된 모델은 경로가 오른쪽으로 치우쳤습니다. 무작위 30장면을 좌우로 뒤집어 장면의 영향을 빼고, 3초 뒤 위치가 모델 때문에 밀린 거리를 쟀습니다.

| 모델 | 3초 뒤 오른쪽으로 밀린 거리 [95% CI] |
|---|---:|
| 원본 | −0.03 m [−0.21, +0.15] |
| attention 2-bit, AWQ 없음 | **+0.73 m [+0.47, +1.02]** |
| attention 2-bit, AWQ | −0.05 m [−0.19, +0.08] |
| 전체 2-bit, AWQ 없음 | **+1.19 m [+0.84, +1.58]** |
| 전체 2-bit, AWQ | +0.01 m [−0.25, +0.22] |
| 새 조합, healing 후 | −0.06 m [−0.22, +0.08] |

<sub>healing한 전체 2-bit의 치우침은 재지 않았습니다.</sub>

### Memory
<img src="figures/memory_timeline.png" width="100%">

전체 2-bit를 정수 계산으로 돌린 기록입니다. 요청 10개의 순간 최대는 **5.24 GiB**이고, 그림은 0.2초마다 재서 이보다 조금 낮게 보입니다. CUDA context를 포함한 프로세스 전체는 5.70 GiB입니다.

### Speed
RTX A5000, 장면 1개, 후보 1개, 추론 텍스트 10 token입니다.

| 모델 | 전체 | vision | prefill | token 하나 | 나머지 (diffusion 등) | 최대 메모리 |
|---|---:|---:|---:|---:|---:|---:|
| 원본 (BF16) | 1.98 s | 292 ms | 706 ms | 43 ms | 548 ms | 21.5 GiB |
| 새 조합, BF16 계산 | 2.87 s | 356 ms | 824 ms | 91 ms | 776 ms | 5.42 GiB |
| 새 조합, 정수 계산 | 2.31 s | 361 ms | 653 ms | 52 ms | 778 ms | 5.34 GiB |
| **전체 2-bit, 정수 계산** | **2.31 s** | 360 ms | 641 ms | 53 ms | 774 ms | **5.24 GiB** |

줄어든 것은 메모리이고, 속도는 아직 원본보다 느립니다. 더 줄이려고 새 조합으로 해 본 것은 다음과 같습니다.

| 방법 | A5000 시간 | 6.4초 minADE | 새 조합과의 차이 [95% CI] | 판단 |
|---|---:|---:|---:|---|
| diffusion 5단계 | 1.96 s | 1.986 m | +0.122 [−0.012, +0.258] | 10단계 유지 |
| 이미지 토큰 50%만 사용 | | 1.892 m | +0.028 [−0.242, +0.256] | 선택지로 둠 |
| 이미지 토큰 50%, 실제 저장 형식 + 정수 계산 | 1.93 s | 2.005 m | +0.088 [−0.213, +0.360] ¹ | 선택지로 둠 |
| 이미지 토큰 50% + 추가 healing | 측정 안 함 | 2.031 m | +0.167 [−0.136, +0.452] | 쓰지 않음 |

<sub>¹ 토큰을 100% 쓰는 같은 형식의 모델(1.917 m)과 비교한 값입니다. 최대 메모리는 5.04 GiB입니다. 토큰을 줄이면 앞차를 보고 감속해야 하는 장면에서 크게 틀리는 경우가 있어 기본값으로 두지 않았습니다.</sub>

### Videos
흰 점선은 실제 주행, 파랑은 원본, 초록은 새 조합입니다. 경로는 t = 0에서 한 번만 예측했습니다.

**무작위 장면** (무작위로 뽑은 30장면 목록의 처음 2개, 후보 2개)

<img src="videos/av2/random_1.gif" width="100%">

<img src="videos/av2/random_2.gif" width="100%">

**가장 나쁜 장면** (100장면 중 새 조합이 원본보다 가장 많이 나빠진 장면, 후보 6개. 빨강은 healing 전)

<img src="videos/av2/worst.gif" width="100%">

<sub>Images: [Argoverse 2](https://www.argoverse.org/av2.html) (Argo AI), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). © 2021 Argo AI, LLC. License terms: [Argoverse Terms of Use](https://www.argoverse.org/about.html). The images were downscaled and overlaid with trajectories.</sub>

## Method
| 부분 | bit |
|---|---|
| 언어 모델 MLP | gate/up 2-bit (group 32), down 4-bit (group 128) |
| 언어 모델 attention, embedding, lm_head | 2-bit |
| action expert | 2-bit |
| vision encoder | 2-bit (새 조합은 4-bit) |
| norm, bias, patch embedding | BF16 |

- **계산**: 언어 모델은 정수로 계산합니다. LoRA, vision encoder, action expert는 BF16입니다. vision과 action expert는 A5000에서 정수로 계산하면 오히려 느렸습니다.
- **Healing 학습**: 층별 K/V 오차와 CoT KL을 줄이도록 LoRA를 279 step 학습합니다. AdamW lr 1e-4, batch 1 × accum 8, A5000 24GB에서 약 3시간입니다. 데이터는 Argoverse 2 train split의 748개 샘플입니다.
- **평가 입력**: front_wide ← `ring_front_center`, cross_left ← `ring_front_left`, cross_right ← `ring_front_right`, front_tele ← `ring_front_center`의 가운데 30도입니다. val 150개 log 중 seed 0으로 100개를 골랐습니다.

## Models
| 모델 | 내용 | 공개 |
|---|---|---|
| **전체 2-bit** | **Orin 8GB용 권장.** 실제 저장 형식 4.27 GiB, 원본 weight 불필요 | [공개](https://huggingface.co/mastic-choi/Alpamayo-1.5-10B-2bit) |
| 새 조합 (2-bit + 4-bit) | vision만 4-bit. 4.36 GiB, 정확도와 속도는 전체 2-bit와 비슷 | [공개](https://huggingface.co/mastic-choi/Alpamayo-1.5-10B-2bit-4bit-mixed) |
| `deploy_int8` | 16GB GPU용. MLP 2-bit/4-bit + 나머지 INT8, 7.77 GiB, 1.973 m | [공개](https://huggingface.co/mastic-choi/Alpamayo-1.5-10B-W2-INT8) |
| `w2` + LoRA, `deploy_mixed` | MLP 2-bit와 회복 LoRA | [공개](https://huggingface.co/mastic-choi/Alpamayo-1.5-10B-W2-LoRA-AV2) |

이전 16GB용 모델의 자세한 결과는 [`results/av2/summary.md`](results/av2/summary.md)에 있습니다.

## Demo Test
[NVlabs/alpamayo1.5](https://github.com/NVlabs/alpamayo1.5) 환경(Python 3.12, torch 2.8.0, transformers 4.57.1)에 이 저장소를 `PYTHONPATH`로 더해 씁니다. Jetson은 [`docs/ORIN_RUN.md`](docs/ORIN_RUN.md)를 따릅니다.

```bash
export PYTHONPATH=$PWD M=a15   # 원본 모델 폴더

# 커널 빌드와 확인 (sm_86 = RTX A5000, Orin 은 sm_87)
nvcc -O3 --use_fast_math -arch=sm_86 -shared -Xcompiler -fPIC kernel/gemv_lowbit.cu -o kernel/gemv_lowbit.so
python -c "from a2b.latency import _check; _check()"

# Argoverse 2 val 샘플 만들기 (필요한 jpg 와 pose 만 받음, CPU)
python -m a2b.av2 pack --model $M --data data/av2 --out packs/av2 --n 100 --seed 0

# 압축 모델을 6.5 GiB 한도에서 정수 계산으로 실행 (all2 = 내려받은 전체 2-bit 폴더)
python -m a2b.compact demo --dir all2/packed --packs packs/av2 --cap-gib 6.5 --int8 llm --report report.json
```

| 파일 | 하는 일 |
|---|---|
| [`a2b/quant.py`](a2b/quant.py) | 양자화, bit packing, LoRA |
| [`a2b/kernel.py`](a2b/kernel.py), [`kernel/gemv_lowbit.cu`](kernel/gemv_lowbit.cu) | 2/4-bit weight로 바로 곱하는 CUDA 커널 (BF16, INT8 입력) |
| [`a2b/compact.py`](a2b/compact.py) | 압축 모델 저장, 메모리 한도 실행 |
| [`a2b/train.py`](a2b/train.py) | healing 학습 |
| [`a2b/evaluate.py`](a2b/evaluate.py) | minADE 평가와 요약 표 |
| [`a2b/readme_figs.py`](a2b/readme_figs.py), [`a2b/worst.py`](a2b/worst.py) | 그림과 영상 |

## License
- **Code**: [MIT License](LICENSE). Copyright (c) 2026 mastic-choi. Parts adapted from [NVlabs/alpamayo1.5](https://github.com/NVlabs/alpamayo1.5) keep their Apache-2.0 notice in [`NOTICE`](NOTICE).
- **Model weights**: derived from [nvidia/Alpamayo-1.5-10B](https://huggingface.co/nvidia/Alpamayo-1.5-10B) and released under the same [OpenMDW-1.1](https://openmdw.ai/license/1-1/) license. The base model is by NVIDIA, which does not endorse this work.
- **Data**: public results use [Argoverse 2](https://www.argoverse.org/av2.html) (© 2021 Argo AI, LLC, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)), non-commercial. Files derived from it (`results/av2/`, `results/low_bits/`, `results/compact_mix/`, `results/compact_all2/`, `videos/av2/`) are shared under the same CC BY-NC-SA 4.0 license, not MIT. This repository contains no data from the NVIDIA PhysicalAI-Autonomous-Vehicles dataset.
