<div align="center">

# Alpamayo 1.5 2-bit

**공식 최소 24GB GPU가 필요한 NVIDIA Alpamayo 1.5(10B) 주행 VLA를 weight 7.8 GiB로 줄여 16GB 안에서 돌리기**

[**Hugging Face 모델 `Alpamayo-1.5-10B-W2-INT8`**](https://huggingface.co/mastic-choi/Alpamayo-1.5-10B-W2-INT8) · [원본 모델](https://huggingface.co/nvidia/Alpamayo-1.5-10B) · [그림 목록](figures/README.md)

</div>

## Introduction
[NVIDIA Alpamayo 1.5](https://huggingface.co/nvidia/Alpamayo-1.5-10B)는 카메라 4대의 영상과 ego 이력을 받아 Chain-of-Causation 추론 텍스트와 6.4초 미래 궤적을 내는 10B 주행 VLA입니다. BF16 weight만 20.6 GiB라서 공식 최소 사양이 24GB GPU입니다.
이 저장소는 language backbone의 MLP를 2-bit로, 나머지 linear를 INT8로 줄이고, 2-bit 손상을 LoRA 증류로 되살려 **16 GiB 메모리 한도** 안에서 같은 모델을 돌립니다. Jetson Orin NX 16GB에 올리는 경로는 따로 검토했습니다([Jetson Orin NX 16GB](#jetson-orin-nx-16gb)).

- **2-bit MLP + INT8**: MLP(weight의 절반) gate/up 2-bit, down 4-bit, 나머지 linear와 embedding INT8. weight가 **20.6 GiB에서 7.77 GiB**로 줄어듭니다. 데이터 없이 원본 weight만 반올림합니다(RTN).
- **KV 증류 LoRA**: action expert가 백본에서 받는 것은 층별 K/V뿐입니다. 그래서 원본 모델의 K/V와 CoT 분포를 따라가도록 LoRA(r=32)만 학습해 2-bit 손상을 되돌립니다. 정답 라벨이 필요 없습니다.
- **16 GiB 실측**: 메모리 한도를 건 RTX A5000에서 BF16은 OOM, INT8 배포 구성은 peak **9.1 GiB**로 돕니다(12 GiB 한도에서도 같음).

## Results
장비는 RTX A5000 1장입니다. 메모리는 `torch.cuda.set_per_process_memory_fraction`으로 한도를 걸고 쟀습니다. 양자화한 부분의 BF16 weight를 한 번도 GPU에 올리지 않고 packed weight로 바로 모델을 만듭니다.

### Memory
<table>
<tr><th>구성</th><th>weight</th><th>peak allocated</th><th><code>nvidia-smi</code></th><th width="50%">Visualization</th></tr>
<tr><td>BF16 (원본)</td><td>20.6 GiB</td><td>16 GiB 한도에서 <b>OOM</b></td><td>-</td><td rowspan="4"><img src="figures/layer_bytes.png" width="100%"></td></tr>
<tr><td><code>w2</code><br>(MLP 2-bit, 나머지 BF16)</td><td>12.7 GiB</td><td>14.18 GiB</td><td>14,964 MiB</td></tr>
<tr><td><code>deploy_mixed</code></td><td>9.11 GiB</td><td>10.48 GiB</td><td>11,168 MiB</td></tr>
<tr><td><b><code>deploy_int8</code></b></td><td><b>7.77 GiB</b></td><td><b>9.14 GiB</b></td><td><b>9,782 MiB</b></td></tr>
</table>

<sub>peak는 LoRA(0.14 GiB)를 붙이고 후보 1개씩 돌린 값입니다. `nvidia-smi`는 CUDA context를 포함한 프로세스 메모리입니다.</sub>

<a href="./"><img src="figures/memory_bars.png" width="100%"></a>

<a href="./"><img src="figures/memory_timeline.png" width="100%"></a>

<sub>16 GiB 한도 시연 중 메모리. load → prefill → CoT decode → diffusion 순서입니다.</sub>

### Quantized parts
| 구성 | INT8로 내린 것 | BF16으로 둔 것 |
|---|---|---|
| `w2` | - | MLP 밖 전부 |
| `deploy_mixed` | action expert, lm_head, LM attention q/o | k/v_proj, embed_tokens, vision, projector |
| `deploy_int8` | LM attention q/k/v/o, lm_head, embed_tokens, vision encoder, projector, action expert | norm, bias, patch embedding |

모든 구성의 MLP는 gate/up 2-bit(group 32), down 4-bit(group 128)입니다. 계산은 BF16 그대로이고 weight를 쓸 때마다 dequant 합니다.

### Accuracy on Argoverse 2 (public data)
평가 데이터는 공개 데이터인 [Argoverse 2 Sensor](https://www.argoverse.org/av2.html) val split입니다. 150개 log 중 seed 0으로 100개를 고르고, log마다 t0를 하나씩 잡았습니다(과거 1.5초 16점과 미래 6.4초 64점이 log 안에 있는 구간). 전체 다운로드는 468 MB(pose, calibration, 필요한 jpg만)입니다. 샘플마다 후보 6개(CoT 각각 생성), diffusion 10 step, 괄호는 샘플 단위 bootstrap 95% CI입니다. 장비는 DLPC RTX A5000 1장입니다.

- **카메라 대응**: front_wide ← `ring_front_center`, cross_left ← `ring_front_left`, cross_right ← `ring_front_right`, front_tele ← `ring_front_center`의 가운데를 수평 시야 30도(fx로 계산한 954×537 px)로 자른 것. 프레임은 t0-0.3, -0.2, -0.1, 0초에 가장 가까운 jpg 4장입니다. `ring_front_center`는 세로로 긴 영상(1550×2048)이고, 공식 processor의 resize를 그대로 썼습니다.
- **도메인 차이**: 카메라 배치, 화각, 해상도가 모델이 학습한 데이터와 다릅니다. 그래서 절대 minADE는 NVIDIA 공식 값과 비교할 수 없고, 같은 입력에서 조건끼리 비교한 차이만 의미가 있습니다.
- **LoRA**: 표의 LoRA(AV2)는 Argoverse 2 train split으로 학습한 공개용 adapter입니다. 아래 그림과 예시 영상도 이것으로 만들었습니다.

| 조건 | minADE₆ @6.4s | minADE₆ @5s | CoT NLL | CoT 실패 |
|---|---:|---:|---:|---:|
| BF16 (원본) | 1.934 [1.535, 2.364] | 1.289 [1.018, 1.587] | 0.199 [0.171, 0.229] | 0.2% |
| MLP 2-bit | 1.866 [1.500, 2.259] | 1.227 [0.974, 1.504] | 0.221 [0.190, 0.254] | 0.7% |
| MLP 2-bit + LoRA(AV2) | 1.927 [1.540, 2.344] | 1.327 [1.060, 1.621] | 0.207 [0.177, 0.238] | 0% |
| `deploy_int8` + LoRA(AV2) | 1.973 [1.583, 2.391] | 1.371 [1.093, 1.672] | - | 0.2% |

BF16과의 짝지은 차이(minADE@6.4s, 95% CI)는 2-bit + LoRA(AV2) -0.007 [-0.153, 0.148], `deploy_int8` + LoRA(AV2) 0.040 [-0.110, 0.199]이고 모두 0을 포함합니다. 어려운 하위 집합(49개)의 BF16 대비 차이는 2-bit + LoRA(AV2) 0.072 [-0.151, 0.324], `deploy_int8` + LoRA(AV2) 0.148 [-0.072, 0.405]입니다. 표 전체는 [`results/av2/summary.md`](results/av2/summary.md).

BF16 대비 짝지은 차이는 2-bit가 Δ minADE −0.067 [−0.295, 0.150], Δ NLL +0.022 [0.015, 0.028]이고, 2-bit+LoRA(AV2)가 Δ minADE −0.007 [−0.153, 0.148], Δ NLL +0.008 [0.003, 0.012]입니다. 궤적 오차의 차이는 모두 CI가 0을 포함해 100개로는 조건 사이의 순서를 가릴 수 없습니다. CoT NLL은 LoRA가 2-bit의 손상 +0.022 중 +0.014(64%)를 되돌렸습니다. CoT NLL = BF16이 생성한 추론 텍스트를 각 조건이 다시 읽을 때의 token당 음의 로그우도입니다.

**어려운 장면만 (49개)**. GT만으로 정한 난이도(6.4초 동안의 최대 heading 변화, 1초당 곡률, 정지에 가까운 감속, 최대 횡방향 이동) 중 하나라도 상위 25%에 들면 어려운 장면입니다. 기준이 네 개라 100개 중 49개가 들어갑니다.

| 조건 | n | minADE₆ @6.4s | Δ vs BF16 |
|---|---:|---:|---:|
| BF16 | 49 | 2.357 [1.805, 2.953] | - |
| MLP 2-bit | 49 | 2.452 [1.931, 3.000] | +0.095 [−0.147, 0.358] |
| MLP 2-bit + LoRA(AV2) | 49 | 2.429 [1.889, 2.994] | +0.072 [−0.151, 0.324] |
| `deploy_int8` + LoRA(AV2) | 49 | 2.506 [1.964, 3.070] | +0.148 [−0.072, 0.405] |

<a href="./"><img src="figures/av2/av2_minade.png" width="100%"></a>

<sub>전체 100개와 어려운 하위 집합의 평균 minADE@6.4s. 막대는 95% CI입니다. 표 전체는 [`results/av2/summary.md`](results/av2/summary.md).</sub>

#### Selected hard scenes
아래는 **골라 낸 예시**이고 무작위 샘플이 아닙니다. 어려운 장면(위 49개) 중에서 2-bit와 2-bit+LoRA의 minADE가 BF16과 0.15 m 이내이고, GT 경로의 절반 이상이 앞 카메라에 보이는 것을 minADE가 낮은 순으로 6개 골랐습니다(조건을 만족하는 장면은 7개뿐이었고, 정지 장면이 4개입니다). 고른 이유와 값은 [`results/av2/picked.json`](results/av2/picked.json)에 있습니다. 위 표는 이 예시가 아니라 전체 샘플과 어려운 하위 집합의 결과입니다. 어려운 장면 전체에서는 2-bit가 BF16보다 평균 0.095 m 나쁩니다(CI는 0을 포함).

<a href="./"><img src="figures/av2/av2_grid.png" width="100%"></a>

<table>
<tr><td><img src="videos/av2/av2_0.gif" width="100%"></td><td><img src="videos/av2/av2_5.gif" width="100%"></td></tr>
<tr><td><img src="videos/av2/av2_1.gif" width="100%"></td><td><img src="videos/av2/av2_2.gif" width="100%"></td></tr>
<tr><td><img src="videos/av2/av2_3.gif" width="100%"></td><td><img src="videos/av2/av2_4.gif" width="100%"></td></tr>
</table>

<sub>선택된 예시. 앞 카메라 영상(t0 이전 1.5초) 뒤에 궤적이 자라납니다. 흰 점선 = GT, 파랑 = BF16, 빨강 = 2-bit, 초록 = 2-bit+LoRA(굵은 선은 후보 6개 중 GT에 가장 가까운 것), 점은 1초 간격입니다. BEV는 [`figures/av2/av2_bev_grid.png`](figures/av2/av2_bev_grid.png).</sub>

Images: [Argoverse 2](https://www.argoverse.org/av2.html) (Argo AI), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). © 2021 Argo AI, LLC. License terms: [Argoverse Terms of Use](https://www.argoverse.org/about.html). The images were cropped, downscaled and overlaid with trajectories.

### Training
| 항목 | 값 |
|---|---|
| 손실 | 층별 K/V 정규화 MSE + CoT KL (teacher = 원본 MLP를 8-bit로 둔 같은 모델) |
| 설정 | LoRA r=32, α=64 (gate/up), AdamW lr 1e-4, batch 1 × accum 8, 3 epoch (279 step: 748 샘플 × 3 ÷ 8) |
| 시간 / 메모리 | 3.0시간, 4.7 s/sample, peak 20.6 GiB (A5000 24GB) |
| 데이터 | 공개용 LoRA는 Argoverse 2 train split 796 샘플 중 teacher CoT가 만들어진 748개로 학습했습니다(손상된 pack 1개에서 한 번 멈춘 뒤 이어서 생성) |

### Jetson Orin NX 16GB
Orin NX에 실제로 올리려면 PyTorch가 아니라 NVIDIA [TensorRT Edge-LLM](https://nvidia.github.io/TensorRT-Edge-LLM/latest/)의 engine 경로가 필요합니다. 검토 결과는 **조건부 가능**입니다. 자세한 근거와 명령은 [`docs/ORIN_FEASIBILITY.md`](docs/ORIN_FEASIBILITY.md)에 있습니다.

| 항목 | 내용 |
|---|---|
| 소프트웨어 | JetPack 7.2 (TensorRT 10.16), Edge-LLM의 `alpamayo_r1` 경로. 1.5는 `config.json`만 R1 형식으로 바꿔 export합니다 |
| 정밀도 | Orin은 FP16, INT8, INT4만 지원합니다. LLM INT4 + 나머지 FP16 구성으로 메모리 여유가 1 GiB 안팎입니다 |
| 이 저장소의 weight | 2-bit 형식은 Edge-LLM에 없어서 **그대로는 쓸 수 없습니다.** INT4 engine은 원본에서 다시 양자화합니다 |
| 속도 | 요청 하나에 약 6–7초(어림). 실시간 주행 속도는 아닙니다 |
| 상태 | Orin NX 실기 측정은 아직 하지 않았습니다. x86 서버에서 config를 받아들이고 ONNX 변환에 들어가는 것까지 확인했습니다 |

## Models
| 모델 | 내용 | 공개 |
|---|---|---|
| **[`deploy_int8`](https://huggingface.co/mastic-choi/Alpamayo-1.5-10B-W2-INT8)** | **16 GiB GPU용 권장 (PyTorch).** MLP 2-bit/4-bit + 나머지 INT8, packed 7.62 GiB (3개 파일) | 공개 |
| `deploy_mixed` | MLP 2-bit/4-bit + expert·lm_head·q/o INT8, packed 6.14 GiB | [공개](https://huggingface.co/mastic-choi/Alpamayo-1.5-10B-W2-LoRA-AV2) (Argoverse 2 LoRA와 같은 저장소) |
| `w2`, `w2_down16`, `w3`, `w4` | MLP만 양자화한 비교용 | `w2`는 위 LoRA 저장소의 `w2/`에 있고, 나머지는 공개 예정 |
| LoRA (r=32) | 2-bit 회복 adapter, Argoverse 2 train로 학습(step 279) | [공개](https://huggingface.co/mastic-choi/Alpamayo-1.5-10B-W2-LoRA-AV2) |

INT8로 내리지 않은 norm, bias, patch embedding은 NVIDIA 원본 weight에서 읽습니다. 원본 모델과 함께 받아야 합니다.

```bash
huggingface-cli download nvidia/Alpamayo-1.5-10B --local-dir a15
huggingface-cli download mastic-choi/Alpamayo-1.5-10B-W2-INT8 --local-dir int8
```

## Demo Test
[NVlabs/alpamayo1.5](https://github.com/NVlabs/alpamayo1.5) 환경(Python 3.12, torch 2.8.0, transformers 4.57.1)에 이 저장소를 `PYTHONPATH`로 더해 씁니다. flash-attn 없이 `sdpa`로 돕니다.

```bash
export PYTHONPATH=$PWD M=a15

# Argoverse 2 val 샘플 만들기 (필요한 카메라 jpg와 pose만 받음, CPU)
python -m a2b.av2 pack --model $M --data data/av2 --out packs/av2 --n 100 --seed 0

# 16 GiB 한도 시연 (BF16 OOM 확인 포함)
python -m a2b.evaluate demo16 --model $M --packed int8/deploy_int8/model.safetensors --cond deploy_int8 --packs packs/av2 --cap-gib 16 --bf16-check

# 조건별 평가와 요약 (bf16 | w4 | w3 | w2 | w2_down16 | deploy_mixed | deploy_int8)
python -m a2b.evaluate run --model $M --packs packs/av2 --cond deploy_int8 --out results/av2/deploy_int8.jsonl
python -m a2b.evaluate summary results/av2/*.jsonl

# packed weight 만들기
python scripts/save_packed.py $M deploy_int8 packed/deploy_int8/model.safetensors
```

| 파일 | 하는 일 |
|---|---|
| [`a2b/quant.py`](a2b/quant.py) | RTN 양자화, bit packing, `QuantLinear`(teacher/student 모드, LoRA), INT8 `QuantEmbedding`, `deploy_*` 구성, packed 저장·로드 |
| [`a2b/av2.py`](a2b/av2.py) | Argoverse 2 샘플 선택, 필요한 파일만 받기, 카메라 대응, 모델 입력 pack |
| [`a2b/evaluate.py`](a2b/evaluate.py) | minADE 평가, CoT NLL, 요약 표, 메모리 한도 시연 |
| [`a2b/train.py`](a2b/train.py) | teacher CoT 생성, K/V + KL 증류 학습 |
| [`a2b/metrics.py`](a2b/metrics.py) | minADE, bootstrap CI |
| [`a2b/figures.py`](a2b/figures.py), [`a2b/videos.py`](a2b/videos.py) | 그림과 영상 |

## License
- **Code**: [MIT License](LICENSE). Copyright (c) 2026 mastic-choi. Parts adapted from [NVlabs/alpamayo1.5](https://github.com/NVlabs/alpamayo1.5) keep their Apache-2.0 notice in [`NOTICE`](NOTICE).
- **Model weights**: derived from [nvidia/Alpamayo-1.5-10B](https://huggingface.co/nvidia/Alpamayo-1.5-10B) and released under the same [OpenMDW-1.1](https://openmdw.ai/license/1-1/) license. The base model is by NVIDIA, which does not endorse this work.
- **Data**: public results use [Argoverse 2](https://www.argoverse.org/av2.html) (© 2021 Argo AI, LLC, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)), non-commercial. Files derived from it (`results/av2/`, `figures/av2/`, `videos/av2/`) are shared under the same CC BY-NC-SA 4.0 license, not MIT. This repository contains no data from the NVIDIA PhysicalAI-Autonomous-Vehicles dataset.
