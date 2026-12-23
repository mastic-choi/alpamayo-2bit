# Alpamayo 1.5 on Jetson Orin NX 16GB: 가능성 검토

작성: 2026-12-21. Orin NX를 아직 갖고 있지 않은 상태에서 자료 조사(Part A)와 DLPC 4200 시험(Part B)으로 판단했다.
Part B는 4200의 GPU를 E/F 작업이 쓰고 있어서 **아직 실행 전**이다(8절 참고).

## 1. 결론

**yes-with-conditions.** NVIDIA TensorRT Edge-LLM으로 Alpamayo 1.5를 Orin NX 16GB에서 돌릴 수 있는 경로가 있다. 다만 아래 조건이 모두 맞아야 한다.

| 조건 | 이유 |
|---|---|
| JetPack 7.2 또는 7.2.1 (TensorRT 10.16.2) | Edge-LLM의 Orin 공식 경로다. Alpamayo action engine은 TensorRT 10.15 이상이 필요하다고 maintainer가 답했고, JetPack 6.2의 TensorRT는 이보다 훨씬 낮다. JetPack 7.2.2는 TensorRT 11.4.1이라 Edge-LLM의 Orin 행(TensorRT 10)과 맞지 않는다. |
| LLM은 INT4, 나머지는 FP16 | FP16 weight 22.2GB는 16GB에 안 들어간다. Orin은 FP16/INT8/INT4만 돈다. |
| headless 부팅, embedding FP8 | 메모리 여유가 1GiB 안팎이다(4절). |
| 1.5 체크포인트를 `alpamayo_r1` 형식으로 보이게 한 뒤 export | Edge-LLM 0.12.2에 1.5 항목이 없다(2절). 코드 수정은 필요 없고 config.json만 바꾼다. |

못 하는 것: 실시간 주행 속도(요청 하나에 약 6~7초, 5절), 우리 2-bit MLP(3절).
확인하지 못한 것: Orin NX에서 Alpamayo의 실제 동작. 같은 SM87 아키텍처의 AGX Orin에서 R1이 돈다는 제3자 보고는 있다([#278](https://github.com/NVIDIA/TensorRT-Edge-LLM/issues/278), 요청 약 7.4초, FP16). Orin NX 수치는 Qwen3-VL-8B 같은 비슷한 모델에서만 측정되어 있다.

## 2. Edge-LLM이 1.5를 받는가

조사 대상: [NVIDIA/TensorRT-Edge-LLM](https://github.com/NVIDIA/TensorRT-Edge-LLM) 0.12.2 (commit `7ad7470`, 2026-12-17), [문서](https://nvidia.github.io/TensorRT-Edge-LLM/latest/).

- **1.5 전용 항목은 없다.** exporter의 `alpamayo` 패밀리는 `model_type == "alpamayo_r1"`만 등록한다(`builder/models/registry.py`, `onnx/cli.py`, `checkpoint/checkpoint_utils.py`, `chat_template.py`, `quantization/quantize.py`). 1.5의 `model_type`은 `alpamayo1_5`, architectures는 `Alpamayo1_5`다. [Issue #130](https://github.com/NVIDIA/TensorRT-Edge-LLM/issues/130)에서 NVIDIA가 "8월 릴리스 예정"이라고 답했지만(2026-07-30) 9월에도 "아직 없다"는 질문이 달렸고, 0.12.2 기준으로도 없다. 1.5 관련 PR은 없다.
- **weight 구조는 R1과 같다.** 두 체크포인트의 safetensors index를 비교하면 파라미터 11,078,526,194개, key 구조(`vlm.model.language_model`, `vlm.model.visual`, `expert.layers.*`, `action_in_proj`, `action_out_proj`)가 같다. R1에만 있는 key는 `action_in_proj.sinus.*`, `timestep_fourier_encoder.freqs`, `action_space.*_mean/std`인데 1.5는 이것들을 `persistent=False` buffer로 바꿨고, Edge-LLM의 action 로더는 이 buffer를 config로 직접 만들어서(`modeling_alpamayo_action.py`의 `FourierEncoder`) 영향이 없다. NVIDIA도 [alpamayo-recipes `convert_checkpoint.py`](https://github.com/NVlabs/alpamayo-recipes/blob/main/scripts/convert_checkpoint.py)에서 "weight는 구조가 같고 config.json 메타데이터만 다르다"고 적고, 1.5를 `alpamayo_r1` 형식으로 바꾸는 `to-a1` 명령을 제공한다.
- **config 차이**(`nvidia/Alpamayo-1.5-10B` vs `nvidia/Alpamayo-R1-10B`): `model_type`, `architectures`, `_target_` 경로(`alpamayo1_5.*` vs `alpamayo_r1.*`), `vlm_name_or_path`(1.5는 gated인 `nvidia/Cosmos-Reason2-8B`, R1은 미지정이라 Qwen3-VL-8B), 1.5에만 있는 `include_camera_ids`, `include_frame_nums`, `vlm_backend`. 토큰 id는 같다(`traj_token_ids` 6개 동일, `traj_token_start_idx` 151669, `vocab_size` 155697). special token 목록은 1.5가 안 쓰는 7개 자리(`image_pre_tkn`, `meta_action_*` 등)를 `_padding_N`으로 바꿨지만 위치가 같아서 쓰는 token(`cot_*`, `traj_*`)의 id는 그대로다.
- **프롬프트 차이.** 1.5의 `helper.create_message`는 이미지마다 `Front camera: `, `frame 0 ` 같은 텍스트를 끼우고(우리 pack도 그렇게 만들어져 있다), 마지막에 assistant `<|cot_start|>`를 붙인다. Edge-LLM 요청 JSON은 텍스트와 이미지를 섞어 쓸 수 있어서 카메라 텍스트는 그대로 옮길 수 있다. `<|cot_start|>`는 renderer가 못 붙이지만 모델이 직접 내므로(R1에서 확률 1.0, [#278](https://github.com/NVIDIA/TensorRT-Edge-LLM/issues/278)) 영향은 decode 한 step이다. 1.5의 nav(route) 입력과 classifier-free guidance는 Edge-LLM에 없다. 우리 평가는 nav를 안 쓴다.
- **필요한 변경.** 코드 수정 없음. `config.json`에서 `model_type`을 `alpamayo_r1`로, `architectures`를 `AlpamayoR1`로, `_target_`의 `alpamayo1_5.`를 `alpamayo_r1.`로 바꾸고, `vlm_name_or_path`를 gated Cosmos 대신 Qwen3-VL-8B 구조 폴더로 돌린다. weight는 symlink다. 이 일을 하는 스크립트가 [`deploy/edgellm/make_r1_view.py`](../deploy/edgellm/make_r1_view.py)다(표준 라이브러리만 사용). INT4 quantize 단계는 `alpamayo_r1` 패키지의 `AlpamayoR1.from_pretrained`를 부르므로 [NVlabs/alpamayo](https://github.com/NVlabs/alpamayo)를 설치해야 하고, calibration 프롬프트가 R1 형식(카메라 텍스트 없음)이라는 차이가 있다.
- **[NVlabs/alpamayo-recipes](https://github.com/NVlabs/alpamayo-recipes).** `recipes/alpamayo1_5_quant`는 FP8, NVFP4, w4a8_nvfp4_fp8, auto만 받는다(`quantize.py`의 choices). Orin은 FP8/FP4 계산을 못 하므로 쓸 수 없다([support matrix](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/getting_started/support-matrix.html)). INT4/INT8 경로는 이 저장소에 없다. `recipes/alpamayo1_x_edgellm`은 Alpamayo-R1 **2B distill**을 DRIVE Thor에 올리는 레시피라 10B Orin과 무관하다.

## 3. Orin용 양자화 경로

Edge-LLM이 받는 Orin용 dense 포맷([supported models](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/getting_started/supported-models.html), [direct builder](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/getting_started/direct-engine-builder.html)):

| 부분 | 가능한 정밀도 | 도구 |
|---|---|---|
| LLM (Qwen3-VL 8B backbone) | FP16, **INT4 AWQ(W4A16)**, INT8 SmoothQuant(W8A8) | `trtedge quantize llm --quantization int4_awq` (ModelOpt). Alpamayo는 전용 처리가 있다(`_alpamayo_calib_batches`: 이미지+ego history로 calibration, action expert는 제외). 외부 AWQ/GPTQ W4A16, GPTQ W8A16 체크포인트도 읽는다(GPTQ는 Edge-LLM이 만들지는 않는다). |
| visual | FP16만 | visual 양자화는 FP8뿐이고 Orin은 FP8을 못 쓴다. |
| action expert | FP16만 | 0.12.2 문서: "action expert는 FP16 weight와 FP16 action KV"; quantize는 `exclude_action`으로 제외한다. |
| lm_head | FP16 또는 INT4 | 다음 문단 참고. |

- **Qwen3-VL text backbone의 INT4는 된다.** Orin NX 16GB에서 Qwen3-VL-8B-Instruct가 `INT4 AWQ / FP16`(LLM INT4, visual FP16)으로 측정되어 있다([perf-data](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/performance/performance-benchmarks.html)). Alpamayo의 LLM은 같은 구조(36 layer, hidden 4096, KV head 8)다. 이 측정은 Orin에서 `--externalize-weights int4_ffn`을 쓰라고 안내한다.
- **Alpamayo 양자화는 NVIDIA가 아직 문서화하지 않았다.** 0.12.2 Alpamayo 예제는 "quantized export는 이 릴리스에서 다루지 않는다"고 적었고, [#134](https://github.com/NVIDIA/TensorRT-Edge-LLM/issues/134)(quantized Alpamayo export)가 열려 있다. 반면 `limitations.md`는 "FP16 또는 INT4-AWQ 체크포인트는 영향이 없다"고 쓰고 코드에는 Alpamayo 전용 calibration이 있다. 그래서 INT4 경로는 "코드는 있으나 공식 검증은 없음"으로 본다.
- **lm_head.** Edge-LLM은 Alpamayo export 때 discrete trajectory token 4,000개(`<i0>`~`<i3999>`)를 logits에서 이미 뺀다(`_apply_alpamayo_generation_vocab`). 남는 151,697행은 홀수라 INT4 packing(N 짝수·64 정렬 필요)에 걸린다. INT4 lm_head를 쓰려면 `--reduced-vocab-dir`로 128의 배수 크기의 vocab을 직접 만들어야 한다([reduce-vocab](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/features/reduce-vocab.html)). 우리 측정에서 CoT가 쓴 token이 419종뿐이므로(제어 token과 여유분을 더해 수천 개면 충분) 가능성은 높지만, 문장이 새 단어를 못 쓰게 되는 영향은 평가가 필요하다.
- **우리 RTN weight를 그대로 쓸 수 있는가: 아니오.** `a2b`의 packed weight는 uint8 code와 FP16 scale, **실수 zero(=group 최솟값)** 를 쓴다. AWQ/GPTQ W4A16은 정수 zero-point(0~15)를 쓰므로 변환하면 code가 달라진다. 원본 BF16에서 정수 zero-point RTN으로 다시 만드는 편이 정확하다(calibration 없이 가능). ModelOpt AWQ를 쓰면 activation 통계로 scale을 고르므로 보통 RTN보다 낫다. Edge-LLM INT4는 attention q/k/v/o도 4-bit로 내리므로 이 결과가 그대로 보장되지는 않는다.
- **2-bit 경로는 없다.** Orin runtime 정밀도는 FP16/INT8/INT4뿐이다. Edge-LLM에 W2A16 kernel이 있기는 하지만(`IQ2_XXS`, [CHANGELOG 0.11](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/main/CHANGELOG.md)) MoE 전용이고 SM100/103/110(Thor, Blackwell)용이다(`kernelSrcs/build_cutedsl.py`). Orin(SM87)의 dense 2-bit는 직접 plugin을 짜야 한다. 그리고 LLM을 INT4로 내리면 이미 들어가므로 2-bit가 꼭 필요하지도 않다(LLM weight 3.3GiB가 2-bit MLP로 약 2.1GiB가 될 뿐이다).
- **2-bit LoRA도 못 쓴다.** Edge-LLM의 LoRA는 FP16 engine에 runtime input으로 붙이는 방식이다([lora](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/features/lora.html)). 2-bit 위에서 학습한 adapter는 INT4 weight에 맞지 않는다.

## 4. 소프트웨어와 메모리

### Orin NX 16GB의 소프트웨어

| 항목 | 값 | 출처 |
|---|---|---|
| JetPack 7.2 | Jetson Linux 39.2, CUDA 13.2.1, cuDNN 9.20, TensorRT 10.16.2, Ubuntu 24.04, kernel 6.8 | [NVIDIA forum](https://forums.developer.nvidia.com/t/jetpack-7-2-jetson-software-goes-agentic-with-jetson-linux-39-2/372059) |
| JetPack 7.2.1 | CUDA 13.2.2, TensorRT 10.16.2 | [archive](https://developer.nvidia.com/embedded/jetpack/downloads/archive-7.2.1) |
| JetPack 7.2.2 | CUDA 13.2.2, **TensorRT 11.4.1** | [archive](https://developer.nvidia.com/embedded/jetpack/downloads/archive-7.2.2) |
| Orin NX 16GB 지원 | 지원한다. Orin 전 모듈(AGX Orin, Orin NX, Orin Nano)이 JetPack 7.2의 대상이다. NVIDIA 직원이 Orin NX 16GB(P3767-0000)를 명시했고, 같은 글에서 "JetPack 7은 Thor만"이라는 AI 생성 답변은 정정되었다. 보드의 carrier가 다르면 vendor BSP가 필요하다(예: Seeed reComputer용 R39.2 이미지). | [forum](https://forums.developer.nvidia.com/t/does-jetpack-7-2-support-orin-nx-16gb-and-what-display-driver-version-does-it-ship/377277), [meta-tegra](https://github.com/OE4T/meta-tegra/blob/master/docs/release-notes/JetPack-7.2-L4T-R39.2.0-Notes.md) |
| Edge-LLM | 0.12.2 (Orin: JetPack 7.2, CUDA 13.2, TensorRT 10 platform-provided, `-DEMBEDDED_TARGET=jetson-orin`). 같은 release로 x86 export와 Orin build를 맞춘다. | [support matrix](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/getting_started/support-matrix.html), [Seeed 가이드](https://wiki.seeedstudio.com/deploy_tensorrt_edge_llm_on_jetpack7.2/) |

Python은 export/quantize를 하는 x86 host에만 필요하다. Orin에서는 C++로 build한 `llm_build`, `visual_build`, `action_build`, `action_inference`만 쓴다. engine은 TensorRT 버전과 GPU 아키텍처에 묶여 있어서 x86에서 만든 것을 옮길 수 없고, **Orin에서 build**해야 한다.

### 메모리 계산

weight 크기는 1.5 safetensors header에서 센 값이다(GiB = 2³⁰ byte).

| 부분 | 파라미터 | FP16 | 선택한 정밀도 | 크기 |
|---|---:|---:|---|---:|
| LM MLP (36층) | 5.436B | 10.13 | INT4 g128 | 2.61 |
| LM attention | 1.510B | 2.81 | INT4 g128 | 0.73 |
| embedding (155,697×4096) | 0.638B | 1.19 | FP8 (또는 FP16 1.19) | 0.59 |
| lm_head (trajectory token 제외 151,697행) | 0.621B | 1.16 | FP16 (reduced vocab INT4면 약 0) | 1.16 |
| visual | 0.576B | 1.07 | FP16 | 1.07 |
| action expert + proj | 2.280B | 4.25 | FP16 | 4.25 |
| **weight 합** | 11.08B | 20.6 | | **10.41** |
| KV cache (4,096 token, 36층, KV head 8, head_dim 128, FP16) | | | | 0.56 |
| activation, workspace, CUDA/TensorRT context | | | 실측 기반 추정 | 약 2.1 |
| **engine process 합** | | | | **약 13.1** |

"약 2.1GiB"는 다음에서 뽑았다. Edge-LLM이 Orin NX 16GB에서 잰 Qwen3-VL-8B `INT4 AWQ / FP16`의 peak GPU memory는 약 8,993MiB(8.78GiB)이다(v0.10.0, [perf-data](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/performance/performance-benchmarks.html); v0.11.1 Qwen3-8B INT4는 6,576MiB로 더 낮아졌다). 이 모델의 weight(LLM INT4 3.34 + embedding 1.16 + lm_head 1.16 + visual 1.07)와 KV 0.30(2,200 token)을 빼면 약 1.7GiB가 남고, 여기에 action engine용 activation과 CUDA graph 약 0.4GiB를 더했다. 추정이므로 Orin에서 `llm_inference --dump-profile`로 재야 한다.

| 정밀도 조합 | engine process | 가용(headless 약 14.1GiB) 대비 여유 |
|---|---:|---:|
| LLM INT4, embedding FP16, lm_head FP16 | 약 13.7GiB | 약 +0.4GiB |
| **LLM INT4, embedding FP8, lm_head FP16 (권장 시작점)** | **약 13.1GiB** | **약 +1.0GiB** |
| 위 + reduced vocab(약 4k) INT4 lm_head | 약 12.0GiB | 약 +2.1GiB |
| action expert까지 INT8 (Edge-LLM 미지원, 직접 수정 필요) | 약 10.9GiB | 약 +3.2GiB |

가용 메모리: Orin NX 16GB는 CPU와 GPU가 같은 메모리를 쓴다. 실제 RAM은 firmware/kernel 예약을 빼고 약 15.2GiB로 가정한다(Orin Nano 8GB는 8GB 중 약 7.6GB 사용 가능이라고 [NVIDIA 블로그](https://developer.nvidia.com/blog/maximizing-memory-efficiency-to-run-bigger-models-on-nvidia-jetson)가 적었다. 16GB 값은 외삽). 같은 글에서 Orin NX 16GB의 OS는 GNOME 데스크톱 약 1.8GB, headless 약 1.1GB다. 그래서 headless에서 약 14.1GiB를 쓸 수 있다고 계산했다. Edge-LLM의 [설치 안내](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/getting_started/installation.html)는 "배포 모델 크기 + 2GB의 여유"를 최소로 요구하는데 권장 조합은 10.4 + 2 = 12.4GiB로 충족한다.

그 밖의 주의: (1) engine build는 device에서 하고 engine마다 따로 build한다(Orin NX는 build 중 메모리가 가장 위험하다. `--externalize-weights int4_ffn`을 쓰고 swap을 잡아 둔다). (2) 데스크톱 부팅이면 여유가 0.3GiB 안팎이다. (3) 위 값은 `--max-batch-size 1`, 후보 1개 기준이다. 우리 평가처럼 후보 6개를 한꺼번에 돌리면 KV와 action buffer가 늘어난다.

## 5. 지연 시간 추정

Orin NX 16GB: 메모리 102.4GB/s([NVIDIA](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/)), 1024 CUDA core, 32 Tensor Core. 마케팅 수치 100 TOPS는 sparse INT8이고 DLA를 포함한다. GPU의 dense INT8은 이 클럭에서 약 30 TOPS, FP16은 약 15 TFLOPS로 계산된다(코디네이터가 준 "dense INT8 약 50 TOPS"는 이보다 크다. 실측 prefill 처리량이 약 11.5 TFLOPS 상당이라 위 계산이 더 맞다).

실측 기준점([perf-data](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/performance/performance-benchmarks.html), Edge-LLM 기본 설정):

| 기준 | 값 |
|---|---|
| Orin NX 16GB, Qwen3-8B INT4 AWQ, decode | 17.2~18.6 tok/s (past KV 2,048: 17.2~17.5) |
| Orin NX 16GB, Qwen3-8B INT4, prefill 368 token | 532ms (약 690 tok/s, 약 11.5 TFLOPS 상당) |
| Orin NX 16GB, Qwen3-VL ViT 2,048 token | 1,563ms (Thor 199ms, 7.9배) |
| Thor, **Alpamayo-R1 FP16**, prefill 3,072 token | 716ms (4,289 tok/s), decode 15.7 tok/s, ViT(16장 416×416, 2,704 token) 144.7ms |
| Thor 대비 Orin NX, Qwen3-8B INT4 prefill 370 token | 3.6배 느림 |

우리 입력: prompt 3,086 token(이미지 16장 × 180 token = 2,880), CoT 짧음(수십 token 이하), diffusion 10 step.

| 단계 | 계산 | 추정 |
|---|---|---:|
| ViT (16장) | Thor 144.7ms × 7.9배 | 약 1.1초 |
| prefill 3,086 token | LLM 6.95B × 2 FLOP × 3,086 + attention = 약 46 TFLOP ÷ 11.5 TFLOPS. Thor 716ms × 3.6배 = 2.6초가 하한 | 약 4.0초 (2.6~5.6) |
| CoT decode 15 token | 약 59ms/token (INT4 가중치 3.3 + FP16 lm_head 1.2 + KV 0.5GB ÷ 약 90GB/s, 실측 17.4 tok/s와 일치) | 약 0.9초 |
| diffusion 10 step | step마다 FP16 expert 4.55GB + prefix KV 0.47GB 읽기 ≈ 56ms, compute는 step당 0.29 TFLOP ≈ 25ms라 memory-bound | 약 0.6초 |
| **합계** | | **약 6.5초 (5~8초)** |

제3자 보고와 비교: AGX Orin 개발 키트(JetPack 7.2.1, GPU clock 고정 안 함)에서 R1 FP16이 요청당 약 7.4초([#278](https://github.com/NVIDIA/TensorRT-Edge-LLM/issues/278)). 그 보드는 대역폭(204.8GB/s)과 SM이 NX의 2배이지만 clock이 낮고 weight가 FP16이라 같은 범위다.

레버(미측정): reduced-vocab lm_head로 decode 약 −13ms/token, `nvpmodel -m 0`과 `jetson_clocks`로 clock 고정, FP8 KV(Orin은 attention을 FP16으로 계산), 이미지 수를 줄이는 입력(프레임 4→1이면 token 약 −2,000, 정확도 영향은 평가해야 함). 어느 것도 실시간(수십 ms)에는 닿지 않는다. 이 보드로 얻을 수 있는 것은 "같은 모델이 돈다"는 증거다.

## 6. Orin NX를 연결하면 할 일

x86 host(예: DLPC 4200)에서 export, Orin에서 build/run. 같은 Edge-LLM release(0.12.2)를 양쪽에 쓴다.

```bash
# --- x86 host ---
git clone --recursive https://github.com/NVIDIA/TensorRT-Edge-LLM && cd TensorRT-Edge-LLM && git checkout 7ad7470
python3 -m venv venv && . venv/bin/activate && pip install ".[onnx,quantize]"
# 1.5를 alpamayo_r1 형식으로 보이게 한다 (weight symlink, config.json만 수정)
python deploy/edgellm/make_r1_view.py --src Alpamayo-1.5-10B --dst a15_r1 --vlm <Qwen3-VL-8B 구조 폴더>
# INT4 AWQ (A5000 24GB에서는 FP16 22GB 로드가 안 되므로 expert를 빼거나 더 큰 GPU 필요, 7절)
trtedge quantize llm --model-dir a15_r1 --output-dir a15_r1_int4 --quantization int4_awq
trtedge export a15_r1_int4 onnx --max-kv-cache-capacity 4096 --externalize-weights int4_ffn
scp -r onnx <orin>:~/work/

# --- Orin NX (JetPack 7.2 / 7.2.1, headless, nvpmodel 최대 + jetson_clocks) ---
cat /etc/nv_tegra_release; nvcc --version; dpkg -l | grep -E 'tensorrt|libnvinfer'   # CUDA 13.2, TRT 10.16.x 확인
free -m; sudo systemctl set-default multi-user.target && sudo reboot                 # headless, 가용 RAM 기록
git clone --recursive https://github.com/NVIDIA/TensorRT-Edge-LLM && cd TensorRT-Edge-LLM && git checkout 7ad7470
mkdir build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release -DTRT_PACKAGE_DIR=/usr \
  -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64_linux_toolchain.cmake -DEMBEDDED_TARGET=jetson-orin \
  -DCUDA_CTK_VERSION=13.2 -DENABLE_CUTE_DSL=ALL && make -j4 && cd ..
W=~/work; B=./build/examples
$B/llm/llm_build --onnxDir $W/onnx/llm --engineDir $W/engines/llm --maxInputLen 3424 --maxKVCacheCapacity 4096 --maxBatchSize 1
$B/multimodal/visual_build --onnxDir $W/onnx/visual --engineDir $W/engines --minImageTokens 160 --maxImageTokens 2880 --maxImageTokensPerImage 192
$B/multimodal/action_build --onnxDir $W/onnx/action --engineDir $W/engines --maxBatchSize 1
# 요청 JSON은 deploy/edgellm/pack_to_request.py로 만든다 (이미지는 NAS에만 둔다)
$B/multimodal/action_inference --engineDir $W/engines/llm --multimodalEngineDir $W/engines \
  --inputFile $W/req/input.json --outputFile $W/out.json --dump-profile
tegrastats --interval 500 > $W/tegrastats.log &        # 실행 동안 RAM 기록
```

(옵션 이름은 0.12.2 문서의 `--onnx-dir` 형식과 Seeed 가이드의 `--onnxDir` 형식이 섞여 있다. `--help`로 확인한다.)

처음 확인할 순서:
1. 위 소프트웨어 버전과 가용 RAM(`free -m`).
2. 작은 모델(Qwen3-0.6B FP16)로 `llm_build`와 `llm_inference`가 도는지.
3. Alpamayo `llm_build`, `visual_build`, `action_build`가 각각 끝나는지(build 중 `tegrastats`로 RAM peak 기록, OOM이면 swap과 `--externalize-weights`).
4. 우리 eval 샘플 3개로 `action_inference` 출력의 `output_text`와 `output_trajectory`를 PyTorch bf16 결과와 비교(8절의 4200 비교와 같은 입력).
5. `--dump-profile`의 prefill, decode, action ms와 peak 메모리를 5절·4절 표와 비교.
6. 위가 되면 100개 샘플 minADE로 정확도 확인.

## 7. 위험과 열린 문제

- Orin(SM87)에서 Alpamayo의 action engine 실측 보고는 AGX Orin 1건뿐이고, Orin NX 16GB는 없다. NVIDIA의 Orin 벤치마크에는 Alpamayo가 없다(Thor만 있다).
- Alpamayo INT4는 공식 검증이 없다([#134](https://github.com/NVIDIA/TensorRT-Edge-LLM/issues/134)). attention 포함 INT4의 정확도(minADE, CoT)는 우리가 직접 재야 한다.
- INT4 AWQ quantize는 FP16 모델 전체(22GB)를 GPU에 올린다(`AlpamayoR1.from_pretrained(...).to(device)`). A5000 24GB와 서버 RAM 9GB로는 빠듯해서 expert를 떼거나 더 큰 GPU가 필요하다.
- Edge-LLM의 Alpamayo 정확도 정렬 이슈가 열려 있다([#47](https://github.com/NVIDIA/TensorRT-Edge-LLM/issues/47): prefill KV가 PyTorch와 벌어짐).
- 1.5는 NVIDIA가 지원한다고 한 시점(8월)이 지났다. 지원이 공식으로 나오면 8번 경로가 필요 없어진다.
- 메모리 여유가 1GiB 안팎이다. 입력을 늘리면(프레임, 후보 수) 바로 사라진다.

## 8. DLPC 4200에서 한 시험

CPU와 A5000으로 x86 쪽 변환 단계까지 했고, engine build와 `action_inference`는 하지 못했다. `make_r1_view.py`로 1.5를 `alpamayo_r1` 형식으로 보이게 하자 Edge-LLM 0.12.2(`7ad7470`, 서버 이미지의 torch 2.14, transformers 5.17.0)의 exporter가 코드 수정 없이 받아들였다: visual(FP16 1.07GiB)과 action expert(FP16 4.25GiB)가 ONNX로 나왔고(peak 호스트 RSS 8.3GiB), LLM은 `model_type` 거부 없이 INT4 repack과 ONNX 추적까지 갔다. INT4 LLM은 `trtedge quantize llm --quantization int4_awq`(ModelOpt 0.45.0, 128 샘플, A5000에서 약 19분)를 VLM만 Qwen3-VL 형식으로 꺼낸 체크포인트에 돌린 뒤(`make_qwen3vl_view.py`) expert를 다시 합쳐(`merge_quant_vlm.py`) export했고 성공했다(`onnx/llm` + `embedding.safetensors` 1.28GB, peak RSS 8.1GiB). 합칠 때 `hf_quant_config.json`의 `exclude_modules`에 접두어 없는 `lm_head`도 있어야 export가 통과했다(없으면 lm_head를 INT4로 오인해 "reduced vocab은 128의 배수여야 한다"로 실패). 로컬 패치는 `quantize.py`의 모델 로드에 `device_map={"": device}`를 추가해 FP16 모델을 호스트 RAM(9GB)을 거치지 않고 GPU에 바로 올리는 것 하나다. FP16 LLM 전체 export는 CPU에 약 15GB를 올려야 해서 서버 RAM 9GB로는 못 하고(모델 문제가 아니라 서버 제약), `alpamayo_r1` 패키지를 쓰는 Alpamayo 전용 quantize 경로는 transformers 4.57.1 고정이라 5.17과 충돌할 것으로 보고 쓰지 않았다. x86(sm86) C++ 빌드(TensorRT 10.16.0.72, `action_inference`, `llm_build`, `visual_build`, `action_build`, plugin)는 끝났지만, 계정 디스크 한도(edgellm/ 86GB)와 GPU 회수 때문에 engine build, `action_inference` 실행, PyTorch bf16과의 trajectory/텍스트 비교, A5000 지연·메모리 측정은 **실행하지 않았다**. 따라서 Orin 수치는 5절의 추정 그대로이고, 이 시험이 보인 것은 "1.5가 변환만으로 Edge-LLM export를 통과하고 INT4 LLM까지 ONNX가 나온다"까지다.

## 9. 도구

| 파일 | 역할 |
|---|---|
| [`deploy/edgellm/make_r1_view.py`](../deploy/edgellm/make_r1_view.py) | 1.5 체크포인트를 `alpamayo_r1` 형식으로 보이게 하는 폴더 생성 |
| [`deploy/edgellm/make_qwen3vl_view.py`](../deploy/edgellm/make_qwen3vl_view.py), [`merge_quant_vlm.py`](../deploy/edgellm/merge_quant_vlm.py) | INT4 AWQ를 일반 Qwen3-VL 경로로 돌리고 expert를 다시 합침(실행 확인됨; 합칠 때 `exclude_modules`에 접두어 없는 `lm_head`를 더해야 함) |
| [`deploy/edgellm/pack_to_request.py`](../deploy/edgellm/pack_to_request.py) | eval pack을 `action_inference` 요청 JSON과 PNG로 변환(PNG는 데이터셋 내용이라 NAS에만 둔다) |
