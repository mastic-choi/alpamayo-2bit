---
license: openmdw-1.1
base_model:
- nvidia/Alpamayo-1.5-10B
base_model_relation: quantized
pipeline_tag: robotics
tags:
- alpamayo
- quantization
- 2-bit
- awq
- lora
- autonomous-driving
---

# Alpamayo-1.5-10B-2bit

Low-bit version of [nvidia/Alpamayo-1.5-10B](https://huggingface.co/nvidia/Alpamayo-1.5-10B) (revision `b12f967150b28ca76775aadc89a6dcc3140041bc`): weights go from 20.6 GiB to about 4.27 GiB including the LoRA. Every quantized part is 2-bit except the MLP down projections of the language model (4-bit). [Alpamayo-1.5-10B-2bit-4bit-mixed](https://huggingface.co/mastic-choi/Alpamayo-1.5-10B-2bit-4bit-mixed) is the same recipe with a 4-bit vision encoder; no accuracy difference between the two was shown. **Not measured on a Jetson Orin yet.** Not for driving a real vehicle.

Code (MIT): https://github.com/mastic-choi/alpamayo-2bit (branch `low-bits`)

## Files

| file | content |
|---|---|
| `lora_step279.safetensors` | LoRA that restores accuracy after quantization; only fits a model with the scales below |
| `awq_scales.safetensors` | AWQ scales for the 2-bit parts |
| `spec.txt` | bits per part |
| `packed/` | the whole model in real 2/4-bit storage with the LoRA (4.27 GiB); needs no base checkpoint |

The first three files rebuild the model from the base checkpoint for the accuracy test below. `packed/` is the one to run.

## Bits

| part | bits |
|---|---|
| language model MLP | gate/up 2-bit, down 4-bit |
| language model attention, embedding, lm_head | 2-bit |
| action expert | 2-bit |
| vision encoder | 2-bit |

## Accuracy on Argoverse 2 val (100 samples, 6 candidates)

| model | minADE@6.4s | difference vs BF16 [95% CI] |
|---|---:|---:|
| BF16 | 1.934 m | |
| this model, without LoRA | 1.966 m | +0.032 [-0.321, 0.408] |
| `packed/`, BF16 compute | 1.860 m | -0.074 [-0.292, 0.136] |
| `packed/`, integer compute | 1.913 m | -0.021 [-0.248, 0.196] |

The intervals include 0: no difference from BF16 was shown. Camera layout and resolution differ from the base model's training data, so do not compare these numbers with NVIDIA's.

## Memory and speed (RTX A5000, one trajectory, PyTorch capped at 6.5 GiB)

| | BF16 compute | integer compute (`--int8 llm`) |
|---|---:|---:|
| peak memory (PyTorch) | 5.34 GiB | 5.24 GiB |
| whole process | 5.77 GiB | 5.70 GiB |
| time per request | 2.88 s | 2.31 s |
| time per request, 5 diffusion steps instead of 10 (accuracy not measured) | 2.53 s | 1.98 s |

Memory was measured over 10 samples. The original BF16 model takes 1.98 s on the same GPU, with a 21.5 GiB peak: this model saves memory, not time. The row without LoRA was measured on the unpacked form.

## How to use
```bash
huggingface-cli download mastic-choi/Alpamayo-1.5-10B-2bit --local-dir all2
huggingface-cli download nvidia/Alpamayo-1.5-10B --local-dir a15
# run the packed model
python -m a2b.compact demo --dir all2/packed --packs <your packs> --cap-gib 6.5 --int8 llm
# repeat the accuracy test
python -m a2b.evaluate run --model a15 --packs <your packs> --cond w2 --low "$(cat all2/spec.txt)" \
    --awq all2/awq_scales.safetensors --lora all2/lora_step279.safetensors --out out.jsonl
```
The packed model needs the CUDA kernel built from `kernel/gemv_lowbit.cu`. With `--int8 llm` the language model multiplies 2/4-bit weights by INT8 inputs (one scale per token); the LoRA, the vision encoder and the action expert stay in BF16. Without it everything is computed in BF16.

## License
Derived from NVIDIA's weights, under the OpenMDW License Agreement 1.1 (`LICENSE`, `NOTICE`). The LoRA and the scales were fitted on the Argoverse 2 Sensor train split, distributed under CC BY-NC-SA 4.0 ([terms](https://www.argoverse.org/about.html)): check those non-commercial terms before using or redistributing them. No Argoverse 2 data is included.
