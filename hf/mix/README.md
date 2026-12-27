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

# Alpamayo-1.5-10B-2bit-4bit-mixed

Low-bit version of [nvidia/Alpamayo-1.5-10B](https://huggingface.co/nvidia/Alpamayo-1.5-10B) (revision `b12f967150b28ca76775aadc89a6dcc3140041bc`): weights go from 20.6 GiB to about 4.35 GiB including the LoRA. **Not measured on a Jetson Orin yet.** Not for driving a real vehicle.

Code (MIT): https://github.com/mastic-choi/alpamayo-2bit

## Files

| file | content |
|---|---|
| `lora_step279.safetensors` | LoRA that restores accuracy after quantization; only fits a model with the scales below |
| `awq_scales.safetensors` | AWQ scales for the 2-bit parts |
| `spec.txt` | bits per part |

This first upload has no weights: the code quantizes the base checkpoint with these files. A packed model follows after a memory test.

## Bits

| part | bits |
|---|---|
| language model MLP | gate/up 2-bit, down 4-bit |
| language model attention, embedding, lm_head | 2-bit |
| action expert | 2-bit |
| vision encoder | 4-bit |

## Accuracy on Argoverse 2 val (100 samples, 6 candidates)

| model | minADE@6.4s | difference vs BF16 [95% CI] |
|---|---:|---:|
| BF16 | 1.934 m | |
| this model, without LoRA | 1.925 m | -0.008 [-0.264, 0.231] |
| this model | 1.864 m | -0.070 [-0.278, 0.142] |

The intervals include 0: no difference from BF16 was shown. Camera layout and resolution differ from the base model's training data, so do not compare these numbers with NVIDIA's.

## How to use
```bash
huggingface-cli download mastic-choi/Alpamayo-1.5-10B-2bit-4bit-mixed --local-dir mix
huggingface-cli download nvidia/Alpamayo-1.5-10B --local-dir a15
python -m a2b.evaluate run --model a15 --packs <your packs> --cond w2 --low "$(cat mix/spec.txt)" \
    --awq mix/awq_scales.safetensors --lora mix/lora_step279.safetensors --out out.jsonl
```
This command checks accuracy; it does not run in the small memory size. Only the weights are low-bit, the computation is still BF16, so it is not faster.

## License
Derived from NVIDIA's weights, under the OpenMDW License Agreement 1.1 (`LICENSE`, `NOTICE`). The LoRA and the scales were fitted on the Argoverse 2 Sensor train split, distributed under CC BY-NC-SA 4.0 ([terms](https://www.argoverse.org/about.html)): check those non-commercial terms before using or redistributing them. No Argoverse 2 data is included.
