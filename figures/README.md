# Figures and videos

Made by `python -m a2b.figures`, `python -m a2b.videos` and the Argoverse 2 scripts. Colors: GT black, bf16 blue, w2 red, w2+LoRA green, w3 orange, w4 purple.

| file | shows |
|---|---|
| layer_bytes.png | bytes per part (MLP, attention, embed+lm_head, vision, expert) for bf16 vs w2 |
| memory_timeline.png | allocated/reserved memory over time in the 16 GiB demo, with phases load/prefill/decode/diffusion |

Argoverse 2 figures and videos are in `videos/av2/`. Images there: Argoverse 2 (Argo AI), CC BY-NC-SA 4.0.

Figures and videos made from the NVIDIA PhysicalAI-Autonomous-Vehicles dataset are not in this repository (dataset license).

## Argoverse 2 (videos/av2)

Images: Argoverse 2 (Argo AI), CC BY-NC-SA 4.0, https://www.argoverse.org/about.html. These contain Argoverse 2 camera images (cropped, downscaled, trajectories drawn on them). Made by `python -m a2b.av2_figs` from `results/av2/`. The scenes are selected examples (hard by GT, w2 and w2+LoRA within 0.15 m of bf16), not random samples.

| file | shows |
|---|---|
| videos/av2/av2_<i>.gif | camera frames of the 1.5 s before t0, then the trajectories growing (under 1 MB each) |
