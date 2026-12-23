# Figures and videos

Made by `python -m a2b.figures`, `python -m a2b.videos` and the Argoverse 2 scripts. Colors: GT black, bf16 blue, w2 red, w2+LoRA green, w3 orange, w4 purple.

| file | shows |
|---|---|
| layer_bytes.png | bytes per part (MLP, attention, embed+lm_head, vision, expert) for bf16 vs w2 |
| memory_bars.png | weight memory per condition with 16/24 GiB lines and the measured 16 GiB demo peak; bf16 OOM at 16 GiB |
| memory_timeline.png | allocated/reserved memory over time in the 16 GiB demo, with phases load/prefill/decode/diffusion |

Argoverse 2 figures and videos are in `figures/av2/` and `videos/av2/`. Images there: Argoverse 2 (Argo AI), CC BY-NC-SA 4.0.

Figures and videos made from the NVIDIA PhysicalAI-Autonomous-Vehicles dataset are not in this repository (dataset license).

## Argoverse 2 (figures/av2, videos/av2)

Images: Argoverse 2 (Argo AI), CC BY-NC-SA 4.0, https://www.argoverse.org/about.html. These contain Argoverse 2 camera images (cropped, downscaled, trajectories drawn on them). Made by `python -m a2b.av2_figs` from `results/av2/`. The scenes are selected examples (hard by GT, w2 and w2+LoRA within 0.15 m of bf16), not random samples.

| file | shows |
|---|---|
| figures/av2/av2_grid.png | the 6 selected scenes on ring_front_center with GT, bf16, w2 and w2+LoRA trajectories |
| figures/av2/av2_bev_grid.png | the same scenes from above, all 6 candidates per condition |
| figures/av2/av2_minade.png | mean minADE@6.4s with 95% CI on all 100 samples and on the hard subset |
| videos/av2/av2_<i>.gif | camera frames of the 1.5 s before t0, then the trajectories growing (under 1 MB each) |
