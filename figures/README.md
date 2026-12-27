# Figures and videos

Charts: `python -m a2b.readme_figs` from `results/` (no camera pixels).

| file | shows |
|---|---|
| size_accuracy.png | weight size and minADE@6.4s of each model on 100 Argoverse 2 scenes |
| layer_bytes.png | bytes per part (MLP, attention, embed+lm_head, vision, expert) |
| awq_effect.png | error added by making one part 2-bit, with and without AWQ |
| memory_timeline.png | memory while the packed model loads and answers 3 requests under a 6.5 GiB limit |

Videos: `python -m a2b.worst video`, turned into GIFs with ffmpeg. They contain camera images from [Argoverse 2](https://www.argoverse.org/about.html) (Argo AI), CC BY-NC-SA 4.0, downscaled, with trajectories drawn on them.

| file | shows |
|---|---|
| videos/av2/random_1.gif, random_2.gif | the first two of 30 randomly drawn scenes, not selected |
| videos/av2/worst.gif | the scene where the new mix lost the most against the original, out of 100 |

Figures and videos made from the NVIDIA PhysicalAI-Autonomous-Vehicles dataset are not in this repository (dataset license).
