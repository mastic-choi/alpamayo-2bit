"""eval pack -> TensorRT Edge-LLM `action_inference` 요청 JSON + 이미지 PNG.

pack의 pixel_values(Qwen3-VL processor가 만든 bf16 patch)를 거꾸로 풀어 모델이 실제로 본 해상도(576x320)의
PNG를 만든다. 이 해상도는 Edge-LLM visual engine의 min/max pixels 범위(163,840~196,608) 안이라 다시
resize되지 않는다. 텍스트(카메라 이름, frame 번호, 프롬프트)는 pack의 input_ids를 decode해 그대로 옮긴다.
PNG는 PhysicalAI-AV 데이터라 NAS에만 두고 git에 올리지 않는다.

1.5 환경(alpamayo1.5 venv, PYTHONPATH=repo 루트)에서 CPU로 돈다:
  python deploy/edgellm/pack_to_request.py --model $M --packs packs/eval --n 3 --out edgellm/req3 \
      [--temperature 1.0 --top-k 1]
출력: <out>/input.json, <out>/img/<clip>_<t0>_<i>.png, <out>/gt.json (minADE 계산용)
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from a2b.data import get_processor, load_pack

M, TP, PS, C = 2, 2, 16, 3  # merge size, temporal patch, patch size, channels
FWD = (0, 3, 6, 4, 7, 2, 1, 5, 8)  # processor: (t,tp,C,h/m,m,ps,w/m,m,ps) -> (t,h/m,w/m,m,m,C,tp,ps,ps)
IMG = r"<\|vision_start\|>(?:<\|image_pad\|>)+<\|vision_end\|>"
HIST = r"<\|traj_history_start\|>(?:<\|traj_history\|>)+<\|traj_history_end\|>"


def unpatch(pv: torch.Tensor, grid: tuple[int, int, int]) -> np.ndarray:
    """pv [t*h*w, 1536] (mean=std=0.5 normalized) -> uint8 [H, W, 3]."""
    t, h, w = grid
    x = pv.float().reshape(t, h // M, w // M, M, M, C, TP, PS, PS)
    x = x.permute(*np.argsort(FWD).tolist())[:, 0]  # (t, C, h/m, m, ps, w/m, m, ps); temporal copies are equal
    x = x.reshape(t, C, h * PS, w * PS)[0]
    return ((x * 0.5 + 0.5).clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()


def build_request(pack: dict, text: str, img_dir: Path, tag: str) -> list[dict]:
    m = re.fullmatch(r"<\|im_start\|>system\n(.*?)<\|im_end\|>\n<\|im_start\|>user\n(.*)<\|im_end\|>\n"
                     r"<\|im_start\|>assistant\n(.*)", text, re.S)
    assert m, text[:200]
    system, user, assistant = m.groups()
    assert assistant == "<|cot_start|>", assistant  # Edge-LLM omits it; the model emits it (issue #278)
    grids = pack["tokenized_data"]["image_grid_thw"].tolist()
    pv = pack["tokenized_data"]["pixel_values"]
    hist = pack["ego_history_xyz"].reshape(-1, 3).tolist()
    content, img_i, off = [], 0, 0
    for part in re.split(f"({IMG}|{HIST})", user):
        if not part:
            continue
        if re.fullmatch(IMG, part):
            g = grids[img_i]
            n = g[0] * g[1] * g[2]
            path = img_dir / f"{tag}_{img_i:02d}.png"
            Image.fromarray(unpatch(pv[off:off + n], tuple(g))).save(path)
            off += n
            img_i += 1
            content.append({"type": "image", "image": str(path)})
        elif re.fullmatch(HIST, part):
            assert part.count("<|traj_history|>") == 3 * len(hist)
            content.append({"type": "trajectory", "trajectory": hist})
        else:
            content.append({"type": "text", "text": part})
    assert off == pv.shape[0], (off, pv.shape)
    return [{"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": content}]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--packs", required=True)
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=1)
    p.add_argument("--max-generate-length", type=int, default=128)
    a = p.parse_args()
    tok = get_processor(a.model).tokenizer
    img_dir = a.out / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    reqs, gt = [], {}
    for f in sorted(Path(a.packs).glob("*.safetensors"))[a.skip:a.skip + a.n]:
        pack = load_pack(f)
        tag = f.stem
        ids = pack["tokenized_data"]["input_ids"][0]
        text = tok.decode(ids, skip_special_tokens=False)
        reqs.append({"id": tag, "messages": build_request(pack, text, img_dir, tag)})
        gt[tag] = {"gt_xy": pack["ego_future_xyz"].reshape(-1, 3)[:, :2].tolist(),
                   "ego_history_xyz": pack["ego_history_xyz"].reshape(-1, 3).tolist(),
                   "ego_history_rot": pack["ego_history_rot"].reshape(-1, 3, 3).tolist(),
                   "n_tokens": int(ids.numel())}
    doc = {"batch_size": 1, "temperature": a.temperature, "top_p": 1.0, "top_k": a.top_k,
           "max_generate_length": a.max_generate_length, "requests": reqs}
    (a.out / "input.json").write_text(json.dumps(doc))
    (a.out / "gt.json").write_text(json.dumps(gt))
    print(f"{len(reqs)} requests -> {a.out}")


if __name__ == "__main__":
    main()
