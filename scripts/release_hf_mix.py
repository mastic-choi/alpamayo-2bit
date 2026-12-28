"""Upload the LoRA, AWQ scales and packed folder of a healed low-bit model (public). Run on DLPC in the code folder.
Usage: HF_ENDPOINT=https://huggingface.co HF_TOKEN_PATH=~/.cache/huggingface/token release_hf_mix.py MODEL_DIR [--all2] [--check]   (default: the 2/4-bit mix)"""
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi
from safetensors import safe_open

name, run, repo = ("all2", "all2", "Alpamayo-1.5-10B-2bit") if "--all2" in sys.argv else ("mix", "combo", "Alpamayo-1.5-10B-2bit-4bit-mixed")
REPO = f"mastic-choi/{repo}"
files = {
    "lora_step279.safetensors": Path(f"runs/{run}/lora_step279.safetensors"),
    "awq_scales.safetensors": Path("runs/awq/scales.safetensors"),
    "spec.txt": Path(f"runs/{run}/spec.txt"),
    "LICENSE": Path(sys.argv[1]) / "LICENSE",
    "NOTICE": Path(f"hf/{name}/NOTICE"),
    "README.md": Path(f"hf/{name}/README.md"),
}
files.update({f"packed/{f.relative_to(f'compact/{name}')}": f for f in sorted(Path(f"compact/{name}").rglob("*")) if f.is_file()})
cfg = json.loads(files.pop("packed/config.json").read_text())
cfg["vlm_name_or_path"] = "vlm"  # a path on our server; the loader uses the vlm folder
for dest, src in files.items():
    print(dest, src.stat().st_size)  # a missing file stops here, before anything is public
    if src.suffix == ".safetensors":
        with safe_open(src, "pt") as f:
            print("  tensors", len(f.keys()), "metadata", f.metadata())
if "--check" not in sys.argv:
    api = HfApi()
    api.create_repo(REPO, repo_type="model", private=False, exist_ok=True)
    api.upload_file(path_or_fileobj=json.dumps(cfg, indent=2).encode(), path_in_repo="packed/config.json", repo_id=REPO, repo_type="model")
    for dest, src in files.items():
        api.upload_file(path_or_fileobj=str(src), path_in_repo=dest, repo_id=REPO, repo_type="model")
        print("uploaded", dest, flush=True)
