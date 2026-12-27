"""Upload the LoRA and AWQ scales of the healed 2/4-bit mix (public). Run on DLPC in the code folder.
Usage: HF_ENDPOINT=https://huggingface.co HF_TOKEN_PATH=~/.cache/huggingface/token release_hf_mix.py MODEL_DIR [--check]"""
import sys
from pathlib import Path

from huggingface_hub import HfApi
from safetensors import safe_open

REPO = "mastic-choi/Alpamayo-1.5-10B-2bit-4bit-mixed"
files = {
    "lora_step279.safetensors": Path("runs/combo/lora_step279.safetensors"),
    "awq_scales.safetensors": Path("runs/awq/scales.safetensors"),
    "spec.txt": Path("runs/combo/spec.txt"),
    "LICENSE": Path(sys.argv[1]) / "LICENSE",
    "NOTICE": Path("hf/mix/NOTICE"),
    "README.md": Path("hf/mix/README.md"),
}
for dest, src in files.items():
    print(dest, src.stat().st_size)  # a missing file stops here, before anything is public
    if src.suffix == ".safetensors":
        with safe_open(src, "pt") as f:
            print("  tensors", len(f.keys()), "metadata", f.metadata())
if "--check" not in sys.argv:
    api = HfApi()
    api.create_repo(REPO, repo_type="model", private=False, exist_ok=True)
    for dest, src in files.items():
        api.upload_file(path_or_fileobj=str(src), path_in_repo=dest, repo_id=REPO, repo_type="model")
        print("uploaded", dest, flush=True)
