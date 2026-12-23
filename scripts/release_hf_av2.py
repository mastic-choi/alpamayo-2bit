"""Upload the AV2-trained LoRA repo (PRIVATE; the coordinator flips visibility). Run on DLPC 4200 (HF_TOKEN_PATH from env.sh).
Usage: release_hf_av2.py A_DIR"""
import sys
from pathlib import Path

from huggingface_hub import HfApi

REPO = "mastic-choi/Alpamayo-1.5-10B-W2-LoRA-AV2"
a = Path(sys.argv[1])
here = Path(__file__).resolve().parent.parent
p = a / "packed"
single = {"w4": p / "w4.safetensors", "w3": p / "w3_3bit.safetensors", "w2": p / "w2.safetensors",
          "w2_down16": p / "w2_down16.safetensors"}
files = {f"{v}/model.safetensors": f for v, f in single.items()}
for v in ("deploy_mixed", "deploy_int8"):
    files.update({f"{v}/{f.name}": f for f in sorted((p / v).glob("model*.safetensors"))})
files.update({
    "lora_av2/lora_step300.safetensors": a / "runs/w2_av2/lora_step300.safetensors",
    "LICENSE": a / "models/a15/LICENSE", "NOTICE": here / "hf/av2/NOTICE", "README.md": here / "hf/av2/README.md",
})
missing = [k for k, v in files.items() if not v.exists()]
if missing:
    sys.exit(f"missing: {missing}")
api = HfApi()
api.create_repo(REPO, repo_type="model", private=True, exist_ok=True)
api.update_repo_settings(REPO, private=True)
for dest, src in files.items():
    api.upload_file(path_or_fileobj=str(src), path_in_repo=dest, repo_id=REPO, repo_type="model")
    print("uploaded", dest, src.stat().st_size, flush=True)
