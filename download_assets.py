"""Download pinned generator and evaluation model before reserving a GPU."""
import json
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent
models = [
    ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"),
    ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
]
paths = {}
for model, revision in models:
    print(f"Downloading {model}", flush=True)
    paths[model] = snapshot_download(
        model, revision=revision, max_workers=4,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.tiktoken"],
    )
print(json.dumps(paths, indent=2), flush=True)
(ROOT / "data/model_snapshots.json").write_text(json.dumps(paths, indent=2) + "\n")
