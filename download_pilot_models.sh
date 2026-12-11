#!/usr/bin/env bash
# Download the models for the study 039 pilot into this project's models/ folder,
# using a temporary virtual environment that is removed when the script exits.
#
# Usage:  bash download_pilot_models.sh
#
# Models (each lands in models/<name>):
#   HuggingFaceTB/SmolLM2-135M-Instruct      smallest pilot model
#   HuggingFaceTB/SmolLM2-360M-Instruct      main pilot model
#   Qwen/Qwen2.5-0.5B-Instruct               bottom rung of the full study's size ladder (optional)
#   sentence-transformers/all-MiniLM-L6-v2   frozen text encoder for the monitor
#
# Only *.json, *.safetensors and *.txt files are fetched, which skips the extra
# export formats (ONNX and so on) that some of these repositories carry.

set -euo pipefail

# Run from the project folder, wherever the script is called from.
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

# Temporary environment outside the project folder, so it never syncs to Dropbox.
VENV_DIR="$(mktemp -d "${TMPDIR:-/tmp}/hf_dl_venv.XXXXXX")"
cleanup() { rm -rf "$VENV_DIR"; }
trap cleanup EXIT

echo "Creating temporary environment in $VENV_DIR"
python3 -m venv "$VENV_DIR"
"$VENV_DIR/bin/pip" install --quiet --upgrade pip huggingface_hub

mkdir -p models
"$VENV_DIR/bin/python" - <<'EOF'
from huggingface_hub import snapshot_download

REPOS = [
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "sentence-transformers/all-MiniLM-L6-v2",
]
for repo in REPOS:
    target = "models/" + repo.split("/")[1]
    print(f"Downloading {repo} -> {target}", flush=True)
    snapshot_download(repo, local_dir=target,
                      allow_patterns=["*.json", "*.safetensors", "*.txt"])
print("Done.")
EOF

echo
echo "Downloaded model folders:"
du -sh models/SmolLM2-135M-Instruct models/SmolLM2-360M-Instruct \
       models/Qwen2.5-0.5B-Instruct models/all-MiniLM-L6-v2
echo "Temporary environment removed on exit."
