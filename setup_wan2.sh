#!/usr/bin/env bash
set -euo pipefail

# Setup script for running ComfyUI + Wan 2.1 / Wan 2.2 on a Linux NVIDIA GPU box.
# Runs VRAM preflight before cloning or downloading checkpoints.

COMFY_DIR="${COMFY_DIR:-$HOME/ComfyUI}"
MODEL_PRESET="${MODEL_PRESET:-wan2.1-14b}"
PRECISION="${PRECISION:-fp8}"
WIDTH="${WIDTH:-1280}"
HEIGHT="${HEIGHT:-720}"
FRAMES="${FRAMES:-81}"

echo "==> Checking NVIDIA GPU"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Run this script on a CUDA GPU instance." >&2
  exit 1
fi

VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
VRAM_GB="$(python3 -c "print(round(${VRAM_MIB} / 1024.0, 1))")"
echo "Detected GPU VRAM: ${VRAM_GB} GB"

echo "==> Running VRAM preflight for ${MODEL_PRESET} (${PRECISION}, ${WIDTH}x${HEIGHT}x${FRAMES})"
python3 "$(dirname "$0")/vram_preflight.py" \
  --model "${MODEL_PRESET}" \
  --precision "${PRECISION}" \
  --width "${WIDTH}" \
  --height "${HEIGHT}" \
  --frames "${FRAMES}" \
  --tiled-vae \
  --available-vram-gb "${VRAM_GB}"

if [ ! -d "${COMFY_DIR}" ]; then
  echo "==> Cloning ComfyUI into ${COMFY_DIR}"
  git clone --depth=1 https://github.com/Comfy-Org/ComfyUI.git "${COMFY_DIR}"
fi

cd "${COMFY_DIR}"
python3 -m pip install -r requirements.txt

mkdir -p models/diffusion_models models/text_encoders models/vae

cat <<'EOF'

Setup complete.
Next steps:
1. Place Wan checkpoints into:
   - models/diffusion_models/ (e.g. wan2.1_t2v_14B_fp8_e4m3fn.safetensors)
   - models/text_encoders/    (e.g. umt5_xxl_fp8_e4m3fn_scaled.safetensors)
   - models/vae/              (e.g. wan_2.1_vae.safetensors)
2. Start ComfyUI headlessly:
   python3 main.py --listen 0.0.0.0 --port 8188
3. Submit a job from another terminal:
   python3 wan2_api_client.py --server http://127.0.0.1:8188 --prompt "A cinematic drone shot over misty pine mountains at sunrise"
EOF
