# ComfyUI + Wan 2.1 / Wan 2.2 Video API on a Rented GPU

[![CI](https://github.com/cloudgpu-app/comfyui-wan2-video-api-on-rented-gpu/actions/workflows/ci.yml/badge.svg)](https://github.com/cloudgpu-app/comfyui-wan2-video-api-on-rented-gpu/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Zero-dependency Python scripts for running **Wan 2.1 (1.3B / 14B)** and **Wan 2.2 (TI2V-5B / A14B MoE)** video generation headlessly through the ComfyUI HTTP API on a Linux NVIDIA GPU — with a **3D VAE Tiling VRAM preflight CLI** so you can check GPU memory fit before downloading multi-gigabyte checkpoints.

We're the CloudGPU team. Every script here works on any Linux machine with a CUDA GPU; if you need an on-demand GPU for 480p/720p video batches, see our [ComfyUI GPU rental guide](https://cloudgpu.app/rent-gpu-for-comfyui?utm_source=github&utm_medium=github&utm_campaign=v4), [ComfyUI template](https://cloudgpu.app/templates/comfyui?utm_source=github&utm_medium=github&utm_campaign=v4), and [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, stops when destroyed; live GPU availability at [`/deploy`](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).

## What's Included

- **`vram_preflight.py`** — Pure-stdlib CLI that estimates peak VRAM across diffusion weights, `umt5_xxl` text encoder offload modes, sampling activations, and untiled vs. `VAEDecodeTiled` 3D VAE decoding. Returns exit code `2` if the target GPU is below peak requirements.
- **`wan2_api_client.py`** — Pure-stdlib headless ComfyUI API client that constructs a validated Wan 2.1 / Wan 2.2 workflow graph (`VAEDecodeTiled` enabled by default), supports `--dry-run` graph inspection, submits to `/prompt`, polls `/history/{prompt_id}`, and downloads outputs from `/view`.
- **`setup_wan2.sh`** — Linux setup script that detects local VRAM via `nvidia-smi`, runs `vram_preflight.py` first, and prepares ComfyUI model directories.
- **`tests/test_wan2_kit.py`** — Standard-library unit tests covering 3D VAE tiling savings, `4k+1` frame checks, workflow graph reference validation, and a mocked `/prompt` -> `/history` -> `/view` round trip.

## Quick Start

### 1. Run VRAM Preflight Before Renting or Downloading Weights

```bash
# Check Wan 2.1 14B FP8 at 1280x720 x 81 frames with VAEDecodeTiled
python3 vram_preflight.py \
  --model wan2.1-14b \
  --precision fp8 \
  --width 1280 \
  --height 720 \
  --frames 81 \
  --tiled-vae

# Compare against untiled 3D VAE decode
python3 vram_preflight.py \
  --model wan2.1-14b \
  --precision fp8 \
  --width 1280 \
  --height 720 \
  --frames 81 \
  --no-tiled-vae
```

### 2. Inspect a Validated Headless ComfyUI Workflow (`--dry-run`)

```bash
python3 wan2_api_client.py \
  --preset wan2.1-14b \
  --width 832 \
  --height 480 \
  --frames 81 \
  --prompt "A slow cinematic tracking shot through a sunlit bamboo forest" \
  --dry-run
```

### 3. Submit a Job to a Running ComfyUI Server

```bash
export COMFYUI_SERVER_URL="http://127.0.0.1:8188"
python3 wan2_api_client.py \
  --preset wan2.1-14b \
  --width 1280 \
  --height 720 \
  --frames 81 \
  --prompt "A slow cinematic tracking shot through a sunlit bamboo forest" \
  --out-dir ./outputs
```

## Choosing a GPU Tier

| Workload | Suggested GPU Tier | CloudGPU Page |
|---|---|---|
| Wan 2.1 1.3B (480p / 720p) | 24 GB (`RTX 4090` / `RTX 3090`) | [Rent RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=github&utm_medium=github&utm_campaign=v4) |
| Wan 2.1 14B FP8 (480p / 720p + `VAEDecodeTiled`) | 32 GB (`RTX 5090`) or 48 GB (`RTX 4090 48GB` / `L40S`) | [Rent RTX 5090](https://cloudgpu.app/rent-rtx-5090?utm_source=github&utm_medium=github&utm_campaign=v4) · [Rent RTX 4090 48GB](https://cloudgpu.app/rent-rtx-4090-48gb?utm_source=github&utm_medium=github&utm_campaign=v4) · [Rent L40S](https://cloudgpu.app/rent-l40s?utm_source=github&utm_medium=github&utm_campaign=v4) |
| Wan 2.1 14B FP16 or high-frame 720p batches | 48 GB–80 GB (`L40S` / `A100 80GB` / `H100`) | [Rent A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=github&utm_medium=github&utm_campaign=v4) · [Rent H100](https://cloudgpu.app/rent-h100?utm_source=github&utm_medium=github&utm_campaign=v4) |

Also sizing LLM inference or fine-tuning workloads? Try our free, no-signup [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) covering 100 models (with per-model pages such as [DeepSeek-R1](https://cloudgpu.app/vram/deepseek-r1?utm_source=github&utm_medium=github&utm_campaign=v4) and [Qwen3-32B](https://cloudgpu.app/vram/qwen3-32b?utm_source=github&utm_medium=github&utm_campaign=v4)).

Current rates: [`https://cloudgpu.app/pricing`](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4). Live availability: [`https://cloudgpu.app/deploy`](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4).

## Common 3D VAE & OOM Troubleshooting

1. **CUDA OOM right after sampling finishes (during VAE decode):** Switch `VAEDecode` to `VAEDecodeTiled` (`--tiled-vae`, default here) and keep `--tile-size 256` with `temporal_size 64`.
2. **Invalid frame length errors:** Wan's 3D causal VAE requires `frames = 4k + 1` (for example `49`, `65`, `81`). Both `vram_preflight.py` and `wan2_api_client.py` check this before submitting.
3. **Repeated model eviction on 24 GB GPUs:** Keep `umt5_xxl` text encoder offloading enabled (ComfyUI default) and use FP8 diffusion weights (`wan2.1_t2v_14B_fp8_e4m3fn.safetensors`), or move to a 32 GB / 48 GB GPU.

## Running Tests Locally

```bash
python3 -m unittest discover -s tests -v
```

## License

MIT
