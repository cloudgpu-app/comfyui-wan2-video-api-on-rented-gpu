#!/usr/bin/env python3
"""VRAM preflight estimator for Wan 2.1 / Wan 2.2 video generation in ComfyUI.

Pure Python standard library (zero external dependencies). Estimates peak GPU
memory across diffusion weights, umt5_xxl text encoder, latent tensor, and 3D
VAE decoding (comparing full decode vs. VAEDecodeTiled) before downloading
multi-gigabyte checkpoints.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_b: float
    default_precisions: Tuple[str, ...]
    notes: str


MODELS: Dict[str, ModelSpec] = {
    "wan2.1-1.3b": ModelSpec(
        name="Wan 2.1 T2V 1.3B",
        params_b=1.3,
        default_precisions=("fp16", "fp8"),
        notes="480p-friendly lightweight DiT; fits comfortably on 24 GB GPUs.",
    ),
    "wan2.1-14b": ModelSpec(
        name="Wan 2.1 T2V / I2V 14B",
        params_b=14.0,
        default_precisions=("fp8", "fp16"),
        notes="480p/720p flagship; FP8 + VAEDecodeTiled recommended under 48 GB.",
    ),
    "wan2.2-ti2v-5b": ModelSpec(
        name="Wan 2.2 TI2V 5B",
        params_b=5.0,
        default_precisions=("bf16", "fp8"),
        notes="Dense 5B model with high-compression 3D VAE for 720p generation.",
    ),
    "wan2.2-14b-moe": ModelSpec(
        name="Wan 2.2 A14B MoE (high + low noise experts)",
        params_b=27.0,
        default_precisions=("fp8", "bf16"),
        notes="Dual-expert MoE (~27B total params); offloading between stages reduces peak.",
    ),
}

BYTES_PER_PARAM: Dict[str, float] = {
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "q4": 0.55,
}

TEXT_ENCODER_GB: Dict[str, float] = {
    "fp8": 5.1,
    "fp16": 9.8,
    "offload": 0.0,
}

GPU_TIERS: List[Tuple[str, float, str]] = [
    ("RTX 3090", 24.0, "https://cloudgpu.app/rent-rtx-3090?utm_source=github&utm_medium=github&utm_campaign=v4"),
    ("RTX 4090", 24.0, "https://cloudgpu.app/rent-rtx-4090?utm_source=github&utm_medium=github&utm_campaign=v4"),
    ("RTX 5090", 32.0, "https://cloudgpu.app/rent-rtx-5090?utm_source=github&utm_medium=github&utm_campaign=v4"),
    ("RTX 4090 48GB", 48.0, "https://cloudgpu.app/rent-rtx-4090-48gb?utm_source=github&utm_medium=github&utm_campaign=v4"),
    ("L40S", 48.0, "https://cloudgpu.app/rent-l40s?utm_source=github&utm_medium=github&utm_campaign=v4"),
    ("A100 80GB", 80.0, "https://cloudgpu.app/rent-a100-80gb?utm_source=github&utm_medium=github&utm_campaign=v4"),
    ("H100 80GB", 80.0, "https://cloudgpu.app/rent-h100?utm_source=github&utm_medium=github&utm_campaign=v4"),
]


@dataclass
class PreflightResult:
    model: str
    precision: str
    width: int
    height: int
    frames: int
    tiled_vae: bool
    tile_size: int
    text_encoder_mode: str
    weights_gb: float
    text_encoder_gb: float
    sampling_activations_gb: float
    vae_decode_peak_gb: float
    runtime_overhead_gb: float
    peak_vram_gb: float
    untiled_vae_peak_gb: float
    tiled_vae_savings_gb: float
    recommended_gpus: List[str]
    warnings: List[str]


def estimate_vram(
    model_key: str,
    precision: str = "fp8",
    width: int = 1280,
    height: int = 720,
    frames: int = 81,
    tiled_vae: bool = True,
    tile_size: int = 256,
    text_encoder_mode: str = "offload",
    stage_offload_moe: bool = True,
) -> PreflightResult:
    if model_key not in MODELS:
        raise ValueError(f"Unknown model '{model_key}'. Choose from: {', '.join(MODELS)}")
    if precision not in BYTES_PER_PARAM:
        raise ValueError(f"Unknown precision '{precision}'. Choose from: {', '.join(BYTES_PER_PARAM)}")
    if text_encoder_mode not in TEXT_ENCODER_GB:
        raise ValueError(f"Unknown text encoder mode '{text_encoder_mode}'. Choose from: {', '.join(TEXT_ENCODER_GB)}")
    if width < 256 or height < 256 or frames < 1:
        raise ValueError("width/height must be >= 256 and frames >= 1.")

    spec = MODELS[model_key]
    effective_params_b = spec.params_b
    if model_key == "wan2.2-14b-moe" and stage_offload_moe:
        # ComfyUI loads one 14B noise-stage expert at a time when offloading is enabled.
        effective_params_b = 14.3

    weights_gb = round(effective_params_b * BYTES_PER_PARAM[precision], 2)
    te_gb = TEXT_ENCODER_GB[text_encoder_mode]

    # Spatial-temporal factor relative to 832x480x81 (~32.3M pixel-frames).
    pixel_frames = width * height * frames
    rel_scale = pixel_frames / (832 * 480 * 81)

    # Diffusion sampling activation & KV/attention buffers.
    sampling_act_gb = round(1.8 + 2.4 * (rel_scale ** 0.85), 2)

    # 3D VAE decoding spike: untiled scales aggressively with spatial x temporal volume;
    # VAEDecodeTiled caps spatial tile footprint while keeping temporal overlap bounded.
    untiled_vae_gb = round(3.2 + 5.6 * rel_scale, 2)
    tile_factor = max(0.35, min(1.0, (tile_size / 512.0) ** 1.3))
    tiled_vae_gb = round(2.1 + 1.6 * tile_factor * (frames / 81.0), 2)
    vae_gb = tiled_vae_gb if tiled_vae else untiled_vae_gb

    runtime_overhead_gb = round(1.2 + 0.05 * weights_gb, 2)

    # Peak occurs either during diffusion sampling or during 3D VAE decode (if diffusion stays resident).
    sampling_peak = weights_gb + te_gb + sampling_act_gb + runtime_overhead_gb
    decode_peak_resident = weights_gb + vae_gb + runtime_overhead_gb
    peak_vram_gb = round(max(sampling_peak, decode_peak_resident), 2)

    untiled_decode_peak = weights_gb + untiled_vae_gb + runtime_overhead_gb
    untiled_total = round(max(sampling_peak, untiled_decode_peak), 2)
    savings = round(max(0.0, untiled_total - peak_vram_gb), 2)

    warnings: List[str] = []
    if not tiled_vae and (width * height >= 1280 * 720 or frames >= 65):
        warnings.append(
            "Untiled 3D VAE decode at 720p or >=65 frames commonly triggers CUDA OOM or model eviction; enable --tiled-vae."
        )
    if (frames - 1) % 4 != 0:
        warnings.append(
            f"Wan 3D VAE expects frame counts of 4k+1 (e.g. 49, 65, 81); got {frames}."
        )
    if text_encoder_mode != "offload" and peak_vram_gb > 24.0:
        warnings.append(
            "Keeping umt5_xxl resident on GPU alongside the DiT adds 5–10 GB; ComfyUI default text-encoder offload avoids this."
        )

    recommended = [
        f"{name} ({int(vram)} GB)" for name, vram, _ in GPU_TIERS if vram >= peak_vram_gb + 1.5
    ]

    return PreflightResult(
        model=model_key,
        precision=precision,
        width=width,
        height=height,
        frames=frames,
        tiled_vae=tiled_vae,
        tile_size=tile_size,
        text_encoder_mode=text_encoder_mode,
        weights_gb=weights_gb,
        text_encoder_gb=te_gb,
        sampling_activations_gb=sampling_act_gb,
        vae_decode_peak_gb=vae_gb,
        runtime_overhead_gb=runtime_overhead_gb,
        peak_vram_gb=peak_vram_gb,
        untiled_vae_peak_gb=untiled_total,
        tiled_vae_savings_gb=savings,
        recommended_gpus=recommended,
        warnings=warnings,
    )


def format_report(res: PreflightResult, available_vram_gb: Optional[float] = None) -> str:
    lines = [
        f"Model:               {res.model} ({MODELS[res.model].name})",
        f"Precision:           {res.precision}",
        f"Resolution / Frames: {res.width}x{res.height} x {res.frames} frames",
        f"3D VAE Mode:         {'VAEDecodeTiled (tile=' + str(res.tile_size) + ')' if res.tiled_vae else 'Untiled VAEDecode'}",
        f"Text Encoder:        {res.text_encoder_mode}",
        "-" * 56,
        f"Diffusion weights:   {res.weights_gb:6.2f} GB",
        f"Text encoder (GPU):  {res.text_encoder_gb:6.2f} GB",
        f"Sampling activation: {res.sampling_activations_gb:6.2f} GB",
        f"3D VAE decode peak:  {res.vae_decode_peak_gb:6.2f} GB",
        f"Runtime overhead:    {res.runtime_overhead_gb:6.2f} GB",
        "-" * 56,
        f"Estimated peak VRAM: {res.peak_vram_gb:6.2f} GB",
    ]
    if res.tiled_vae and res.tiled_vae_savings_gb > 0:
        lines.append(
            f"Untiled peak VRAM:   {res.untiled_vae_peak_gb:6.2f} GB (VAEDecodeTiled saves ~{res.tiled_vae_savings_gb:.2f} GB)"
        )
    if available_vram_gb is not None:
        headroom = round(available_vram_gb - res.peak_vram_gb, 2)
        status = "PASS" if headroom >= 1.5 else ("TIGHT" if headroom >= 0.0 else "FAIL (likely OOM)")
        lines.append(f"Target GPU ({available_vram_gb:.1f} GB): {status} (headroom: {headroom:+.2f} GB)")
    lines.append(
        "Matching single GPUs: "
        + (", ".join(res.recommended_gpus) if res.recommended_gpus else "None in single-GPU table (lower resolution/precision)")
    )
    if res.warnings:
        lines.append("Warnings:")
        for w in res.warnings:
            lines.append(f"  - {w}")
    lines.append(
        "LLM VRAM estimator:  https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4"
    )
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Estimate peak VRAM for Wan 2.1 / Wan 2.2 video generation in ComfyUI."
    )
    parser.add_argument("--model", default="wan2.1-14b", choices=sorted(MODELS.keys()))
    parser.add_argument("--precision", default="fp8", choices=sorted(BYTES_PER_PARAM.keys()))
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--tiled-vae", dest="tiled_vae", action="store_true", default=True)
    parser.add_argument("--no-tiled-vae", dest="tiled_vae", action="store_false")
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--text-encoder", default="offload", choices=sorted(TEXT_ENCODER_GB.keys()))
    parser.add_argument("--available-vram-gb", type=float, default=None)
    parser.add_argument("--json", action="store_true", help="Print JSON output.")
    args = parser.parse_args(argv)

    res = estimate_vram(
        model_key=args.model,
        precision=args.precision,
        width=args.width,
        height=args.height,
        frames=args.frames,
        tiled_vae=args.tiled_vae,
        tile_size=args.tile_size,
        text_encoder_mode=args.text_encoder,
    )
    if args.json:
        print(json.dumps(asdict(res), indent=2))
    else:
        print(format_report(res, available_vram_gb=args.available_vram_gb))

    if args.available_vram_gb is not None and res.peak_vram_gb > args.available_vram_gb:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
