#!/usr/bin/env python3
"""Headless ComfyUI API client for Wan 2.1 / Wan 2.2 video generation.

Uses only the Python standard library (urllib + json + argparse). Builds a
validated Wan video workflow graph with VAEDecodeTiled enabled by default,
supports --dry-run inspection, submits jobs to /prompt, polls /history, and
downloads rendered video outputs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_CHECKPOINTS = {
    "wan2.1-1.3b": {
        "unet": "wan2.1_t2v_1.3B_bf16.safetensors",
        "clip": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "vae": "wan_2.1_vae.safetensors",
        "weight_dtype": "default",
    },
    "wan2.1-14b": {
        "unet": "wan2.1_t2v_14B_fp8_e4m3fn.safetensors",
        "clip": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "vae": "wan_2.1_vae.safetensors",
        "weight_dtype": "fp8_e4m3fn",
    },
    "wan2.2-ti2v-5b": {
        "unet": "wan2.2_ti2v_5B_fp16.safetensors",
        "clip": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "vae": "wan2.2_vae.safetensors",
        "weight_dtype": "default",
    },
}


def build_wan_workflow(
    prompt: str,
    negative_prompt: str = "blurry, low quality, distorted motion, watermark, static frame",
    model_preset: str = "wan2.1-14b",
    width: int = 832,
    height: int = 480,
    frames: int = 81,
    steps: int = 25,
    cfg: float = 6.0,
    seed: int = 42,
    fps: int = 16,
    tiled_vae: bool = True,
    tile_size: int = 256,
    temporal_size: int = 64,
    filename_prefix: str = "wan2_video",
) -> Dict[str, Any]:
    if model_preset not in DEFAULT_CHECKPOINTS:
        raise ValueError(f"Unsupported preset '{model_preset}'. Choose from: {', '.join(DEFAULT_CHECKPOINTS)}")
    if (frames - 1) % 4 != 0:
        raise ValueError(f"Wan latent frames must follow 4k+1 (e.g., 49, 65, 81); got {frames}.")
    if width % 16 != 0 or height % 16 != 0:
        raise ValueError(f"Width and height must be multiples of 16; got {width}x{height}.")

    ckpt = DEFAULT_CHECKPOINTS[model_preset]
    decode_node: Dict[str, Any]
    if tiled_vae:
        decode_node = {
            "class_type": "VAEDecodeTiled",
            "inputs": {
                "samples": ["7", 0],
                "vae": ["3", 0],
                "tile_size": tile_size,
                "overlap": 64,
                "temporal_size": temporal_size,
                "temporal_overlap": 8,
            },
        }
    else:
        decode_node = {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["7", 0],
                "vae": ["3", 0],
            },
        }

    return {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": ckpt["unet"],
                "weight_dtype": ckpt["weight_dtype"],
            },
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": ckpt["clip"],
                "type": "wan",
            },
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": ckpt["vae"],
            },
        },
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": prompt,
                "clip": ["2", 0],
            },
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": negative_prompt,
                "clip": ["2", 0],
            },
        },
        "6": {
            "class_type": "EmptyHunyuanLatentVideo",
            "inputs": {
                "width": width,
                "height": height,
                "length": frames,
                "batch_size": 1,
            },
        },
        "7": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": ["4", 0],
                "negative": ["5", 0],
                "latent_image": ["6", 0],
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "uni_pc",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "8": decode_node,
        "9": {
            "class_type": "SaveWEBM",
            "inputs": {
                "images": ["8", 0],
                "filename_prefix": filename_prefix,
                "codec": "vp9",
                "fps": float(fps),
                "crf": 28.0,
            },
        },
    }


def validate_workflow_graph(graph: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    if not graph:
        return ["Workflow graph is empty."]
    for node_id, node in graph.items():
        if "class_type" not in node or "inputs" not in node:
            errors.append(f"Node {node_id} missing class_type or inputs.")
            continue
        for key, value in node["inputs"].items():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
                ref_id = value[0]
                if ref_id not in graph:
                    errors.append(f"Node {node_id}.{key} references missing node '{ref_id}'.")
    return errors


def _http_json(url: str, payload: Optional[Dict[str, Any]] = None, timeout: int = 30) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def submit_prompt(server_url: str, workflow: Dict[str, Any], client_id: Optional[str] = None) -> str:
    base = server_url.rstrip("/")
    cid = client_id or str(uuid.uuid4())
    body = _http_json(f"{base}/prompt", {"prompt": workflow, "client_id": cid})
    if "prompt_id" not in body:
        raise RuntimeError(f"ComfyUI /prompt response missing prompt_id: {body}")
    return str(body["prompt_id"])


def extract_output_files(history_entry: Dict[str, Any]) -> List[Tuple[str, str, str]]:
    files: List[Tuple[str, str, str]] = []
    outputs = history_entry.get("outputs", {})
    for _node_id, node_out in outputs.items():
        for bucket in ("videos", "gifs", "images"):
            for item in node_out.get(bucket, []):
                fname = item.get("filename")
                if fname:
                    files.append((fname, item.get("subfolder", ""), item.get("type", "output")))
    return files


def wait_and_download(
    server_url: str,
    prompt_id: str,
    output_dir: str,
    poll_interval: float = 3.0,
    timeout_seconds: float = 900.0,
) -> List[str]:
    base = server_url.rstrip("/")
    deadline = time.monotonic() + timeout_seconds
    os.makedirs(output_dir, exist_ok=True)

    while time.monotonic() < deadline:
        history = _http_json(f"{base}/history/{urllib.parse.quote(prompt_id)}")
        if prompt_id in history:
            entry = history[prompt_id]
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI execution failed: {status}")
            items = extract_output_files(entry)
            saved: List[str] = []
            for filename, subfolder, folder_type in items:
                query = urllib.parse.urlencode(
                    {"filename": filename, "subfolder": subfolder, "type": folder_type}
                )
                dl_url = f"{base}/view?{query}"
                dest = os.path.join(output_dir, filename)
                with urllib.request.urlopen(dl_url, timeout=60) as r, open(dest, "wb") as f:
                    f.write(r.read())
                saved.append(dest)
            return saved
        time.sleep(poll_interval)

    raise TimeoutError(f"Timed out waiting for prompt_id={prompt_id} after {timeout_seconds}s.")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Submit a Wan 2.1 / Wan 2.2 workflow to a headless ComfyUI API.")
    parser.add_argument("--server", default=os.environ.get("COMFYUI_SERVER_URL", "http://127.0.0.1:8188"))
    parser.add_argument("--prompt", required=True, help="Positive video generation prompt.")
    parser.add_argument("--negative-prompt", default="blurry, low quality, distorted motion, watermark, static frame")
    parser.add_argument("--preset", default="wan2.1-14b", choices=sorted(DEFAULT_CHECKPOINTS.keys()))
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--cfg", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--tiled-vae", dest="tiled_vae", action="store_true", default=True)
    parser.add_argument("--no-tiled-vae", dest="tiled_vae", action="store_false")
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--out-dir", default="./outputs")
    parser.add_argument("--dry-run", action="store_true", help="Print validated workflow JSON and exit.")
    args = parser.parse_args(argv)

    workflow = build_wan_workflow(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        model_preset=args.preset,
        width=args.width,
        height=args.height,
        frames=args.frames,
        steps=args.steps,
        cfg=args.cfg,
        seed=args.seed,
        fps=args.fps,
        tiled_vae=args.tiled_vae,
        tile_size=args.tile_size,
    )
    errors = validate_workflow_graph(workflow)
    if errors:
        print("Workflow validation failed:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(json.dumps(workflow, indent=2))
        return 0

    prompt_id = submit_prompt(args.server, workflow)
    print(f"Submitted prompt_id={prompt_id} to {args.server}")
    saved = wait_and_download(args.server, prompt_id, args.out_dir)
    print(f"Downloaded {len(saved)} file(s):")
    for path in saved:
        print(f"  - {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
