#!/usr/bin/env python3
"""
Generate a short sneaker-ad video from two keyframe images using LTX-2.3 distilled I2V.

Keyframes are conditioned at frame 30 and frame 100.

Usage (from anywhere):
  python models/LTX-2_wrapper/generate_video_v2.py \\
    --keyframes kf_frame30.png kf_frame100.png

Requires: LTX-2 deps installed (`cd models/LTX-2 && uv sync` or activate that venv).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Project layout: .../DemoAdvertisingEvaluationSystem/models/LTX-2_wrapper/this_file
WRAPPER_DIR = Path(__file__).resolve().parent
MODELS_DIR = WRAPPER_DIR.parent
PROJECT_ROOT = MODELS_DIR.parent
LTX_ROOT = MODELS_DIR / "LTX-2"
LTX_MODELS = LTX_ROOT / "path/to/LTXModels"
GEMMA_ROOT = LTX_ROOT / "path/to/Gemma"

DISTILLED_CHECKPOINT = LTX_MODELS / "ltx-2.3-22b-distilled-1.1.safetensors"
SPATIAL_UPSAMPLER = LTX_MODELS / "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"

DEFAULT_VIDEO_PROMPT = (
    "Photorealistic full-body video of the person walking confidently. "
    "Match the provided reference image exactly—same person, clothing, sneakers, colors, logo, "
    "and design. Natural walking pose, sneakers clearly visible. "
)

NUM_KEYFRAMES = 2
KEYFRAME_FRAME_INDICES = (30, 100)


def resolve_ltx_python() -> list[str]:
    """Prefer `uv run` from LTX-2 so workspace packages resolve without manual install."""
    uv = shutil.which("uv")
    if uv and (LTX_ROOT / "pyproject.toml").is_file():
        return [uv, "run", "python"]
    venv_python = LTX_ROOT / ".venv" / "bin" / "python"
    if venv_python.is_file():
        return [str(venv_python)]
    return [sys.executable]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Image-to-video sneaker ad generation (LTX-2.3 distilled). "
            "Pass two keyframe images (conditioned at frames 30 and 100)."
        ),
    )
    parser.add_argument(
        "--keyframes",
        type=str,
        nargs=NUM_KEYFRAMES,
        metavar="IMAGE",
        required=True,
        help=f"Paths to {NUM_KEYFRAMES} keyframe images (frame {KEYFRAME_FRAME_INDICES[0]}, then frame {KEYFRAME_FRAME_INDICES[1]}).",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=None,
        help="Output MP4 path (default: <first_keyframe_stem>_video.mp4 beside the first image).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Override the default prompt.",
    )
    parser.add_argument(
        "--image-strength",
        type=float,
        default=0.85,
        help="Image conditioning strength for all keyframes (default: 0.85).",
    )
    parser.add_argument(
        "--no-enhance-prompt",
        action="store_true",
        help="Disable Gemma prompt enhancement.",
    )
    parser.add_argument(
        "--quantization",
        type=str,
        default="fp8-cast",
        choices=("fp8-cast", "fp8-scaled-mm"),
        help="Quantization mode (default: fp8-cast).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the command without running inference.",
    )
    return parser.parse_args()


def validate_paths(keyframe_paths: list[Path]) -> None:
    for i, image_path in enumerate(keyframe_paths):
        if not image_path.is_file():
            raise FileNotFoundError(f"Keyframe {i + 1} not found: {image_path}")
    for label, path in (
        ("distilled checkpoint", DISTILLED_CHECKPOINT),
        ("spatial upsampler", SPATIAL_UPSAMPLER),
        ("Gemma root", GEMMA_ROOT),
    ):
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {label}: {path}\n"
                "Download models per README (hf download Lightricks/LTX-2.3, google/gemma-3-...)."
            )


def build_command(
    args: argparse.Namespace,
    keyframe_paths: list[Path],
    output_path: Path,
) -> list[str]:
    prompt = args.prompt if args.prompt is not None else DEFAULT_VIDEO_PROMPT
    if len(keyframe_paths) != NUM_KEYFRAMES:
        raise ValueError(f"Expected {NUM_KEYFRAMES} keyframes, got {len(keyframe_paths)}")
    python_prefix = resolve_ltx_python()
    cmd = [
        *python_prefix,
        "-m",
        "ltx_pipelines.distilled",
        "--distilled-checkpoint-path",
        str(DISTILLED_CHECKPOINT.resolve()),
        "--spatial-upsampler-path",
        str(SPATIAL_UPSAMPLER.resolve()),
        "--gemma-root",
        str(GEMMA_ROOT.resolve()),
        "--prompt",
        prompt,
        "--output-path",
        str(output_path.resolve()),
        "--quantization",
        args.quantization,
    ]
    for image_path, frame_idx in zip(keyframe_paths, KEYFRAME_FRAME_INDICES, strict=True):
        cmd.extend(
            [
                "--image",
                str(image_path.resolve()),
                str(frame_idx),
                str(args.image_strength),
            ]
        )
    if not args.no_enhance_prompt:
        cmd.append("--enhance-prompt")
    return cmd


def main() -> None:
    args = parse_args()
    keyframe_paths = [Path(p).expanduser().resolve() for p in args.keyframes]
    first_keyframe = keyframe_paths[0]
    output_path = (
        Path(args.output_path).expanduser().resolve()
        if args.output_path
        else first_keyframe.with_name(f"{first_keyframe.stem}_video.mp4")
    )

    validate_paths(keyframe_paths)
    cmd = build_command(args, keyframe_paths, output_path)

    env = os.environ.copy()
    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

    print("Prompt:")
    print(cmd[cmd.index("--prompt") + 1])
    print()
    print("Keyframes:")
    for path, frame_idx in zip(keyframe_paths, KEYFRAME_FRAME_INDICES, strict=True):
        print(f"  frame {frame_idx:3d}: {path.name}")
    print()
    print("Command:")
    print(" ".join(f'"{part}"' if " " in part else part for part in cmd))
    print()

    if args.dry_run:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, cwd=LTX_ROOT, env=env, check=True)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
