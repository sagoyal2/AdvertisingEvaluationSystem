#!/usr/bin/env python3
"""Extract shoe crops from videos and compare masked DINOv2 similarity to a reference shoe."""

import argparse
import os
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

# --- Paths & model config (Sapiens2 seg lives under models/sapiens2) ---
WRAPPER_DIR = Path(__file__).resolve().parent
SAPIENS2_ROOT = WRAPPER_DIR.parent / "sapiens2"
DENSE_ROOT = SAPIENS2_ROOT / "sapiens" / "dense"
CHECKPOINT = SAPIENS2_ROOT / "sapiens2_host" / "seg" / "sapiens2_1b_seg.safetensors"
CONFIG = (
    DENSE_ROOT
    / "configs/seg/shutterstock_goliath/sapiens2_1b_seg_shutterstock_goliath-1024x768.py"
)

# Goliath segmentation class IDs for shoes
LEFT_SHOE = 9
RIGHT_SHOE = 18

# BGR overlay colors (Sapiens dome29 palette)
LEFT_SHOE_COLOR = (131, 0, 204)
RIGHT_SHOE_COLOR = (0, 255, 182)

MAX_VIDEO_ARGS = 20
PLOT_COLORS = plt.cm.tab10.colors


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare multiple videos to a reference shoe using masked DINOv2 similarity."
    )
    parser.add_argument("--shoe_image", type=Path, required=True, help="Reference shoe image")
    parser.add_argument("--output_folder", type=Path, required=True, help="Output root directory")
    for i in range(1, MAX_VIDEO_ARGS + 1):
        parser.add_argument(f"--video_{i}", type=Path, default=None, help=f"Input video {i}")
    parser.add_argument("--every-n", type=int, default=1, help="Save every Nth frame")
    parser.add_argument("--pad", type=float, default=0.02)
    parser.add_argument("--max-height-ratio", type=float, default=0.45)
    parser.add_argument(
        "--mask-dilate",
        type=int,
        default=11,
        help="Dilation kernel size (px) for left/right shoe masks (default: 11)",
    )
    parser.add_argument(
        "--mask-dilate-iterations",
        type=int,
        default=2,
        help="How many times to apply dilation (default: 2)",
    )
    parser.add_argument(
        "--overlay-alpha",
        type=float,
        default=0.45,
        help="Alpha for mask overlay on original frames (default: 0.45)",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=None,
        help="Combined plot path (default: <output_folder>/shoe_similarity.png)",
    )
    parser.add_argument(
        "--plot-median",
        action="store_true",
        help="Draw a dashed median line per video on the similarity plot",
    )
    parser.add_argument("--dino-batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def collect_videos(args: argparse.Namespace) -> list[tuple[str, Path]]:
    videos = []
    for i in range(1, MAX_VIDEO_ARGS + 1):
        path = getattr(args, f"video_{i}")
        if path is not None:
            videos.append((f"video_{i}", path.resolve()))
    return videos


# ---------------------------------------------------------------------------
# Video I/O
# ---------------------------------------------------------------------------

def extract_frames(video_path: Path, frames_dir: Path, every_n: int) -> list[Path]:
    frames_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")

    paths = []
    idx = saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % every_n == 0:
            out = frames_dir / f"frame_{saved:06d}.jpg"
            cv2.imwrite(str(out), frame)
            paths.append(out)
            saved += 1
        idx += 1
    cap.release()

    if not paths:
        raise SystemExit(f"No frames extracted from {video_path}")
    return paths


# ---------------------------------------------------------------------------
# Segmentation, masks, crops, overlays
# ---------------------------------------------------------------------------

def load_seg_model(device: str):
    os.chdir(DENSE_ROOT)
    sys.path.insert(0, str(DENSE_ROOT))
    from sapiens.dense.models import init_model  # noqa: E402

    return init_model(str(CONFIG), str(CHECKPOINT), device=device)


def predict_labels(seg_model, image: np.ndarray) -> np.ndarray:
    data = seg_model.pipeline(dict(img=image))
    data = seg_model.data_preprocessor(data)
    with torch.no_grad():
        seg_logits = seg_model(data["inputs"])
    seg_logits = F.interpolate(seg_logits, size=image.shape[:2], mode="bilinear")
    return seg_logits.argmax(dim=1).cpu().numpy().squeeze(0)


def dilate_shoe_masks(
    labels: np.ndarray, dilate_px: int, iterations: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Per-shoe boolean masks, optionally dilated to capture more of the shoe."""
    left = (labels == LEFT_SHOE).astype(np.uint8)
    right = (labels == RIGHT_SHOE).astype(np.uint8)
    if dilate_px > 0 and iterations > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
        for _ in range(iterations):
            left = cv2.dilate(left, kernel)
            right = cv2.dilate(right, kernel)
    return left.astype(bool), right.astype(bool)


def shoe_bbox_from_mask(
    shoe_mask: np.ndarray, pad_frac: float, max_height_ratio: float
) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(shoe_mask)
    if len(xs) == 0:
        return None

    h_img, w_img = shoe_mask.shape
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())

    width = x2 - x1 + 1
    max_height = max(1, int(width * max_height_ratio))
    if y2 - y1 + 1 > max_height:
        y1 = y2 - max_height + 1

    pad_x = int(width * pad_frac)
    pad_y = int(max_height * pad_frac)
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(w_img - 1, x2 + pad_x),
        min(h_img - 1, y2 + pad_y),
    )


def crop_from_shoe_mask(
    image: np.ndarray,
    shoe_mask: np.ndarray,
    pad_frac: float,
    max_height_ratio: float,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]] | None:
    box = shoe_bbox_from_mask(shoe_mask, pad_frac, max_height_ratio)
    if box is None:
        return None
    x1, y1, x2, y2 = box
    crop = image[y1 : y2 + 1, x1 : x2 + 1].copy()
    mask = shoe_mask[y1 : y2 + 1, x1 : x2 + 1]
    return crop, mask, box


def overlay_shoes_on_image(
    image: np.ndarray,
    left_mask: np.ndarray,
    right_mask: np.ndarray,
    alpha: float,
) -> np.ndarray:
    out = image.copy()
    for mask, color in ((left_mask, LEFT_SHOE_COLOR), (right_mask, RIGHT_SHOE_COLOR)):
        if not mask.any():
            continue
        blended = (
            out[mask].astype(np.float32) * (1 - alpha)
            + np.array(color, dtype=np.float32) * alpha
        )
        out[mask] = blended.astype(np.uint8)
    return out


def bgr_to_pil(image: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


# ---------------------------------------------------------------------------
# Masked DINOv2 embeddings (only shoe patches contribute to the vector)
# ---------------------------------------------------------------------------

def resize_masks(masks: list[np.ndarray], height: int, width: int, device: str) -> torch.Tensor:
    resized = []
    for mask in masks:
        if mask.sum() == 0:
            resized.append(np.ones((height, width), dtype=np.float32))
        else:
            resized.append(
                cv2.resize(
                    mask.astype(np.float32),
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                )
            )
    return torch.from_numpy(np.stack(resized)).to(device)


def masked_patch_embed(
    images: list[Image.Image],
    masks: list[np.ndarray],
    processor: AutoImageProcessor,
    model: AutoModel,
    device: str,
) -> torch.Tensor:
    inputs = processor(images=images, return_tensors="pt").to(device)
    _, _, height, width = inputs["pixel_values"].shape
    patch_size = model.config.patch_size

    batch_masks = resize_masks(masks, height, width, device)
    with torch.no_grad():
        outputs = model(**inputs)

    patches = outputs.last_hidden_state[:, 1:, :]  # drop CLS token
    patch_weights = F.avg_pool2d(
        batch_masks.unsqueeze(1), kernel_size=patch_size, stride=patch_size
    ).reshape(len(images), -1)

    if patch_weights.sum(dim=1).min() == 0:
        patch_weights = torch.ones_like(patch_weights)

    patch_weights = patch_weights / (patch_weights.sum(dim=1, keepdim=True) + 1e-8)
    embeddings = (patches * patch_weights.unsqueeze(-1)).sum(dim=1)
    return F.normalize(embeddings, dim=-1)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_multi_video_similarity(
    series: dict[str, list[float]],
    output: Path,
    show_median: bool = False,
) -> None:
    plt.figure(figsize=(12, 5))
    for idx, (label, scores) in enumerate(series.items()):
        color = PLOT_COLORS[idx % len(PLOT_COLORS)]
        median = float(np.median(scores)) if scores else None
        legend = f"{label} (median={median:.3f})" if median is not None else label

        plt.plot(
            range(len(scores)),
            scores,
            marker="o",
            linewidth=1.2,
            markersize=3,
            label=legend,
            color=color,
        )
        if show_median and median is not None:
            plt.hlines(
                median, 0, max(0, len(scores) - 1),
                colors=color, linestyles="--", linewidth=1.5, alpha=0.85,
            )

    plt.ylim(-1.0, 1.0)
    plt.xlabel("Frame index")
    plt.ylabel("Cosine similarity")
    plt.title("DINOv2 masked patch similarity vs reference shoe")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best", fontsize=9)
    plt.tight_layout()
    plt.savefig(output, dpi=200)
    plt.close()


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------

def prepare_reference_crop(
    reference_path: Path,
    seg_model,
    pad_frac: float,
    max_height_ratio: float,
    dilate_px: int,
    dilate_iterations: int,
) -> tuple[Image.Image, np.ndarray]:
    image = cv2.imread(str(reference_path))
    if image is None:
        raise SystemExit(f"Could not read reference image: {reference_path}")

    labels = predict_labels(seg_model, image)
    left_mask, right_mask = dilate_shoe_masks(labels, dilate_px, dilate_iterations)
    shoe_mask = left_mask | right_mask

    result = crop_from_shoe_mask(image, shoe_mask, pad_frac, max_height_ratio)
    if result is not None:
        crop, mask, _ = result
        return bgr_to_pil(crop), mask

    # Fallback: use full image if no shoe pixels detected
    if shoe_mask.sum() == 0:
        shoe_mask = np.ones(labels.shape, dtype=bool)
    return bgr_to_pil(image), shoe_mask


def _process_frame(
    frame_path: Path,
    image: np.ndarray,
    seg_model,
    pad_frac: float,
    max_height_ratio: float,
    dilate_px: int,
    dilate_iterations: int,
    overlay_alpha: float,
    overlays_full_dir: Path,
    crops_dir: Path,
    overlays_crops_dir: Path,
) -> tuple[str, Image.Image, np.ndarray] | None:
    """Segment one frame, save overlays/crops; return crop for similarity if found."""
    labels = predict_labels(seg_model, image)
    left_mask, right_mask = dilate_shoe_masks(labels, dilate_px, dilate_iterations)
    shoe_mask = left_mask | right_mask

    full_overlay = overlay_shoes_on_image(image, left_mask, right_mask, overlay_alpha)
    cv2.imwrite(str(overlays_full_dir / f"{frame_path.stem}.jpg"), full_overlay)

    result = crop_from_shoe_mask(image, shoe_mask, pad_frac, max_height_ratio)
    if result is None:
        return None

    crop, mask, (x1, y1, x2, y2) = result
    left_crop = left_mask[y1 : y2 + 1, x1 : x2 + 1]
    right_crop = right_mask[y1 : y2 + 1, x1 : x2 + 1]
    crop_overlay = overlay_shoes_on_image(crop, left_crop, right_crop, overlay_alpha)

    stem = frame_path.stem
    cv2.imwrite(str(crops_dir / f"{stem}.jpg"), crop)
    cv2.imwrite(str(overlays_crops_dir / f"{stem}.jpg"), crop_overlay)
    return stem, bgr_to_pil(crop), mask


def process_video(
    video_key: str,
    video_path: Path,
    out_root: Path,
    seg_model,
    every_n: int,
    pad_frac: float,
    max_height_ratio: float,
    dilate_px: int,
    dilate_iterations: int,
    overlay_alpha: float,
) -> tuple[str, list[tuple[str, Image.Image, np.ndarray]]]:
    label = f"{video_key} ({video_path.stem})"
    video_dir = out_root / video_key
    frames_dir = video_dir / "frames"
    crops_dir = video_dir / "shoes"
    overlays_full_dir = video_dir / "overlays_full"
    overlays_crops_dir = video_dir / "overlays_crops"
    for d in (crops_dir, overlays_full_dir, overlays_crops_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(f"\n[{label}] Extracting frames ...")
    frame_paths = extract_frames(video_path, frames_dir, every_n)
    print(f"[{label}] Segmenting {len(frame_paths)} frames ...")

    saved_crops: list[tuple[str, Image.Image, np.ndarray]] = []
    for frame_path in frame_paths:
        image = cv2.imread(str(frame_path))
        if image is None:
            continue
        crop = _process_frame(
            frame_path, image, seg_model,
            pad_frac, max_height_ratio, dilate_px, dilate_iterations, overlay_alpha,
            overlays_full_dir, crops_dir, overlays_crops_dir,
        )
        if crop is not None:
            saved_crops.append(crop)

    if not saved_crops:
        raise SystemExit(f"No shoe crops produced for {video_path}")

    print(
        f"[{label}] Saved {len(saved_crops)} crops, "
        f"full overlays, and crop overlays under {video_dir}"
    )
    return label, saved_crops


def compute_all_similarities(
    reference_path: Path,
    video_crops: dict[str, list[tuple[str, Image.Image, np.ndarray]]],
    seg_model,
    pad_frac: float,
    max_height_ratio: float,
    dilate_px: int,
    dilate_iterations: int,
    device: str,
    batch_size: int,
) -> dict[str, list[float]]:
    print("\nLoading DINOv2...")
    processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    model = AutoModel.from_pretrained("facebook/dinov2-base").to(device)
    model.eval()

    ref_image, ref_mask = prepare_reference_crop(
        reference_path, seg_model,
        pad_frac, max_height_ratio, dilate_px, dilate_iterations,
    )
    ref_emb = masked_patch_embed([ref_image], [ref_mask], processor, model, device)[0]

    all_scores: dict[str, list[float]] = {}
    for label, crops in video_crops.items():
        scores = []
        for start in range(0, len(crops), batch_size):
            batch = crops[start : start + batch_size]
            _, images, masks = zip(*batch)
            emb = masked_patch_embed(list(images), list(masks), processor, model, device)
            scores.extend((emb @ ref_emb).cpu().tolist())
        all_scores[label] = scores
        print(f"  {label}: {len(scores)} scores, mean={np.mean(scores):.3f}")
    return all_scores


def main() -> None:
    args = parse_args()
    videos = collect_videos(args)
    if not videos:
        raise SystemExit("Provide at least one video via --video_1, --video_2, ...")

    shoe_path = args.shoe_image.resolve()
    out_root = args.output_folder.resolve()
    plot_path = args.plot or (out_root / "shoe_similarity.png")

    if not shoe_path.is_file():
        raise SystemExit(f"Reference image not found: {shoe_path}")
    if not CHECKPOINT.is_file():
        raise SystemExit(f"Checkpoint not found: {CHECKPOINT}")
    for video_key, video_path in videos:
        if not video_path.is_file():
            raise SystemExit(f"Video not found ({video_key}): {video_path}")

    out_root.mkdir(parents=True, exist_ok=True)

    print("Loading Sapiens segmentation model ...")
    seg_model = load_seg_model(args.device)

    video_crops: dict[str, list[tuple[str, Image.Image, np.ndarray]]] = {}
    for video_key, video_path in videos:
        label, crops = process_video(
            video_key, video_path, out_root, seg_model,
            args.every_n, args.pad, args.max_height_ratio,
            args.mask_dilate, args.mask_dilate_iterations, args.overlay_alpha,
        )
        video_crops[label] = crops

    scores = compute_all_similarities(
        shoe_path, video_crops, seg_model,
        args.pad, args.max_height_ratio,
        args.mask_dilate, args.mask_dilate_iterations,
        args.device, args.dino_batch_size,
    )

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plot_multi_video_similarity(scores, plot_path, show_median=args.plot_median)
    print(f"\nSaved comparison plot: {plot_path}")
    print(f"Done. Output directory: {out_root}")


if __name__ == "__main__":
    main()
