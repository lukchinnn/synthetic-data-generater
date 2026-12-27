#!/usr/bin/env python3
"""Phase 1 for transparent objects: matte frames filmed on a plain white backdrop.

For every frame, mirroring the input folder structure, this writes:

  --output               cut-out PNG (BGRA): original pixels, alpha = silhouette
  --mask-output          mask PNG: 0 = object, 255 = background (same as tools/rembg.py)
  --transmission-output  transmission PNG (BGRA): BGR = transmission, alpha = opacity
  --debug-output         optional JPEG panels: frame | outline + solid parts |
                         transmission | see-through preview on a checkerboard

Steps (the model is documented in app/transparent.py):
  1. Silhouette: ISNet (rembg "isnet-general-use") on every frame. Frames are
     grouped by video; when the object stays in place (fixed camera, turntable)
     a majority vote over the video removes parts the model grabs in only a few
     frames, such as the turntable.
  2. Backdrop and transmission: backdrop inpainted around the object, T = frame / backdrop.
  3. Solid parts: printed areas from T, plus the cap and label as whole parts from
     SAM 2 (ultralytics), prompted with points on the cap and on the print.

Models are downloaded on first use: ISNet to ~/.u2net, SAM 2 to --sam-model.

Example (check a few frames before processing a whole class):
  python3 tools/transparent_matte.py --input workspace/frames/bottle \\
      --output /tmp/bottle/cutouts --mask-output /tmp/bottle/masks \\
      --transmission-output /tmp/bottle/transmission --debug-output /tmp/bottle/debug
"""

from __future__ import annotations

import argparse
import os
import site
import sys
import tempfile
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
# tools/rembg.py would shadow the rembg package; import from app/ instead.
sys.path = [p for p in sys.path if Path(p or ".").resolve() != SCRIPT_DIR]
sys.path.insert(0, str(PROJECT_DIR / "app"))


def configure_nvidia_library_path() -> None:
    """Let onnxruntime find the pip-installed CUDA libraries (same as tools/rembg.py).

    The loader reads LD_LIBRARY_PATH only at start-up, so the process re-executes
    itself once with the path set.
    """
    if os.environ.get("REMBG_NVIDIA_LIB_PATH_READY") == "1":
        return
    roots = [Path(site.getusersitepackages()), *(Path(p) for p in site.getsitepackages())]
    lib_dirs = [str(d) for root in roots for d in (root / "nvidia").glob("*/lib") if d.is_dir()]
    os.environ["REMBG_NVIDIA_LIB_PATH_READY"] = "1"
    if not lib_dirs:
        return
    existing = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
    os.environ["LD_LIBRARY_PATH"] = ":".join(lib_dirs + [p for p in existing if p not in lib_dirs])
    os.execvpe(sys.executable, [sys.executable, *sys.argv], os.environ)


configure_nvidia_library_path()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import transparent  # noqa: E402

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
DEFAULT_SAM_MODEL = PROJECT_DIR / "models" / "sam2.1_b.pt"
MIN_FRAMES_FOR_CONSENSUS = 5
STATIONARY_IOU = 0.8      # median IoU with the video's majority mask to trust it
CAP_MAX_FRACTION = 0.15   # a cap covers at most this share of the silhouette
LABEL_MAX_FRACTION = 0.6  # a label covers at most this share of the silhouette


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Matte transparent objects filmed on a white backdrop.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input", required=True, type=Path, help="Directory of extracted frames.")
    parser.add_argument("--output", required=True, type=Path, help="Directory for BGRA cut-outs.")
    parser.add_argument("--mask-output", required=True, type=Path, help="Directory for object masks.")
    parser.add_argument(
        "--transmission-output", required=True, type=Path,
        help="Directory for transmission maps (BGR = transmission, alpha = opacity).",
    )
    parser.add_argument(
        "--mask-threshold-pct", type=float, default=50.0,
        help="Segmentation confidence (%%) at which a pixel belongs to the object.",
    )
    parser.add_argument(
        "--print-chroma-pct", type=float, default=12.0,
        help="Colour shift vs the backdrop (%%) that marks printed / coloured areas.",
    )
    parser.add_argument(
        "--print-texture-pct", type=float, default=2.0,
        help="Fine-detail strength (%%) that marks printed areas such as text.",
    )
    parser.add_argument("--segmenter", default="isnet-general-use", help="rembg model for the silhouette.")
    parser.add_argument("--sam-model", type=Path, default=DEFAULT_SAM_MODEL, help="SAM 2 weights (downloaded if missing).")
    parser.add_argument("--no-sam", action="store_true", help="Skip SAM: solid parts from print detection only.")
    parser.add_argument("--no-cap", action="store_true", help="The object has no cap: do not look for one.")
    parser.add_argument("--debug-output", type=Path, help="Optional directory for debug panels.")
    return parser.parse_args()


def image_files(input_dir: Path) -> list[Path]:
    return sorted(
        path for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def video_key(path: Path) -> str:
    """Frames from scripts/frame_stride.py are named <video>_frame_<index>."""
    return path.stem.split("_frame_")[0] if "_frame_" in path.stem else ""


def write_image(path: Path, image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Could not write {path}")


def load_segmenter(model_name: str):
    import onnxruntime as ort
    from rembg import new_session

    gpu = "CUDAExecutionProvider" in ort.get_available_providers()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if gpu else ["CPUExecutionProvider"]
    try:
        session = new_session(model_name, providers=providers)
    except Exception as exc:
        if not gpu:
            raise
        print(f"GPU session failed ({exc}). Falling back to CPU.", flush=True)
        session = new_session(model_name, providers=["CPUExecutionProvider"])
    active = ", ".join(session.inner_session.get_providers())
    print(f"Silhouette model: {model_name} ({active}).", flush=True)
    return session


def segment(session, frame: np.ndarray) -> np.ndarray:
    from PIL import Image
    from rembg import remove

    rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return np.asarray(remove(rgb, session=session, only_mask=True), dtype=np.uint8)


def load_sam(weights: Path):
    from ultralytics import SAM

    weights.parent.mkdir(parents=True, exist_ok=True)
    model = SAM(str(weights))
    print(f"Part model: SAM 2 ({weights.name}).", flush=True)
    return model


def sam_part(model, frame: np.ndarray, point: tuple[int, int]) -> np.ndarray:
    result = model(frame, points=[list(point)], labels=[1], verbose=False)[0]
    if result.masks is None or len(result.masks.data) == 0:
        return np.zeros(frame.shape[:2], np.uint8)
    mask = result.masks.data[0].cpu().numpy() > 0.5
    return mask.astype(np.uint8) * 255


def solid_parts(sam, frame, silhouette, printed, find_cap: bool) -> np.ndarray:
    solid = printed.copy()
    if sam is None:
        return solid
    if find_cap:
        cap = transparent.accept_part(
            sam_part(sam, frame, transparent.cap_prompt(silhouette)), silhouette, CAP_MAX_FRACTION,
        )
        if cap is not None and transparent.plausible_cap(cap, silhouette):
            solid = cv2.bitwise_or(solid, cap)
    for point in transparent.print_prompts(printed, silhouette):
        label = transparent.accept_part(sam_part(sam, frame, point), silhouette, LABEL_MAX_FRACTION)
        if label is not None and transparent.supported_by_print(label, printed):
            solid = cv2.bitwise_or(solid, label)
    return solid


def main() -> int:
    args = parse_args()
    input_dir = args.input.resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    images = image_files(input_dir)
    if not images:
        raise RuntimeError(f"No images found in {input_dir}")

    params = transparent.MatteParams.from_percent(
        args.mask_threshold_pct, args.print_chroma_pct, args.print_texture_pct,
    )
    print(
        f"Found {len(images)} image(s). Transparent matting: mask threshold "
        f"{params.mask_threshold:.0%}, print colour > {params.print_chroma:.0%}, "
        f"print detail > {params.print_texture:.1%}.",
        flush=True,
    )
    session = load_segmenter(args.segmenter)
    sam = None if args.no_sam else load_sam(args.sam_model.resolve())

    with tempfile.TemporaryDirectory(prefix="transparent_matte_") as temp:
        alpha_dir = Path(temp)

        # Pass 1: silhouette model on every frame, and a per-video vote.
        votes: dict[str, np.ndarray] = {}
        counts: dict[str, int] = {}
        for index, image_path in enumerate(images, start=1):
            frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            alpha = segment(session, frame)
            write_image(alpha_dir / f"{index:06d}.png", alpha)
            print(f"Segmented {index}/{len(images)}", flush=True)
            try:
                mask = transparent.object_mask(alpha, params.mask_threshold)
            except transparent.MatteError:
                continue
            key = video_key(image_path)
            if key not in votes:
                votes[key] = np.zeros(mask.shape, np.uint16)
                counts[key] = 0
            if votes[key].shape == mask.shape:
                votes[key] += mask > 0
                counts[key] += 1

        # Use a video's vote only if the object really stayed in place.
        gates: dict[str, np.ndarray] = {}
        for key, count in counts.items():
            if count < MIN_FRAMES_FOR_CONSENSUS:
                continue
            gates[key] = transparent.consensus_gate(votes[key], count)
        overlap: dict[str, list[float]] = {key: [] for key in gates}
        for index, image_path in enumerate(images, start=1):
            key = video_key(image_path)
            alpha = cv2.imread(str(alpha_dir / f"{index:06d}.png"), cv2.IMREAD_GRAYSCALE)
            if key not in gates or alpha is None or alpha.shape != gates[key].shape:
                continue
            try:
                mask = transparent.object_mask(alpha, params.mask_threshold)
            except transparent.MatteError:
                continue
            overlap[key].append(transparent.mask_iou(mask, gates[key]))
        for key in list(gates):
            median = float(np.median(overlap[key])) if overlap[key] else 0.0
            label = key or "(all frames)"
            if median < STATIONARY_IOU:
                print(f"Video {label}: object moves between frames (overlap {median:.2f}); no video vote.", flush=True)
                del gates[key]
            else:
                print(f"Video {label}: object stays in place (overlap {median:.2f}); using video vote.", flush=True)

        # Pass 2: layers for every frame.
        written = skipped = 0
        for index, image_path in enumerate(images, start=1):
            relative = image_path.relative_to(input_dir).with_suffix(".png")
            frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            alpha = cv2.imread(str(alpha_dir / f"{index:06d}.png"), cv2.IMREAD_GRAYSCALE)
            if frame is None or alpha is None:
                print(f"{relative}: unreadable image, skipped", flush=True)
                skipped += 1
                continue
            gate = gates.get(video_key(image_path))
            if gate is not None and gate.shape != alpha.shape:
                gate = None
            try:
                silhouette = transparent.object_mask(alpha, params.mask_threshold, gate)
                backdrop, transmission = transparent.measure_transmission(frame, silhouette)
                printed = transparent.print_regions(transmission, silhouette, params)
                solid = solid_parts(sam, frame, silhouette, printed, find_cap=not args.no_cap)
                matte = transparent.assemble_matte(alpha, silhouette, solid, backdrop, transmission)
            except transparent.MatteError as exc:
                print(f"{relative}: skipped - {exc}", flush=True)
                skipped += 1
                continue

            cutout, mask, transmission_image = transparent.matte_images(frame, matte)
            write_image(args.output / relative, cutout)
            write_image(args.mask_output / relative, mask)
            write_image(args.transmission_output / relative, transmission_image)
            if args.debug_output is not None:
                write_image(
                    (args.debug_output / relative).with_suffix(".jpg"),
                    transparent.debug_panel(frame, matte),
                )
            written += 1
            print(f"{relative}: wrote cut-out, mask and transmission map", flush=True)
            print(f"Processed {index}/{len(images)}", flush=True)

    print(f"Transparent matting complete: {written} frame(s) written, {skipped} skipped.", flush=True)
    if written == 0:
        print("ERROR: no frame could be matted. Check that the object is filmed on a white backdrop.", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
