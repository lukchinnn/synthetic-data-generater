#!/usr/bin/env python3
"""Phase 1 for transparent objects: matte frames filmed on a plain white backdrop.

For every frame, mirroring the input folder structure, this writes:

  --output               cut-out PNG (BGRA): original pixels, alpha = silhouette
  --mask-output          mask PNG: 0 = object, 255 = background (same as tools/rembg.py)
  --transmission-output  transmission PNG (BGRA): BGR = transmission, alpha = opacity
  --debug-output         optional JPEG panels: frame | outline + solid parts |
                         transmission | see-through preview on a checkerboard

The physical model and algorithm are documented in app/transparent.py.

Example (tune settings on a few frames before processing a whole class):
  python3 tools/transparent_matte.py --input workspace/frames/bottle \\
      --output /tmp/bottle/cutouts --mask-output /tmp/bottle/masks \\
      --transmission-output /tmp/bottle/transmission --debug-output /tmp/bottle/debug
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "app"))

import transparent  # noqa: E402

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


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
        "--edge-threshold-pct", type=float, default=6.0,
        help="Minimum darkening vs the backdrop (%%) that counts as the object outline.",
    )
    parser.add_argument(
        "--opaque-chroma-pct", type=float, default=25.0,
        help="Colourfulness (%%) above which a pixel is a solid part (label, cap).",
    )
    parser.add_argument(
        "--opaque-darkness-pct", type=float, default=45.0,
        help="Transmission (%%) below which a large dark area is a solid part.",
    )
    parser.add_argument("--debug-output", type=Path, help="Optional directory for debug panels.")
    return parser.parse_args()


def image_files(input_dir: Path) -> list[Path]:
    return sorted(
        path for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def write_image(path: Path, image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Could not write {path}")


def main() -> int:
    args = parse_args()
    input_dir = args.input.resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    images = image_files(input_dir)
    if not images:
        raise RuntimeError(f"No images found in {input_dir}")

    params = transparent.MatteParams.from_percent(
        args.edge_threshold_pct, args.opaque_chroma_pct, args.opaque_darkness_pct,
    )
    print(
        f"Found {len(images)} image(s). Transparent matting: edge threshold "
        f"{params.edge_threshold:.1%}, solid colour > {params.opaque_chroma:.0%}, "
        f"solid darkness < {params.opaque_darkness:.0%}.",
        flush=True,
    )

    written = skipped = 0
    for index, image_path in enumerate(images, start=1):
        relative = image_path.relative_to(input_dir).with_suffix(".png")
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if frame is None:
            print(f"{relative}: unreadable image, skipped", flush=True)
            skipped += 1
            continue
        try:
            matte = transparent.extract_matte(frame, params)
        except transparent.MatteError as exc:
            print(f"{relative}: skipped - {exc}", flush=True)
            skipped += 1
            continue

        cutout, mask, transmission = transparent.matte_images(frame, matte)
        write_image(args.output / relative, cutout)
        write_image(args.mask_output / relative, mask)
        write_image(args.transmission_output / relative, transmission)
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
