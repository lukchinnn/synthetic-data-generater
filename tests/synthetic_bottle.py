"""Render a clear plastic bottle on a white backdrop with exact ground truth.

Used by the tests (and handy for trying the transparent pipeline before real
footage exists). The image follows the same physical model the matting code
assumes, plus effects real footage has and the model does not: lens vignetting,
a warm backdrop tint, a soft contact shadow, refraction streaks inside the body
and sensor noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

SUPERSAMPLE = 4


@dataclass
class BottleFrame:
    frame: np.ndarray         # uint8 BGR
    silhouette: np.ndarray    # float32 0..1 coverage
    solid: np.ndarray         # bool, cap + label
    cap: np.ndarray           # bool, cap only
    transmission: np.ndarray  # float32 BGR 0..1 (inside the bottle)
    backdrop: np.ndarray      # float32 BGR 0..255 (shadow included)


def _bottle_polygon(cx: float, scale: float) -> np.ndarray:
    """Outline of body + shoulders + neck, in 540 x 960 frame units times ``scale``."""
    body_half, neck_half = 85.0, 30.0
    top_body, shoulder_top, neck_top, bottom = 330.0, 240.0, 175.0, 820.0
    corner = 25.0
    right: list[tuple[float, float]] = [(cx + neck_half, neck_top)]
    for t in np.linspace(0.0, 1.0, 24):
        half = neck_half + (body_half - neck_half) * (1 - np.cos(np.pi * t)) / 2
        right.append((cx + half, shoulder_top + (top_body - shoulder_top) * t))
    right.append((cx + body_half, bottom - corner))
    for a in np.linspace(0.0, np.pi / 2, 10):
        right.append((cx + body_half - corner + corner * np.cos(a), bottom - corner + corner * np.sin(a)))
    left = [(2 * cx - x, y) for x, y in reversed(right)]
    points = np.array(right + left, dtype=np.float64) * scale
    return np.round(points).astype(np.int32)


def _coverage(draw, height: int, width: int) -> np.ndarray:
    big = np.zeros((height * SUPERSAMPLE, width * SUPERSAMPLE), np.uint8)
    draw(big)
    small = cv2.resize(big, (width, height), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32) / 255.0


def render_bottle(
    width: int = 540,
    height: int = 960,
    offset_x: float = 0.0,
    label_shift: float = 0.0,
    shadow: float = 0.08,
    noise: float = 1.5,
    seed: int = 0,
) -> BottleFrame:
    rng = np.random.default_rng(seed)
    s = width / 540.0  # the drawing is defined on a 540 x 960 frame
    if abs(height / 960.0 - s) > 1e-6:
        raise ValueError("width:height must be 540:960")
    cx = 270.0 + offset_x

    # Backdrop: warm white, light falling off towards the corners and the bottom.
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    r2 = ((xs / width - 0.5) ** 2 + (ys / height - 0.45) ** 2) / 0.5
    falloff = (1.0 - 0.12 * r2) * (1.0 - 0.05 * ys / height)
    backdrop = np.dstack([236 * falloff, 241 * falloff, 247 * falloff]).astype(np.float32)
    if shadow > 0:
        shade = np.exp(-(((xs - cx * s) / (110 * s)) ** 2 + ((ys - 828 * s) / (14 * s)) ** 2))
        backdrop *= (1.0 - shadow * shade)[..., None]

    k = s * SUPERSAMPLE
    body_poly = _bottle_polygon(cx, k)

    def draw_body(img):
        cv2.fillPoly(img, [body_poly], 255)

    def draw_cap(img):
        cv2.rectangle(img, (int((cx - 34) * k), int(120 * k)),
                      (int((cx + 34) * k), int(178 * k)), 255, cv2.FILLED)

    body = _coverage(draw_body, height, width)
    cap = _coverage(draw_cap, height, width)
    silhouette = np.maximum(body, cap)

    # Label band (opaque) with white lettering that moves as the bottle turns.
    label = np.zeros((height, width), np.float32)
    label_top, label_bottom = int(450 * s), int(640 * s)
    label[label_top:label_bottom] = 1.0
    label *= body
    label_color = np.empty((height, width, 3), np.float32)
    label_color[:] = (40, 40, 190)
    for i in range(5):
        lx = cx * s - 70 * s + ((i * 38 + label_shift) % 170) * s
        ly = (480 + 30 * i) * s
        cv2.rectangle(label_color, (int(lx), int(ly)), (int(lx + 30 * s), int(ly + 14 * s)),
                      (235, 235, 235), cv2.FILLED)

    cap_color = np.empty((height, width, 3), np.float32)
    cap_color[:] = (120, 52, 18)

    # Transmission of the clear body: high in the middle, dark at the outline
    # (light bent away), a darker base and two faint refraction streaks.
    inside = (body > 0.5).astype(np.uint8)
    dist = cv2.distanceTransform(inside, cv2.DIST_L2, 5)
    edge = np.exp(-dist / (3.5 * s))
    t = np.ones((height, width, 3), np.float32) * np.array([0.93, 0.92, 0.90], np.float32)
    t *= (1.0 - 0.65 * edge)[..., None]
    for frac in (-0.55, 0.55):
        t *= (1.0 - 0.15 * np.exp(-(((xs - (cx + frac * 85) * s) / (4 * s)) ** 2)))[..., None]
    t[ys > 790 * s] *= 0.8

    opacity = np.clip(np.maximum(label, cap), 0, 1)
    solid_color = np.where(cap[..., None] > 0, cap_color, label_color)
    inside_color = opacity[..., None] * solid_color + (1 - opacity[..., None]) * t * backdrop
    frame = (1 - silhouette[..., None]) * backdrop + silhouette[..., None] * inside_color
    frame += rng.normal(0.0, noise, frame.shape)
    frame_u8 = np.clip(np.rint(frame), 0, 255).astype(np.uint8)

    return BottleFrame(
        frame=frame_u8,
        silhouette=silhouette,
        solid=(opacity > 0.5) & (silhouette > 0.5),
        cap=(cap > 0.5) & (silhouette > 0.5),
        transmission=np.where(silhouette[..., None] > 0, t, 1.0).astype(np.float32),
        backdrop=backdrop,
    )


def write_video(path: Path, frames: int = 45, fps: float = 15.0, **kwargs) -> None:
    """Write a short 'turning bottle' clip (label moves, bottle sways a little)."""
    first = render_bottle(**kwargs)
    h, w = first.frame.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open video writer for {path}")
    try:
        for i in range(frames):
            shot = render_bottle(offset_x=12 * np.sin(i / 7), label_shift=i * 4.0, seed=i, **kwargs)
            writer.write(shot.frame)
    finally:
        writer.release()
