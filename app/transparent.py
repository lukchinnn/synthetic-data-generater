"""Transparent-object support: clear plastic or glass filmed on a plain white backdrop.

Why this module exists
----------------------
A clear object has almost no colour of its own: the camera sees the scene
*through* it. The default pipeline (rembg cut-out + solid paste) therefore
either deletes the see-through body, so the YOLO box only covers the cap and
label, or bakes the white filming backdrop into the object.

Model
-----
This follows the transparent-object matting formulation of TOM-Net
(Chen et al., CVPR 2018: object mask + attenuation + refractive flow). Every
pixel of a transparent object is described by four layers:

    S  silhouette coverage, 0..1           whole object; drives the YOLO box
    O  opacity of solid parts, 0..1        cap, label, printing
    F  colour of solid parts, BGR 0..255   the original frame pixels
    T  transmission per channel, 0..1      share of light passing through

and is composited onto a new background B as

    out = (1 - S) * B + S * (O * F + (1 - O) * (T * B_seen + highlight))

where ``B_seen`` is ``B`` optionally warped to imitate refraction. On a white
backdrop W the camera records ``I = T * W`` for the clear body, so T is
measured directly as ``I / W`` once W has been estimated for the frame.

On-disk format (one set per extracted frame)
--------------------------------------------
* cut-out PNG (BGRA):  BGR = original frame, A = round(255 * S)
* mask PNG (gray):     0 = object, 255 = background (same as rembg output)
* transmission PNG (BGRA, in a sibling ``transmission/`` folder):
                       BGR = round(255 * T), A = round(255 * O)

In memory a loaded object is an 8-channel "layer stack" (see ``LAYER_*``).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as torch_functional


MATERIAL_OPAQUE = "opaque"
MATERIAL_TRANSPARENT = "transparent"
MATERIALS = (MATERIAL_OPAQUE, MATERIAL_TRANSPARENT)

TRANSMISSION_DIRNAME = "transmission"

# Channel layout of a layer stack (H x W x 8 numpy, or 8 x H x W torch).
LAYER_COLOR = slice(0, 3)         # F, BGR in 0..255
LAYER_TRANSMISSION = slice(3, 6)  # T, BGR in 0..1
LAYER_OPACITY = slice(6, 7)       # O in 0..1
LAYER_SILHOUETTE = slice(7, 8)    # S in 0..1
LAYER_CHANNELS = 8


class MatteError(RuntimeError):
    """Raised when a frame cannot be matted (no object or no visible backdrop)."""


# ── Parameters ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class MatteParams:
    """Tuning knobs for :func:`extract_matte`. All values are fractions (0..1)."""

    # Minimum darkening relative to the backdrop for a pixel to count as part of
    # the object outline. Clear plastic edges darken the backdrop by 30-70 %,
    # the clear body by roughly 5-15 %, and camera noise by 1-3 %.
    edge_threshold: float = 0.06
    # Pixels whose colourfulness (max - min channel) exceeds this are treated as
    # printed / solid parts. Raise it for tinted bottles (e.g. green glass).
    opaque_chroma: float = 0.25
    # Solid dark parts (e.g. a black cap) let less light through than this.
    # Thin dark outline strokes are excluded by shape, not by this value.
    opaque_darkness: float = 0.45
    # Ignore detections smaller than this fraction of the frame.
    min_area_fraction: float = 0.002

    @classmethod
    def from_percent(
        cls,
        edge_threshold_pct: float,
        opaque_chroma_pct: float,
        opaque_darkness_pct: float,
    ) -> "MatteParams":
        return cls(
            edge_threshold=_clamp01(edge_threshold_pct / 100.0),
            opaque_chroma=_clamp01(opaque_chroma_pct / 100.0),
            opaque_darkness=_clamp01(opaque_darkness_pct / 100.0),
        )


@dataclass(frozen=True)
class AugmentParams:
    """Per-object appearance randomisation applied while compositing.

    A white backdrop cannot record reflections or refraction, so the synthetic
    images would otherwise always show the same edge-darkened, distortion-free
    look. These augmentations widen that look; set a value to 0 to disable it.
    """

    # Probability (0..1) of adding a soft specular streak along the object.
    highlight_chance: float = 0.5
    # Maximum refraction displacement as a fraction of the object's width.
    refraction: float = 0.015
    # Clarity variation: T is raised to exp(u), u ~ U(-v, v).
    clarity_variation: float = 0.3

    @classmethod
    def from_percent(
        cls,
        highlight_pct: float,
        refraction_pct: float,
        clarity_variation_pct: float,
    ) -> "AugmentParams":
        return cls(
            highlight_chance=_clamp01(highlight_pct / 100.0),
            refraction=max(0.0, refraction_pct / 100.0),
            clarity_variation=max(0.0, clarity_variation_pct / 100.0),
        )


@dataclass
class Matte:
    """Result of :func:`extract_matte` for one frame (all arrays full-frame)."""

    silhouette: np.ndarray    # float32 H x W, 0..1
    opacity: np.ndarray       # float32 H x W, 0..1
    transmission: np.ndarray  # float32 H x W x 3 (BGR), 0..1
    backdrop: np.ndarray      # float32 H x W x 3 (BGR), 0..255
    bbox: tuple[int, int, int, int]  # x, y, w, h of the silhouette


# ── Small helpers ─────────────────────────────────────────────────────────────

def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _odd(size: float, minimum: int = 3) -> int:
    k = max(minimum, int(round(size)))
    return k if k % 2 == 1 else k + 1


def _ellipse(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _fill_holes(binary: np.ndarray) -> np.ndarray:
    """Fill every enclosed hole of a uint8 {0, 255} mask."""
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(binary)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def _remove_small_components(binary: np.ndarray, min_area: float) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def _darkening(image: np.ndarray, backdrop: np.ndarray) -> np.ndarray:
    """Largest per-channel relative darkening (backdrop - image) / backdrop, in 0..1."""
    relative = (backdrop - image) / np.maximum(backdrop, 1.0)
    return np.clip(relative.max(axis=2), 0.0, 1.0)


# ── Backdrop estimation ───────────────────────────────────────────────────────

def _fit_backdrop_surface(small: np.ndarray, threshold: float, degree: int = 3) -> np.ndarray:
    """Robust smooth-surface fit of the backdrop (handles vignetting / light falloff).

    A cubic polynomial in x, y is fitted to the image; pixels clearly darker than
    the current fit (the object) are excluded and the fit is repeated until the
    set of backdrop pixels stops changing.
    """
    h, w = small.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    xs = xs / max(1, w - 1) * 2.0 - 1.0
    ys = ys / max(1, h - 1) * 2.0 - 1.0
    terms = [
        (xs ** i) * (ys ** j)
        for i in range(degree + 1)
        for j in range(degree + 1 - i)
    ]
    design = np.stack([t.ravel() for t in terms], axis=1).astype(np.float64)
    luminance = small.mean(axis=2).ravel().astype(np.float64)

    keep = np.ones(luminance.shape[0], dtype=bool)
    for _ in range(8):
        coef, *_ = np.linalg.lstsq(design[keep], luminance[keep], rcond=None)
        fit = design @ coef
        residual = luminance - fit
        spread = 1.4826 * np.median(np.abs(residual[keep] - np.median(residual[keep])))
        tolerance = np.maximum(2.5 * spread, 0.5 * threshold * np.maximum(fit, 1.0))
        new_keep = residual > -tolerance
        if new_keep.mean() < 0.15:
            raise MatteError(
                "Could not find the white backdrop (less than 15% of the frame looks like "
                "backdrop). The backdrop must fill the frame around the object."
            )
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep

    channels = []
    for c in range(3):
        values = small[:, :, c].ravel().astype(np.float64)
        coef, *_ = np.linalg.lstsq(design[keep], values[keep], rcond=None)
        channels.append((design @ coef).reshape(h, w))
    return np.clip(np.stack(channels, axis=2), 1.0, 255.0).astype(np.float32)


def estimate_backdrop(frame: np.ndarray, threshold: float, work_side: int = 256) -> np.ndarray:
    """Estimate the empty white backdrop W behind the object (float32 BGR, 0..255).

    1. A robust smooth-surface fit gives a first backdrop that ignores the object.
    2. Everything darker than that surface by more than ``threshold`` (with its
       enclosed interior and a safety margin) is treated as object.
    3. The object area is filled from the surrounding real backdrop pixels with
       Telea inpainting, so W follows local shading the polynomial cannot model.
    """
    h, w = frame.shape[:2]
    scale = min(1.0, work_side / max(h, w))
    sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
    small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)

    surface = _fit_backdrop_surface(small, threshold)
    coarse = (_darkening(small, surface) > threshold).astype(np.uint8) * 255
    coarse = cv2.morphologyEx(coarse, cv2.MORPH_CLOSE, _ellipse(_odd(0.03 * min(sw, sh))))
    coarse = _fill_holes(coarse)
    coarse = cv2.dilate(coarse, _ellipse(_odd(0.04 * min(sw, sh))))
    if cv2.countNonZero(coarse) > 0.85 * sw * sh:
        raise MatteError(
            "The object (or dark surroundings) covers more than 85% of the frame, so the "
            "white backdrop cannot be measured. Film with more backdrop around the object."
        )

    small_u8 = np.clip(np.rint(small), 0, 255).astype(np.uint8)
    filled = cv2.inpaint(small_u8, coarse, 3, cv2.INPAINT_TELEA).astype(np.float32)
    filled = cv2.GaussianBlur(filled, (0, 0), sigmaX=max(1.0, min(sw, sh) / 100.0))
    backdrop = cv2.resize(filled, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.maximum(backdrop, 1.0)


# ── Matte extraction ──────────────────────────────────────────────────────────

def _silhouette(darkening: np.ndarray, params: MatteParams) -> np.ndarray:
    """Binary (uint8 0/255) mask of the whole object, transparent body included.

    The clear body barely darkens the backdrop, but its outline does. The outline
    is thresholded, closed, reduced to the largest connected component and
    filled. If the outline is not closed (fill covers far less than the convex
    hull), the hull is used instead: it keeps the true extent for the YOLO box,
    and the extra hull pixels are plain backdrop (T close to 1), so they
    composite as see-through.
    """
    h, w = darkening.shape
    min_dim = min(h, w)
    smoothed = cv2.GaussianBlur(darkening, (0, 0), sigmaX=1.0)
    binary = (smoothed > params.edge_threshold).astype(np.uint8) * 255
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, _ellipse(_odd(0.015 * min_dim)))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        raise MatteError("No object found: nothing is darker than the backdrop.")
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = 1 + int(np.argmax(areas))
    if areas.max() < params.min_area_fraction * h * w:
        raise MatteError("No object found: the largest detection is too small.")
    main = np.where(labels == best, 255, 0).astype(np.uint8)

    filled = _fill_holes(main)
    hull = np.zeros_like(main)
    cv2.fillConvexPoly(hull, cv2.convexHull(cv2.findNonZero(main)), 255)
    if cv2.countNonZero(filled) < 0.6 * cv2.countNonZero(hull):
        filled = hull
    return filled


def _solid_parts(
    frame: np.ndarray,
    transmission: np.ndarray,
    silhouette: np.ndarray,
    params: MatteParams,
) -> np.ndarray:
    """Binary (uint8 0/255) mask of the opaque parts (cap, label) inside the silhouette.

    Two cues, both measured against the backdrop:
    * colour: printed labels and coloured caps are colourful; clear plastic is not;
    * darkness: solid dark parts block most light. Thin dark outline strokes also
      block light, so the darkness cue is opened with a kernel wider than a
      stroke but narrower than a cap.
    Enclosed holes (e.g. white lettering on a coloured label) are filled.
    """
    _, _, box_w, box_h = cv2.boundingRect(silhouette)
    thickness = max(1, min(box_w, box_h))  # object width for an upright bottle
    inside = cv2.erode(silhouette, _ellipse(3)) > 0

    chroma = (frame.max(axis=2) - frame.min(axis=2)) / 255.0
    colored = ((chroma > params.opaque_chroma) & inside).astype(np.uint8) * 255
    colored = cv2.morphologyEx(colored, cv2.MORPH_OPEN, _ellipse(3))

    dark = ((transmission.mean(axis=2) < params.opaque_darkness) & inside).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, _ellipse(_odd(0.08 * thickness)))

    solid = cv2.bitwise_or(colored, dark)
    solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, _ellipse(_odd(0.03 * thickness)))
    solid = _remove_small_components(solid, 0.005 * cv2.countNonZero(silhouette))
    solid = _fill_holes(solid)
    return cv2.bitwise_and(solid, silhouette)


def extract_matte(frame: np.ndarray, params: MatteParams | None = None) -> Matte:
    """Compute silhouette, opacity and transmission for one BGR uint8 frame.

    Raises :class:`MatteError` when no object or no usable backdrop is found.
    """
    params = params or MatteParams()
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("extract_matte expects a 3-channel BGR image.")
    image = frame.astype(np.float32)

    backdrop = estimate_backdrop(image, params.edge_threshold)
    darkening = _darkening(image, backdrop)
    silhouette_u8 = _silhouette(darkening, params)
    transmission = np.clip(image / backdrop, 0.0, 1.0)
    solid_u8 = _solid_parts(image, transmission, silhouette_u8, params)

    silhouette = cv2.GaussianBlur(silhouette_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=0.7)
    opacity = cv2.GaussianBlur(solid_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=1.0)
    opacity = np.minimum(opacity, silhouette)
    return Matte(
        silhouette=np.clip(silhouette, 0.0, 1.0),
        opacity=np.clip(opacity, 0.0, 1.0),
        transmission=transmission.astype(np.float32),
        backdrop=backdrop,
        bbox=tuple(int(v) for v in cv2.boundingRect(silhouette_u8)),
    )


# ── File I/O ──────────────────────────────────────────────────────────────────

def _to_u8(values: np.ndarray, scale: float = 255.0) -> np.ndarray:
    return np.clip(np.rint(values * scale), 0, 255).astype(np.uint8)


def matte_images(frame: np.ndarray, matte: Matte) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (cut-out BGRA, mask gray, transmission BGRA) uint8 images for saving."""
    alpha = _to_u8(matte.silhouette)
    cutout = np.dstack([frame, alpha])
    mask = np.where(alpha > 0, 0, 255).astype(np.uint8)
    transmission = np.dstack([_to_u8(matte.transmission), _to_u8(matte.opacity)])
    return cutout, mask, transmission


def transmission_path_for(image_path: Path) -> Path:
    """Phase-1 convention: <class>/images/x.png -> <class>/transmission/x.png."""
    return image_path.parent.parent / TRANSMISSION_DIRNAME / image_path.name


def read_layers(cutout_path: Path, transmission_path: Path) -> np.ndarray | None:
    """Read a saved transparent object as an H x W x 8 float32 layer stack.

    Returns None if either file is missing or unreadable, or the sizes differ.
    """
    cutout = cv2.imread(str(cutout_path), cv2.IMREAD_UNCHANGED)
    transmission = cv2.imread(str(transmission_path), cv2.IMREAD_UNCHANGED)
    if cutout is None or transmission is None:
        return None
    if cutout.ndim != 3 or cutout.shape[2] != 4:
        return None
    if transmission.ndim != 3 or transmission.shape[2] != 4:
        return None
    if cutout.shape[:2] != transmission.shape[:2]:
        return None
    layers = np.empty(cutout.shape[:2] + (LAYER_CHANNELS,), dtype=np.float32)
    layers[..., LAYER_COLOR] = cutout[..., :3]
    layers[..., LAYER_TRANSMISSION] = transmission[..., :3] / 255.0
    layers[..., LAYER_OPACITY] = transmission[..., 3:4] / 255.0
    layers[..., LAYER_SILHOUETTE] = cutout[..., 3:4] / 255.0
    return layers


def is_layer_stack(obj) -> bool:
    """True if ``obj`` is a transparent-object layer stack (numpy HWC or torch CHW)."""
    if isinstance(obj, torch.Tensor):
        return obj.ndim == 3 and obj.shape[0] == LAYER_CHANNELS
    if isinstance(obj, np.ndarray):
        return obj.ndim == 3 and obj.shape[2] == LAYER_CHANNELS
    return False


# ── Compositing ───────────────────────────────────────────────────────────────

def composite(
    background: torch.Tensor,
    layers: torch.Tensor,
    flow: torch.Tensor | None = None,
    highlight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Composite a layer stack over a background of the same size.

    background: 3 x H x W float (0..255); layers: 8 x H x W float;
    flow: optional 2 x H x W refraction displacement in pixels (dx, dy);
    highlight: optional 1 x H x W additive specular term (0..1).
    Returns 3 x H x W float clamped to 0..255.
    """
    color = layers[LAYER_COLOR]
    transmission = layers[LAYER_TRANSMISSION]
    opacity = layers[LAYER_OPACITY]
    silhouette = layers[LAYER_SILHOUETTE]

    seen = background if flow is None else _warp(background, flow)
    body = transmission * seen
    if highlight is not None:
        body = body + 255.0 * highlight
    inside = opacity * color + (1.0 - opacity) * body
    out = (1.0 - silhouette) * background + silhouette * inside
    return out.clamp(0.0, 255.0)


def _warp(image: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Sample ``image`` (C x H x W) at pixel positions displaced by ``flow`` (2 x H x W)."""
    _, h, w = image.shape
    ys = torch.arange(h, device=image.device, dtype=image.dtype)
    xs = torch.arange(w, device=image.device, dtype=image.dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    # align_corners=False: pixel centre i maps to (2i + 1) / size - 1.
    norm_x = (2.0 * (grid_x + flow[0]) + 1.0) / w - 1.0
    norm_y = (2.0 * (grid_y + flow[1]) + 1.0) / h - 1.0
    grid = torch.stack((norm_x, norm_y), dim=-1).unsqueeze(0)
    return torch_functional.grid_sample(
        image.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=False,
    ).squeeze(0)


def _refraction_flow(height: int, width: int, amplitude: float, seed: int) -> np.ndarray:
    """Smooth random displacement field (2 x H x W, pixels), strongest across the object."""
    generator = np.random.default_rng(seed)
    along = max(2, int(round(3 * max(height, width) / max(1, min(height, width)))))
    cells = (along, 3) if height >= width else (3, along)
    noise = generator.standard_normal(cells + (2,)).astype(np.float32)
    field = cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)
    field /= max(float(np.abs(field).max()), 1e-6)
    across, lengthwise = (0, 1) if height >= width else (1, 0)
    flow = np.empty((2, height, width), dtype=np.float32)
    flow[across] = field[..., 0] * amplitude
    flow[lengthwise] = field[..., 1] * amplitude * 0.3
    return flow


def _highlight(height: int, width: int, center: float, sigma: float, strength: float) -> np.ndarray:
    """Soft specular streak running along the object's long axis (1 x H x W, 0..1)."""
    if height >= width:
        across = np.arange(width, dtype=np.float32)
        profile = np.exp(-0.5 * ((across - center * width) / max(1.0, sigma * width)) ** 2)
        along = np.sin(np.pi * (np.arange(height, dtype=np.float32) + 0.5) / height) ** 0.5
        streak = along[:, None] * profile[None, :]
    else:
        across = np.arange(height, dtype=np.float32)
        profile = np.exp(-0.5 * ((across - center * height) / max(1.0, sigma * height)) ** 2)
        along = np.sin(np.pi * (np.arange(width, dtype=np.float32) + 0.5) / width) ** 0.5
        streak = profile[:, None] * along[None, :]
    return (strength * streak)[None].astype(np.float32)


def paste_layers(
    canvas,
    layers,
    x: int,
    y: int,
    width: int,
    height: int,
    rng: random.Random,
    augment: AugmentParams,
    nearest: bool = False,
) -> None:
    """Resize a layer stack to ``width`` x ``height``, place its top-left corner at
    (x, y) and composite it onto ``canvas`` in place. Parts outside the canvas
    are clipped.

    canvas: numpy uint8 H x W x 3 (CPU synthesis) or torch float 3 x H x W (GPU).
    layers: numpy float32 h x w x 8 or torch float 8 x h x w.
    """
    if isinstance(canvas, np.ndarray):
        canvas_h, canvas_w = canvas.shape[:2]
        device = torch.device("cpu")
    else:
        canvas_h, canvas_w = int(canvas.shape[1]), int(canvas.shape[2])
        device = canvas.device

    src_x, src_y = max(0, -x), max(0, -y)
    dst_x, dst_y = max(0, x), max(0, y)
    paste_w = min(width - src_x, canvas_w - dst_x)
    paste_h = min(height - src_y, canvas_h - dst_y)
    if paste_w <= 0 or paste_h <= 0:
        return

    # Draw every random value up front so results depend only on the RNG state.
    gamma = math.exp(rng.uniform(-augment.clarity_variation, augment.clarity_variation)) \
        if augment.clarity_variation > 0 else 1.0
    highlight_args = None
    if augment.highlight_chance > 0 and rng.random() < augment.highlight_chance:
        highlight_args = (rng.uniform(0.2, 0.8), rng.uniform(0.02, 0.06), rng.uniform(0.2, 0.55))
    flow_args = None
    if augment.refraction > 0:
        amplitude = rng.uniform(0.3, 1.0) * augment.refraction * min(width, height)
        if amplitude >= 0.25:
            flow_args = (amplitude, rng.getrandbits(32))

    if isinstance(layers, np.ndarray):
        stack = torch.from_numpy(np.ascontiguousarray(layers)).permute(2, 0, 1)
    else:
        stack = layers
    stack = stack.to(device=device, dtype=torch.float32).unsqueeze(0)
    if nearest:
        stack = torch_functional.interpolate(stack, size=(height, width), mode="nearest")
    else:
        stack = torch_functional.interpolate(
            stack, size=(height, width), mode="bilinear", align_corners=False, antialias=True,
        )
    stack = stack.squeeze(0)
    stack[LAYER_TRANSMISSION] = stack[LAYER_TRANSMISSION].clamp(0.0, 1.0) ** gamma

    region = (slice(None), slice(src_y, src_y + paste_h), slice(src_x, src_x + paste_w))
    crop = stack[region]
    highlight = None
    if highlight_args is not None:
        full = torch.from_numpy(_highlight(height, width, *highlight_args)).to(device)
        highlight = full[region]
    flow = None
    if flow_args is not None:
        full = torch.from_numpy(_refraction_flow(height, width, *flow_args)).to(device)
        flow = full[region]

    if isinstance(canvas, np.ndarray):
        roi = canvas[dst_y:dst_y + paste_h, dst_x:dst_x + paste_w]
        background = torch.from_numpy(roi).permute(2, 0, 1).to(torch.float32)
        out = composite(background, crop, flow, highlight)
        roi[...] = out.permute(1, 2, 0).round().to(torch.uint8).numpy()
    else:
        background = canvas[:, dst_y:dst_y + paste_h, dst_x:dst_x + paste_w]
        canvas[:, dst_y:dst_y + paste_h, dst_x:dst_x + paste_w] = composite(
            background, crop, flow, highlight,
        )


# ── Visualisation (review grid and debug output) ──────────────────────────────

def checkerboard(height: int, width: int, cell: int = 24) -> np.ndarray:
    """Mid-grey checkerboard (uint8 BGR), the usual way to show transparency."""
    ys, xs = np.mgrid[0:height, 0:width]
    board = np.where((ys // cell + xs // cell) % 2 == 1, 150, 90).astype(np.uint8)
    return np.dstack([board, board, board])


def overlay(frame: np.ndarray, silhouette: np.ndarray, opacity: np.ndarray) -> np.ndarray:
    """Frame with the silhouette outlined in green and solid parts tinted orange."""
    out = frame.copy()
    solid = opacity > 0.5
    tint = np.zeros_like(out)
    tint[solid] = (0, 140, 255)
    out = np.where(solid[..., None], cv2.addWeighted(out, 0.55, tint, 0.45, 0), out)
    outline = (silhouette > 0.5).astype(np.uint8) * 255
    contours, _ = cv2.findContours(outline, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    thickness = max(2, int(round(min(frame.shape[:2]) / 300)))
    cv2.drawContours(out, contours, -1, (0, 200, 0), thickness)
    return out


def preview_on_checkerboard(layers: np.ndarray) -> np.ndarray:
    """Composite a full-frame layer stack over a checkerboard (no augmentation)."""
    h, w = layers.shape[:2]
    background = torch.from_numpy(checkerboard(h, w)).permute(2, 0, 1).to(torch.float32)
    stack = torch.from_numpy(np.ascontiguousarray(layers)).permute(2, 0, 1)
    out = composite(background, stack)
    return out.permute(1, 2, 0).round().to(torch.uint8).numpy()


def review_image(cutout_path: Path, transmission_path: Path, max_side: int = 960) -> np.ndarray | None:
    """Side-by-side review panel: outline overlay | composite on a checkerboard."""
    layers = read_layers(cutout_path, transmission_path)
    if layers is None:
        return None
    frame = np.clip(np.rint(layers[..., LAYER_COLOR]), 0, 255).astype(np.uint8)
    left = overlay(frame, layers[..., LAYER_SILHOUETTE][..., 0], layers[..., LAYER_OPACITY][..., 0])
    right = preview_on_checkerboard(layers)
    panel = np.hstack([left, right])
    scale = min(1.0, max_side / max(panel.shape[:2]))
    if scale < 1.0:
        panel = cv2.resize(panel, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return panel


def debug_panel(frame: np.ndarray, matte: Matte, max_side: int = 1600) -> np.ndarray:
    """Four-up panel: frame | outline + solid parts | transmission | checkerboard composite."""
    layers = np.empty(frame.shape[:2] + (LAYER_CHANNELS,), dtype=np.float32)
    layers[..., LAYER_COLOR] = frame
    layers[..., LAYER_TRANSMISSION] = matte.transmission
    layers[..., LAYER_OPACITY] = matte.opacity[..., None]
    layers[..., LAYER_SILHOUETTE] = matte.silhouette[..., None]
    transmission_view = _to_u8(matte.transmission)
    panel = np.hstack([
        frame,
        overlay(frame, matte.silhouette, matte.opacity),
        transmission_view,
        preview_on_checkerboard(layers),
    ])
    scale = min(1.0, max_side / max(panel.shape[:2]))
    if scale < 1.0:
        panel = cv2.resize(panel, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return panel
