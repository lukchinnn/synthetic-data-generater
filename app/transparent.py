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

Measuring the layers (tools/transparent_matte.py)
-------------------------------------------------
* S: a dichotomous-segmentation model (ISNet) per frame, checked against a
  majority vote over the same video (fixed camera + turntable).
* W: the backdrop around the object, inpainted into the object area.
* T: frame / W.
* O: printed areas (colour shift or dense detail in T), plus the cap and label
  as whole parts from a promptable segmentation model (SAM), because white
  parts look exactly like the white backdrop.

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
    """Tuning knobs for the matting step. All values are fractions (0..1)."""

    # Segmentation-model confidence (alpha) at which a pixel belongs to the object.
    mask_threshold: float = 0.5
    # Printed areas (label text, logos, coloured parts) shift the colour of the
    # light relative to the backdrop by more than this ...
    print_chroma: float = 0.12
    # ... or contain fine detail (local contrast of the transmission map) above this.
    print_texture: float = 0.02

    @classmethod
    def from_percent(
        cls,
        mask_threshold_pct: float,
        print_chroma_pct: float,
        print_texture_pct: float,
    ) -> "MatteParams":
        return cls(
            mask_threshold=_clamp01(mask_threshold_pct / 100.0),
            print_chroma=_clamp01(print_chroma_pct / 100.0),
            print_texture=_clamp01(print_texture_pct / 100.0),
        )


@dataclass(frozen=True)
class AugmentParams:
    """Per-object appearance randomisation applied while compositing.

    A white backdrop records how the plastic *blocks* light, but not how it
    *reflects* it, and no refraction. Without help a clear body would almost
    vanish on dark backgrounds, so these augmentations add the missing light;
    set a value to 0 to disable it.
    """

    # Probability (0..1) of adding a soft specular streak along the object.
    highlight_chance: float = 0.5
    # Maximum refraction displacement as a fraction of the object's width.
    refraction: float = 0.015
    # Clarity variation: T is raised to exp(u), u ~ U(-v, v).
    clarity_variation: float = 0.3
    # Maximum "edge light": outlines and ridges (where the plastic bends light)
    # catch up to this share of full brightness, so the bottle stays visible on
    # dark backgrounds the way real bottles do.
    edge_light: float = 0.5

    @classmethod
    def from_percent(
        cls,
        highlight_pct: float,
        refraction_pct: float,
        clarity_variation_pct: float,
        edge_light_pct: float = 50.0,
    ) -> "AugmentParams":
        return cls(
            highlight_chance=_clamp01(highlight_pct / 100.0),
            refraction=max(0.0, refraction_pct / 100.0),
            clarity_variation=max(0.0, clarity_variation_pct / 100.0),
            edge_light=_clamp01(edge_light_pct / 100.0),
        )


@dataclass
class Matte:
    """Result of :func:`assemble_matte` for one frame (all arrays full-frame)."""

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


def _object_width(silhouette: np.ndarray) -> int:
    """Width of an upright object (shorter side of the silhouette's box), in pixels."""
    _, _, box_w, box_h = cv2.boundingRect(silhouette)
    return max(1, min(box_w, box_h))


# ── Silhouette (whole object) ─────────────────────────────────────────────────
#
# Clear plastic on a bright backdrop has faint, broken outlines and a white cap
# is white-on-white, so the silhouette comes from a dichotomous-segmentation
# model (ISNet, run by tools/transparent_matte.py). With a fixed camera and a
# turntable the object stays in place, so a per-video majority vote of the
# model's masks removes the occasional frame where it also grabs the turntable.

def object_mask(alpha: np.ndarray, threshold: float, gate: np.ndarray | None = None) -> np.ndarray:
    """Binary (uint8 0/255) object mask from a segmentation alpha (uint8 0..255).

    Pixels at or above ``threshold`` (optionally only inside ``gate``) are kept;
    the largest connected region is returned with its holes filled.
    """
    binary = alpha >= max(1, int(round(threshold * 255)))
    if gate is not None:
        binary &= gate > 0
    binary = binary.astype(np.uint8) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        raise MatteError("The segmentation model found no object in this frame.")
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return _fill_holes(np.where(labels == best, 255, 0).astype(np.uint8))


def mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    a, b = first > 0, second > 0
    union = int(np.count_nonzero(a | b))
    return int(np.count_nonzero(a & b)) / union if union else 0.0


def consensus_gate(votes: np.ndarray, count: int, margin_fraction: float = 0.015) -> np.ndarray:
    """Majority-vote mask of ``count`` frames (``votes`` = per-pixel count of frames
    that marked the pixel), grown by a margin (fraction of the frame height) to
    allow for small wobble. Returns uint8 0/255."""
    majority = np.where(votes.astype(np.int64) * 2 > count, 255, 0).astype(np.uint8)
    return cv2.dilate(majority, _ellipse(_odd(margin_fraction * majority.shape[0])))


# ── Backdrop and transmission ─────────────────────────────────────────────────

def estimate_backdrop(frame: np.ndarray, silhouette: np.ndarray, work_side: int = 480) -> np.ndarray:
    """Estimate the empty white backdrop W behind the object (float32 BGR, 0..255).

    The object area (plus a margin) is filled in from the surrounding backdrop
    with Telea inpainting at reduced resolution, then smoothed, so W follows the
    real lighting gradient and vignetting around the object.
    """
    h, w = frame.shape[:2]
    scale = min(1.0, work_side / max(h, w))
    sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
    small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
    hole = cv2.dilate(silhouette, _ellipse(_odd(0.02 * min(h, w))))
    hole = cv2.resize(hole, (sw, sh), interpolation=cv2.INTER_NEAREST)
    if cv2.countNonZero(hole) > 0.85 * sw * sh:
        raise MatteError(
            "The object covers more than 85% of the frame, so the white backdrop "
            "cannot be measured. Film with more backdrop around the object."
        )
    small_u8 = np.clip(np.rint(small), 0, 255).astype(np.uint8)
    filled = cv2.inpaint(small_u8, hole, 3, cv2.INPAINT_TELEA).astype(np.float32)
    filled = cv2.GaussianBlur(filled, (0, 0), sigmaX=max(1.0, min(sw, sh) / 90.0))
    backdrop = cv2.resize(filled, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.maximum(backdrop, 1.0)


def measure_transmission(frame: np.ndarray, silhouette: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(backdrop, transmission) for a BGR frame: T = frame / backdrop, clipped to 0..1."""
    image = frame.astype(np.float32)
    backdrop = estimate_backdrop(image, silhouette)
    return backdrop, np.clip(image / backdrop, 0.0, 1.0)


# ── Solid parts (cap, label) ──────────────────────────────────────────────────
#
# Clear plastic passes the backdrop's light almost unchanged: the same colour,
# smooth apart from thin outline strokes and droplets. Print shifts the colour
# and adds dense fine detail, which finds the label's printed area. Plain white
# parts (a white cap, the white background of a label) look like the backdrop,
# so tools/transparent_matte.py asks a promptable segmentation model (SAM) for
# the whole part, using the prompt points computed below.

def print_regions(transmission: np.ndarray, silhouette: np.ndarray, params: MatteParams) -> np.ndarray:
    """Filled uint8 0/255 mask of printed / coloured areas inside the silhouette."""
    width = _object_width(silhouette)
    luminance = transmission.mean(axis=2)
    chroma = transmission.max(axis=2) - transmission.min(axis=2)
    detail = np.abs(cv2.Laplacian(cv2.GaussianBlur(luminance, (0, 0), 1.0), cv2.CV_32F))
    detail = cv2.GaussianBlur(detail, (0, 0), 0.006 * width + 1.0)
    # Stay clear of the outline, which is always dark and detailed.
    inner = cv2.erode(silhouette, _ellipse(_odd(0.04 * width))) > 0
    evidence = ((chroma > params.print_chroma) | (detail > params.print_texture)) & inner
    evidence = evidence.astype(np.uint8) * 255
    evidence = cv2.morphologyEx(evidence, cv2.MORPH_CLOSE, _ellipse(_odd(0.06 * width)))
    evidence = cv2.morphologyEx(evidence, cv2.MORPH_OPEN, _ellipse(_odd(0.03 * width)))
    evidence = _remove_small_components(evidence, 0.02 * cv2.countNonZero(silhouette))
    return cv2.bitwise_and(_fill_holes(evidence), silhouette)


def cap_prompt(silhouette: np.ndarray) -> tuple[int, int]:
    """Point just below the top of the silhouette, centred on it (where a cap sits)."""
    _, y, _, h = cv2.boundingRect(silhouette)
    row_y = y + max(1, int(round(0.03 * h)))
    xs = np.flatnonzero(silhouette[row_y])
    if xs.size == 0:
        xs = np.flatnonzero(silhouette.any(axis=0))
    return int(round(xs.mean())), int(row_y)


def print_prompts(print_mask: np.ndarray, silhouette: np.ndarray, count: int = 3) -> list[tuple[int, int]]:
    """Up to ``count`` well-separated points in the densest printed areas."""
    if cv2.countNonZero(print_mask) == 0:
        return []
    width = _object_width(silhouette)
    density = cv2.GaussianBlur((print_mask > 0).astype(np.float32), (0, 0), 0.08 * width)
    density[print_mask == 0] = 0.0
    points: list[tuple[int, int]] = []
    min_distance = 0.25 * width
    for _ in range(count):
        y, x = np.unravel_index(int(np.argmax(density)), density.shape)
        if density[y, x] <= 0:
            break
        points.append((int(x), int(y)))
        cv2.circle(density, (int(x), int(y)), int(min_distance), 0.0, thickness=-1)
    return points


def accept_part(part: np.ndarray, silhouette: np.ndarray, max_fraction: float) -> np.ndarray | None:
    """A segmented part restricted to the silhouette (uint8 0/255), or None when it
    is empty or too large to be a part (the model returned the whole object)."""
    clipped = np.where((part > 0) & (silhouette > 0), 255, 0).astype(np.uint8)
    area = cv2.countNonZero(clipped)
    if area == 0 or area > max_fraction * cv2.countNonZero(silhouette):
        return None
    return clipped


def plausible_cap(part: np.ndarray, silhouette: np.ndarray) -> bool:
    """A cap starts at the top of the object and is short."""
    _, sy, _, sh = cv2.boundingRect(silhouette)
    _, py, _, ph = cv2.boundingRect(part)
    return py <= sy + 0.1 * sh and ph <= 0.2 * sh


def supported_by_print(part: np.ndarray, printed: np.ndarray, min_share: float = 0.5) -> bool:
    """A label found from a print prompt must mostly overlap the detected print.

    Guards against the segmentation model returning a large stretch of clear
    plastic, which would then be pasted as solid (milky) material.
    """
    width = _object_width(printed) if cv2.countNonZero(printed) else 1
    support = cv2.dilate(printed, _ellipse(_odd(0.05 * width)))
    area = cv2.countNonZero(part)
    return area > 0 and cv2.countNonZero(cv2.bitwise_and(part, support)) >= min_share * area


# ── Assembling the layers ─────────────────────────────────────────────────────

def assemble_matte(
    alpha: np.ndarray,
    silhouette: np.ndarray,
    solid: np.ndarray,
    backdrop: np.ndarray,
    transmission: np.ndarray,
) -> Matte:
    """Combine the measured pieces into soft layers.

    The silhouette edge takes the model's soft alpha (anti-aliased outline);
    the interior is fully covered. Solid parts get a slightly feathered edge.
    """
    inside = cv2.erode(silhouette, _ellipse(3)) > 0
    near = cv2.dilate(silhouette, _ellipse(5)) > 0
    coverage = np.where(near, alpha.astype(np.float32) / 255.0, 0.0)
    coverage[inside] = 1.0
    opacity = cv2.GaussianBlur((solid > 0).astype(np.float32), (0, 0), sigmaX=1.0)
    opacity = np.minimum(opacity, coverage)
    return Matte(
        silhouette=np.clip(coverage, 0.0, 1.0).astype(np.float32),
        opacity=np.clip(opacity, 0.0, 1.0).astype(np.float32),
        transmission=transmission.astype(np.float32),
        backdrop=backdrop,
        bbox=tuple(int(v) for v in cv2.boundingRect((coverage > 0).astype(np.uint8))),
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
    edge_light = rng.uniform(0.0, augment.edge_light) if augment.edge_light > 0 else 0.0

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
    if edge_light > 0:
        # Where the plastic bends light away (outline, ridges) it also reflects it.
        rim = edge_light * (1.0 - crop[LAYER_TRANSMISSION].mean(dim=0, keepdim=True))
        highlight = rim if highlight is None else highlight + rim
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
