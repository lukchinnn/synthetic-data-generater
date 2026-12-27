"""Tests for transparent-object support (app/transparent.py and its server wiring).

Run from the project root:  python3 -m pytest tests -q
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "app"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import server as S  # noqa: E402
import transparent as T  # noqa: E402
from synthetic_bottle import render_bottle  # noqa: E402

NO_AUGMENT = T.AugmentParams(highlight_chance=0.0, refraction=0.0, clarity_variation=0.0, edge_light=0.0)
MODELS_READY = (
    (Path.home() / ".u2net" / "isnet-general-use.onnx").exists()
    and (PROJECT_DIR / "models" / "sam2.1_b.pt").exists()
)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum()) / max(1, int((a | b).sum()))


def matte_bottle(shot, params: T.MatteParams | None = None) -> T.Matte:
    """Run the measurement steps on a rendered bottle.

    The segmentation models are stood in for by ground truth: the rendered
    silhouette plays the ISNet alpha and the rendered cap plays SAM's cap mask.
    """
    params = params or T.MatteParams()
    alpha = np.clip(np.rint(shot.silhouette * 255), 0, 255).astype(np.uint8)
    silhouette = T.object_mask(alpha, params.mask_threshold)
    backdrop, transmission = T.measure_transmission(shot.frame, silhouette)
    printed = T.print_regions(transmission, silhouette, params)
    cap = np.where(shot.cap, 255, 0).astype(np.uint8)
    solid = cv2.bitwise_or(printed, cap)
    return T.assemble_matte(alpha, silhouette, solid, backdrop, transmission)


def save_bottle(directory: Path, name: str, **render_kwargs) -> tuple[Path, Path, Path]:
    """Matte a rendered bottle and save it in the Phase-1 layout under ``directory``."""
    shot = render_bottle(**render_kwargs)
    matte = matte_bottle(shot)
    cutout, mask, transmission = T.matte_images(shot.frame, matte)
    paths = (
        directory / "images" / name,
        directory / "masks" / name,
        directory / T.TRANSMISSION_DIRNAME / name,
    )
    for path, image in zip(paths, (cutout, mask, transmission)):
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), image)
    return paths


# ── Silhouette ────────────────────────────────────────────────────────────────

def test_object_mask_keeps_largest_region_and_fills_holes():
    alpha = np.zeros((100, 80), np.uint8)
    alpha[10:90, 20:60] = 230
    alpha[40:50, 30:50] = 40   # low-confidence hole inside the object
    alpha[5:10, 70:75] = 255   # small separate blob
    mask = T.object_mask(alpha, 0.5)
    expected = np.zeros_like(alpha)
    expected[10:90, 20:60] = 255
    np.testing.assert_array_equal(mask, expected)
    with pytest.raises(T.MatteError):
        T.object_mask(np.zeros((10, 10), np.uint8), 0.5)


def test_video_vote_removes_turntable_seen_in_few_frames():
    bottle = np.zeros((200, 120), np.uint8)
    bottle[20:170, 45:75] = 255
    with_turntable = bottle.copy()
    cv2.ellipse(with_turntable, (60, 170), (55, 20), 0, 0, 360, 255, -1)
    frames = [bottle] * 7 + [with_turntable] * 3
    votes = np.zeros(bottle.shape, np.uint16)
    for mask in frames:
        votes += mask > 0
    gate = T.consensus_gate(votes, len(frames), margin_fraction=0.01)
    gated = T.object_mask(with_turntable, 0.5, gate)
    assert T.mask_iou(gated, bottle) > 0.95
    assert T.mask_iou(with_turntable, bottle) < 0.8


# ── Backdrop, transmission and solid parts ────────────────────────────────────

@pytest.mark.parametrize("shadow", [0.0, 0.08])
def test_transmission_is_measured_against_the_backdrop(shadow):
    shot = render_bottle(shadow=shadow)
    matte = matte_bottle(shot)
    clear_body = (shot.silhouette > 0.5) & ~shot.solid
    core = cv2.erode(clear_body.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    assert np.abs(matte.transmission[core] - shot.transmission[core]).mean() < 0.02


def test_print_regions_find_the_label_but_not_the_clear_body():
    for kwargs in ({}, {"width": 1080, "height": 1920, "label_shift": 40, "seed": 3}):
        shot = render_bottle(**kwargs)
        alpha = np.clip(np.rint(shot.silhouette * 255), 0, 255).astype(np.uint8)
        silhouette = T.object_mask(alpha, 0.5)
        _, transmission = T.measure_transmission(shot.frame, silhouette)
        printed = T.print_regions(transmission, silhouette, T.MatteParams()) > 0
        label = shot.solid & ~shot.cap
        assert iou(printed & ~shot.cap, label) > 0.85
        # Smoothing may extend a part by a few pixels; anything further out is a
        # false detection in the clear body.
        margin = max(3, round(0.01 * shot.frame.shape[0]))
        near_parts = cv2.dilate(shot.solid.astype(np.uint8), np.ones((2 * margin + 1,) * 2, np.uint8)) > 0
        clear_body = (shot.silhouette > 0.5) & ~near_parts
        assert (printed & clear_body).sum() < 0.01 * clear_body.sum()


def test_prompt_points_land_on_the_parts():
    shot = render_bottle()
    alpha = np.clip(np.rint(shot.silhouette * 255), 0, 255).astype(np.uint8)
    silhouette = T.object_mask(alpha, 0.5)
    x, y = T.cap_prompt(silhouette)
    assert shot.cap[y, x]
    _, transmission = T.measure_transmission(shot.frame, silhouette)
    printed = T.print_regions(transmission, silhouette, T.MatteParams())
    points = T.print_prompts(printed, silhouette)
    assert points and all(printed[py, px] > 0 for px, py in points)
    assert T.print_prompts(np.zeros_like(printed), silhouette) == []


def test_accept_part_rejects_whole_object_and_empty_masks():
    silhouette = np.zeros((100, 50), np.uint8)
    silhouette[10:90, 10:40] = 255
    cap = np.zeros_like(silhouette)
    cap[5:20, 10:40] = 255  # partly outside the silhouette
    accepted = T.accept_part(cap, silhouette, 0.25)
    assert accepted is not None and accepted[5:10].max() == 0 and accepted[10:20, 10:40].min() == 255
    assert T.accept_part(silhouette, silhouette, 0.25) is None
    assert T.accept_part(np.zeros_like(silhouette), silhouette, 0.25) is None


def test_matte_layers_and_box():
    shot = render_bottle()
    matte = matte_bottle(shot)
    gt = shot.silhouette > 0.5
    assert iou(matte.silhouette > 0.5, gt) > 0.97
    gx, gy, gw, gh = cv2.boundingRect(gt.astype(np.uint8))
    x, y, w, h = matte.bbox
    assert abs(x - gx) <= 3 and abs(y - gy) <= 3 and abs(w - gw) <= 6 and abs(h - gh) <= 6
    assert iou(matte.opacity > 0.5, shot.solid) > 0.85


def test_params_from_percent():
    params = T.MatteParams.from_percent(50, 12, 2)
    assert params.mask_threshold == pytest.approx(0.5)
    assert params.print_chroma == pytest.approx(0.12)
    assert params.print_texture == pytest.approx(0.02)
    augment = T.AugmentParams.from_percent(150, 1.5, 30, 60)
    assert augment.highlight_chance == 1.0  # clamped
    assert augment.refraction == pytest.approx(0.015)
    assert augment.clarity_variation == pytest.approx(0.3)
    assert augment.edge_light == pytest.approx(0.6)


@pytest.mark.skipif(not MODELS_READY, reason="ISNet / SAM 2 weights not downloaded")
def test_matting_tool_end_to_end(tmp_path):
    """tools/transparent_matte.py with the real models on a short rendered clip."""
    import subprocess

    frames = tmp_path / "frames" / "bottle"
    frames.mkdir(parents=True)
    for i in range(6):
        shot = render_bottle(offset_x=3 * i, label_shift=8 * i, seed=i)
        cv2.imwrite(str(frames / f"clip_frame_{i:06d}.png"), shot.frame)
    out = tmp_path / "out"
    command = [
        sys.executable, str(PROJECT_DIR / "tools" / "transparent_matte.py"),
        "--input", str(frames), "--output", str(out / "cut"), "--mask-output", str(out / "mask"),
        "--transmission-output", str(out / "trans"),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=900)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert "6 frame(s) written" in result.stdout
    shot = render_bottle(seed=0)
    layers = T.read_layers(out / "cut" / "clip_frame_000000.png", out / "trans" / "clip_frame_000000.png")
    assert iou(layers[..., 7] > 0.5, shot.silhouette > 0.5) > 0.9
    assert iou(layers[..., 6] > 0.5, shot.solid) > 0.75


# ── File format ───────────────────────────────────────────────────────────────

def test_saved_files_round_trip(tmp_path):
    shot = render_bottle()
    matte = matte_bottle(shot)
    cutout_path, mask_path, transmission_path = save_bottle(tmp_path, "bottle.png")

    assert T.transmission_path_for(cutout_path) == transmission_path
    layers = T.read_layers(cutout_path, transmission_path)
    assert layers is not None and layers.shape == shot.frame.shape[:2] + (T.LAYER_CHANNELS,)
    assert T.is_layer_stack(layers)
    np.testing.assert_array_equal(layers[..., T.LAYER_COLOR], shot.frame)
    np.testing.assert_allclose(layers[..., T.LAYER_TRANSMISSION], matte.transmission, atol=0.5 / 255 + 1e-6)
    np.testing.assert_allclose(layers[..., 6], matte.opacity, atol=0.5 / 255 + 1e-6)
    np.testing.assert_allclose(layers[..., 7], matte.silhouette, atol=0.5 / 255 + 1e-6)

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    assert set(np.unique(mask)) <= {0, 255}
    np.testing.assert_array_equal(mask == 0, layers[..., 7] > 0)


def test_read_layers_rejects_missing_or_mismatched_files(tmp_path):
    cutout_path, _, transmission_path = save_bottle(tmp_path, "bottle.png")
    assert T.read_layers(cutout_path, tmp_path / "missing.png") is None
    small = np.zeros((10, 10, 4), np.uint8)
    assert cv2.imwrite(str(transmission_path), small)
    assert T.read_layers(cutout_path, transmission_path) is None


# ── Compositing ───────────────────────────────────────────────────────────────

def make_layers(h, w, color, transmission, opacity, silhouette) -> torch.Tensor:
    layers = torch.empty(T.LAYER_CHANNELS, h, w)
    layers[T.LAYER_COLOR] = torch.tensor(color, dtype=torch.float32).view(3, 1, 1)
    layers[T.LAYER_TRANSMISSION] = torch.tensor(transmission, dtype=torch.float32).view(3, 1, 1)
    layers[T.LAYER_OPACITY] = opacity
    layers[T.LAYER_SILHOUETTE] = silhouette
    return layers


def test_composite_follows_the_model():
    background = torch.tensor([100.0, 150.0, 200.0]).view(3, 1, 1).expand(3, 4, 4).clone()
    # Clear body: background seen through, attenuated by the transmission.
    clear = make_layers(4, 4, (10, 20, 30), (0.9, 0.8, 0.5), 0.0, 1.0)
    expected = torch.tensor([90.0, 120.0, 100.0]).view(3, 1, 1).expand(3, 4, 4)
    torch.testing.assert_close(T.composite(background, clear), expected)
    # Solid part: its own colour.
    solid = make_layers(4, 4, (10, 20, 30), (0.9, 0.8, 0.5), 1.0, 1.0)
    torch.testing.assert_close(T.composite(background, solid), solid[T.LAYER_COLOR])
    # Outside the silhouette: untouched background.
    outside = make_layers(4, 4, (10, 20, 30), (0.0, 0.0, 0.0), 1.0, 0.0)
    torch.testing.assert_close(T.composite(background, outside), background)
    # Highlight brightens only the see-through body and is clamped to 255.
    highlight = torch.ones(1, 4, 4)
    out = T.composite(background, clear, highlight=highlight)
    assert torch.all(out == 255.0)
    torch.testing.assert_close(T.composite(background, solid, highlight=highlight), solid[T.LAYER_COLOR])


def test_zero_refraction_flow_is_identity():
    background = torch.rand(3, 20, 30) * 255
    layers = make_layers(20, 30, (0, 0, 0), (1.0, 1.0, 1.0), 0.0, 1.0)
    flow = torch.zeros(2, 20, 30)
    torch.testing.assert_close(T.composite(background, layers, flow=flow), background, atol=1e-3, rtol=0)


def test_paste_layers_clips_to_canvas_and_matches_composite():
    canvas = np.full((40, 50, 3), (30, 120, 200), np.uint8)
    layers = np.empty((10, 10, T.LAYER_CHANNELS), np.float32)
    layers[..., T.LAYER_COLOR] = (0, 0, 255)
    layers[..., T.LAYER_TRANSMISSION] = 0.5
    layers[..., 6] = 0.0
    layers[..., 6][:, :5] = 1.0  # left half solid red, right half clear
    layers[..., 7] = 1.0
    T.paste_layers(canvas, layers, -3, 35, 10, 10, random.Random(0), NO_AUGMENT, nearest=True)
    # Only the visible 7 x 5 region changed.
    np.testing.assert_array_equal(canvas[:35], np.full((35, 50, 3), (30, 120, 200), np.uint8))
    np.testing.assert_array_equal(canvas[35:, 7:], np.full((5, 43, 3), (30, 120, 200), np.uint8))
    np.testing.assert_array_equal(canvas[35:, :2], np.full((5, 2, 3), (0, 0, 255), np.uint8))
    np.testing.assert_array_equal(canvas[35:, 2:7], np.full((5, 5, 3), (15, 60, 100), np.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_paste_layers_gpu_matches_cpu():
    layers = np.random.default_rng(1).random((24, 16, T.LAYER_CHANNELS)).astype(np.float32)
    layers[..., T.LAYER_COLOR] *= 255
    background = np.random.default_rng(2).integers(0, 256, (60, 80, 3), dtype=np.uint8)
    augment = T.AugmentParams(highlight_chance=1.0, refraction=0.05, clarity_variation=0.3)

    cpu_canvas = background.copy()
    T.paste_layers(cpu_canvas, layers, 10, 5, 32, 48, random.Random(7), augment)
    gpu_canvas = torch.from_numpy(background).cuda().permute(2, 0, 1).float()
    T.paste_layers(gpu_canvas, torch.from_numpy(layers).cuda().permute(2, 0, 1), 10, 5, 32, 48,
                   random.Random(7), augment)
    gpu_result = gpu_canvas.permute(1, 2, 0).round().to(torch.uint8).cpu().numpy()
    assert np.abs(gpu_result.astype(int) - cpu_canvas.astype(int)).max() <= 1


def test_edge_light_brightens_outlines_on_dark_backgrounds():
    layers = np.empty((30, 30, T.LAYER_CHANNELS), np.float32)
    layers[..., T.LAYER_COLOR] = 0
    layers[..., T.LAYER_TRANSMISSION] = 0.95
    layers[:, :3, T.LAYER_TRANSMISSION] = 0.4  # an outline: little light passes
    layers[..., 6] = 0.0
    layers[..., 7] = 1.0
    dark = np.full((30, 30, 3), 10, np.uint8)
    plain, lit = dark.copy(), dark.copy()
    T.paste_layers(plain, layers, 0, 0, 30, 30, random.Random(0), NO_AUGMENT, nearest=True)
    edge_only = T.AugmentParams(highlight_chance=0.0, refraction=0.0, clarity_variation=0.0, edge_light=0.5)
    T.paste_layers(lit, layers, 0, 0, 30, 30, random.Random(0), edge_only, nearest=True)
    assert lit[:, :3].mean() > plain[:, :3].mean() + 10      # outline catches light
    assert lit[:, :3].mean() > lit[:, 10:].mean() + 10       # far more than the clear body


def test_augmentation_is_reproducible_and_changes_the_body():
    layers = np.empty((40, 20, T.LAYER_CHANNELS), np.float32)
    layers[..., T.LAYER_COLOR] = 0
    layers[..., T.LAYER_TRANSMISSION] = 0.8
    layers[..., 6] = 0.0
    layers[..., 7] = 1.0
    background = np.random.default_rng(3).integers(0, 256, (60, 60, 3), dtype=np.uint8)
    augment = T.AugmentParams(highlight_chance=1.0, refraction=0.05, clarity_variation=0.3)

    first, second, plain = background.copy(), background.copy(), background.copy()
    T.paste_layers(first, layers, 20, 10, 20, 40, random.Random(42), augment)
    T.paste_layers(second, layers, 20, 10, 20, 40, random.Random(42), augment)
    T.paste_layers(plain, layers, 20, 10, 20, 40, random.Random(42), NO_AUGMENT)
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, plain)


# ── Server integration ────────────────────────────────────────────────────────

@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Point every server path at a temporary workspace and use fixed settings."""
    data = tmp_path / "data"
    paths = {
        "VIDEO_DIR": tmp_path / "input",
        "IMAGE_DIR": tmp_path / "frames",
        "MASK_DIR": tmp_path / "masks",
        "REMBG_DIR": tmp_path / "cutouts",
        "TRANSMISSION_DIR": tmp_path / "transmission",
        "DATA_DIR": data,
        "PHASE1_DIR": data / "phase1",
        "OBJECT_PROFILE_JSON": data / "object_profiles.json",
    }
    for name, value in paths.items():
        monkeypatch.setattr(S, name, value)
    config = {
        "phase1": {"expected_images_per_class": 1},
        "phase2": {
            "brightness_variation_pct": 0, "contrast_variation_pct": 0, "blur_max_pct": 0,
            "hflip_pct": 0, "rotate_max_deg": 0,
            "transparent_highlight_pct": 0, "transparent_refraction_pct": 0,
            "transparent_clarity_variation_pct": 0,
        },
    }
    monkeypatch.setattr(S, "_config", config)
    return tmp_path


def test_load_and_paste_transparent_object(workspace):
    cutout_path, mask_path, _ = save_bottle(S.PHASE1_DIR / "bottle", "bottle_00_001.png")
    loaded = S.load_object(cutout_path, mask_path, torch.device("cpu"), random.Random(0), None)
    assert loaded is not None
    stack, mask = loaded
    assert T.is_layer_stack(stack)
    alpha = cv2.imread(str(cutout_path), cv2.IMREAD_UNCHANGED)[..., 3]
    _, _, sil_w, sil_h = cv2.boundingRect((alpha > 0).astype(np.uint8))
    assert stack.shape[:2] == mask.shape == (sil_h, sil_w)

    background_color = np.array((30, 120, 200), np.float32)
    canvas = np.full((720, 1280, 3), background_color.astype(np.uint8))
    placed = S.paste_object(canvas, stack, mask, random.Random(1), [], torch.device("cpu"))
    assert placed is not None
    canvas, (vx, vy, vw, vh) = placed
    assert abs(vw / vh - sil_w / sil_h) < 0.02  # the YOLO box keeps the whole bottle's shape

    # Clear body below the label: the new background shows through, attenuated.
    px, py = vx + vw // 2, vy + int(0.85 * vh)
    expected = background_color * np.array((0.93, 0.92, 0.90), np.float32)
    assert np.all(np.abs(canvas[py, px].astype(np.float32) - expected) <= 0.03 * background_color + 3)
    # Solid label: its own red colour, not the background's blue.
    label = canvas[vy + int(0.61 * vh), vx + int(0.15 * vw)].astype(int)
    assert label[2] > 150 and label[0] < 80


def test_opaque_objects_still_use_the_original_path(workspace):
    """A class without transmission maps is loaded as a plain 3-channel cut-out."""
    image_dir = S.PHASE1_DIR / "box" / "images"
    mask_dir = S.PHASE1_DIR / "box" / "masks"
    image_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)
    rgba = np.zeros((50, 40, 4), np.uint8)
    rgba[10:40, 5:30] = (20, 200, 20, 255)
    cv2.imwrite(str(image_dir / "box_00_001.png"), rgba)
    cv2.imwrite(str(mask_dir / "box_00_001.png"), np.where(rgba[..., 3] > 0, 0, 255).astype(np.uint8))
    image, mask = S.load_object(image_dir / "box_00_001.png", mask_dir / "box_00_001.png",
                                torch.device("cpu"), random.Random(0), None)
    assert image.shape == (30, 25, 3) and not T.is_layer_stack(image)


def test_material_endpoint_and_profile_preservation(workspace):
    client = S.app.test_client()
    assert client.post("/object-profile/material", json={"class_name": "bottle", "material": "glass"}).status_code == 400
    assert client.post("/object-profile/material", json={"material": "transparent"}).status_code == 400
    response = client.post("/object-profile/material", json={"class_name": "bottle", "material": "Transparent"})
    assert response.status_code == 200 and response.get_json()["material"] == "transparent"
    assert S.class_material("bottle") == "transparent"
    assert S.class_material("unknown") == "opaque"

    # The background-categories endpoint must not drop the material.
    client.post("/object-profile/bg-categories", json={"class_name": "bottle", "background_categories": ["indoor"]})
    profiles = json.loads(S.OBJECT_PROFILE_JSON.read_text())
    assert profiles["bottle"]["material"] == "transparent"


def test_rename_and_accept_keep_transmission_paired(workspace):
    # Workspace as left by the transparent matting tool (frame-named files).
    for index in range(3):
        cutout, mask, transmission = save_bottle(workspace / "tmp", f"VID_frame_{index:06d}.png", seed=index)
        for src, base in ((cutout, S.REMBG_DIR), (mask, S.MASK_DIR), (transmission, S.TRANSMISSION_DIR)):
            (base / "bottle").mkdir(parents=True, exist_ok=True)
            src.replace(base / "bottle" / src.name)

    info = S.rename_to_convention("bottle")
    assert info["images"] == 3 and info["masks"] == 3
    names = sorted(p.name for p in (S.REMBG_DIR / "bottle").iterdir())
    assert names == ["bottle_00_001.png", "bottle_30_001.png", "bottle_45_001.png"]
    assert sorted(p.name for p in (S.TRANSMISSION_DIR / "bottle").iterdir()) == names

    # A stale file from an earlier accept must not survive the next accept.
    stale = S.PHASE1_DIR / "bottle" / "images" / "bottle_45_099.png"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    client = S.app.test_client()
    data = client.post("/phase0/accept/bottle").get_json()
    assert data["copied_images"] == 3 and data["copied_transmission_maps"] == 3
    assert data["report"]["material"] == "transparent"
    assert not stale.exists()
    assert sorted(p.name for p in (S.PHASE1_DIR / "bottle" / "transmission").iterdir()) == names

    validation = S._validate_class("bottle")
    assert validation["material"] == "transparent" and validation["missing_transmission_maps"] == 0

    # Re-processed as opaque: the old transmission maps are removed on accept.
    import shutil
    shutil.rmtree(S.TRANSMISSION_DIR)
    data = client.post("/phase0/accept/bottle").get_json()
    assert data["copied_transmission_maps"] == 0 and data["report"]["material"] == "opaque"
    assert not (S.PHASE1_DIR / "bottle" / "transmission").exists()


def test_review_uses_transparent_panel(workspace):
    cutout, mask, transmission = save_bottle(workspace / "tmp", "bottle_00_001.png")
    for src, base in ((cutout, S.REMBG_DIR), (mask, S.MASK_DIR), (transmission, S.TRANSMISSION_DIR)):
        (base / "bottle").mkdir(parents=True, exist_ok=True)
        src.replace(base / "bottle" / src.name)
    data = S.app.test_client().get("/phase0/review/bottle").get_json()
    assert data["material"] == "transparent" and len(data["pairs"]) == 1


def test_rematte_requires_extracted_frames(workspace):
    response = S.app.test_client().post("/phase0/rematte/bottle")
    assert response.status_code == 404


def test_rembg_skip_class_filter(tmp_path):
    """tools/rembg.py --skip-class drops a class folder before any model is loaded.

    Run as a subprocess: the script edits sys.path and may re-exec itself to set
    up GPU library paths, so it must not be imported into the test process.
    """
    import subprocess

    frames = tmp_path / "frames"
    for cls in ("box", "bottle"):
        (frames / cls).mkdir(parents=True)
        cv2.imwrite(str(frames / cls / "f.png"), np.zeros((4, 4, 3), np.uint8))
    command = [
        sys.executable, str(PROJECT_DIR / "tools" / "rembg.py"),
        "--input", str(frames), "--output", str(tmp_path / "out"), "--mask-output", str(tmp_path / "masks"),
        "--skip-class", "box", "--skip-class", "bottle",
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=300)
    assert result.returncode != 0
    assert "No images found" in result.stderr


# ── Objects per image and object size ────────────────────────────────────────

def test_choose_classes_count_and_balance(monkeypatch):
    names = [f"c{i}" for i in range(9)]
    monkeypatch.setattr(S, "_config", {"phase2": {"min_objects_per_image": 2, "max_objects_per_image": 4}})
    rng = random.Random(0)
    usage = {n: 0 for n in names}
    sizes = []
    for _ in range(900):
        chosen = S.choose_classes(names, rng, usage)
        sizes.append(len(chosen))
        assert chosen == [n for n in names if n in chosen]  # keeps class order
        for n in chosen:
            usage[n] += 1
    assert min(sizes) == 2 and max(sizes) == 4
    assert max(usage.values()) - min(usage.values()) <= 1  # least-used first keeps balance


def test_choose_classes_all_requested_draws_nothing(monkeypatch):
    names = ["a", "b", "c"]
    monkeypatch.setattr(S, "_config", {"phase2": {"min_objects_per_image": 5, "max_objects_per_image": 15}})
    rng = random.Random(3)
    state = rng.getstate()
    assert S.choose_classes(names, rng) == names
    assert rng.getstate() == state  # same random sequence as before the setting existed


def test_object_size_range_controls_pasted_size(monkeypatch):
    monkeypatch.setattr(S, "_config", {"phase2": {"object_size_min_pct": 10, "object_size_max_pct": 30}})
    canvas = np.zeros((720, 1280, 3), np.uint8)
    obj = np.full((1145, 360, 3), 200, np.uint8)
    mask = np.full((1145, 360), 255, np.uint8)
    heights = []
    for seed in range(200):
        placed = S.paste_object(canvas.copy(), obj, mask, random.Random(seed), [], torch.device("cpu"))
        heights.append(placed[1][3])
    assert 72 <= min(heights) <= 80 and 205 <= max(heights) <= 216
