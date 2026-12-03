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

NO_AUGMENT = T.AugmentParams(highlight_chance=0.0, refraction=0.0, clarity_variation=0.0)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum()) / max(1, int((a | b).sum()))


def save_bottle(directory: Path, name: str, **render_kwargs) -> tuple[Path, Path, Path]:
    """Matte a rendered bottle and save it in the Phase-1 layout under ``directory``."""
    shot = render_bottle(**render_kwargs)
    matte = T.extract_matte(shot.frame)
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


# ── Matting ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("shadow", [0.0, 0.08])
def test_matte_recovers_bottle(shadow):
    shot = render_bottle(shadow=shadow)
    matte = T.extract_matte(shot.frame)

    gt_silhouette = shot.silhouette > 0.5
    assert iou(matte.silhouette > 0.5, gt_silhouette) > 0.95

    gx, gy, gw, gh = cv2.boundingRect(gt_silhouette.astype(np.uint8))
    x, y, w, h = matte.bbox
    assert abs(x - gx) <= 4 and abs(y - gy) <= 4 and abs(w - gw) <= 6
    # A soft contact shadow may extend the box downwards a little.
    assert 0 <= h - gh <= 0.03 * gh + 6

    assert iou(matte.opacity > 0.5, shot.solid) > 0.9

    clear_body = gt_silhouette & ~shot.solid
    core = cv2.erode(clear_body.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    error = np.abs(matte.transmission[core] - shot.transmission[core]).mean()
    assert error < 0.02


def test_matte_full_resolution_frame():
    shot = render_bottle(width=1080, height=1920, label_shift=40, seed=3)
    matte = T.extract_matte(shot.frame)
    assert iou(matte.silhouette > 0.5, shot.silhouette > 0.5) > 0.95
    assert iou(matte.opacity > 0.5, shot.solid) > 0.9


def test_matte_rejects_frame_without_object():
    blank = np.full((480, 640, 3), 240, np.uint8)
    blank = np.clip(blank + np.random.default_rng(0).normal(0, 1.5, blank.shape), 0, 255).astype(np.uint8)
    with pytest.raises(T.MatteError):
        T.extract_matte(blank)


def test_params_from_percent():
    params = T.MatteParams.from_percent(6, 25, 45)
    assert params.edge_threshold == pytest.approx(0.06)
    assert params.opaque_chroma == pytest.approx(0.25)
    assert params.opaque_darkness == pytest.approx(0.45)
    augment = T.AugmentParams.from_percent(150, 1.5, 30)
    assert augment.highlight_chance == 1.0  # clamped
    assert augment.refraction == pytest.approx(0.015)
    assert augment.clarity_variation == pytest.approx(0.3)


# ── File format ───────────────────────────────────────────────────────────────

def test_saved_files_round_trip(tmp_path):
    shot = render_bottle()
    matte = T.extract_matte(shot.frame)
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
    placed = S.paste_object(canvas, stack, mask, random.Random(1), [], torch.device("cpu"), None)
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

    # Other profile endpoints must not drop the material.
    client.post("/object-profile/bg-categories", json={"class_name": "bottle", "background_categories": ["indoor"]})
    client.post("/object-profile", json={
        "class_name": "bottle", "width": 100, "height": 200,
        "camera_object_distance_cm": 40, "wanted_distance_cm": 80,
    })
    (S.VIDEO_DIR / "bottle").mkdir(parents=True)
    (S.VIDEO_DIR / "bottle" / "clip.mp4").write_bytes(b"")
    client.post("/object-profiles/distance", json={"camera_object_distance_cm": 40, "wanted_distance_cm": 80})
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
