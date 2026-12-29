"""Unit tests for AgroADAS SBCWL annotation parsing, dataset, transforms, phi(B), model, and losses."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from train.annotations import (
    CLASS_TO_ID,
    infer_session_id,
    load_sample_annotations,
    parse_annotation_file,
    rasterize_polygons,
    resample_waypoints,
    validate_dataset,
)
from train.dataset import (
    AgroADASDataset,
    compute_waypoint_boundary_distances,
    deduplicate_samples_by_md5,
    split_by_session,
)
from train.losses import DiceLoss, MultiTaskLoss, _boundary_consistency_loss
from train.model import AgriBoundaryNet, AgroADAS
from train.phi import extract_boundary, extract_navigation_boundary, largest_component, phi
from train.transforms import RandomHorizontalFlip, Resize


def _write_dummy_image(path: Path, width: int = 100, height: int = 80, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def test_parse_mixed_polygon_contour_and_keypoints_json(tmp_path: Path) -> None:
    img_path = tmp_path / "images" / "sessA_frame_000001.png"
    _write_dummy_image(img_path, width=200, height=100)

    mixed_json = tmp_path / "masks" / "sessA_frame_000001.contours.json"
    mixed_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "gak-contour-annotation",
        "version": 1,
        "image": {"path": img_path.name, "width": 200, "height": 100},
        "objects": [
            {
                "type": "polygon",
                "label": "plowed",
                "polygon": {
                    "points": [[0, 20], [100, 20], [100, 100], [0, 100]],
                    "normalized": [[0.0, 0.2], [0.5, 0.2], [0.5, 1.0], [0.0, 1.0]],
                },
            },
            {
                "type": "contour",
                "label": "unplowed",
                "contour": {
                    "points": [[100, 20], [200, 20], [200, 100], [100, 100]],
                    "normalized": [[0.5, 0.2], [1.0, 0.2], [1.0, 1.0], [0.5, 1.0]],
                },
            },
            {
                "type": "polygon",
                "label": "plow",  # unknown label must warn, not silently remap
                "polygon": {
                    "points": [[10, 10], [20, 10], [20, 20]],
                    "normalized": [[0.05, 0.1], [0.1, 0.1], [0.1, 0.2]],
                },
            },
            {
                "type": "keypoints",
                "label": "waypoint",
                "keypoints": {
                    # Intentionally out-of-order in JSON list to test index sorting
                    "points": [
                        {"id": 3, "index": 2, "x": 120.0, "y": 40.0},
                        {"id": 1, "index": 0, "x": 120.0, "y": 95.0},
                        {"id": 2, "index": 1, "x": 120.0, "y": 65.0},
                    ],
                    "normalized": [[0.6, 0.4], [0.6, 0.95], [0.6, 0.65]],
                },
            },
        ],
    }
    mixed_json.write_text(json.dumps(payload), encoding="utf-8")

    sample = load_sample_annotations(img_path, mask_dir=tmp_path / "masks", waypoint_dir=tmp_path / "waypoints")
    assert sample.waypoint_source == "masks_dir_mixed"
    assert len(sample.polygons) == 3
    assert sample.unknown_labels == ["plow"]
    assert sample.waypoints is not None
    assert sample.waypoints.indices == [0, 1, 2]
    # Ordering preserved from index 0 (y=95) -> index 1 (y=65) -> index 2 (y=40)
    np.testing.assert_allclose(sample.waypoints.points_norm[:, 1], [0.95, 0.65, 0.40], atol=1e-5)

    mask = rasterize_polygons(sample.polygons, width=200, height=100)
    assert mask[50, 50] == CLASS_TO_ID["plowed"]
    assert mask[50, 150] == CLASS_TO_ID["unplowed"]
    # Unknown label "plow" was not rasterized into a fabricated class
    assert mask[15, 15] == CLASS_TO_ID["background"]


def test_malformed_and_mismatched_annotations(tmp_path: Path) -> None:
    bad_json = tmp_path / "broken.contours.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    parsed_bad = parse_annotation_file(bad_json)
    assert len(parsed_bad.errors) == 1

    mismatch_json = tmp_path / "mismatch.contours.json"
    mismatch_json.write_text(
        json.dumps(
            {
                "image": {"width": 640, "height": 480},
                "objects": [
                    {
                        "type": "polygon",
                        "label": "plowed",
                        "polygon": {"points": [[0, 0], [10, 10]]},  # degenerate <3 pts
                    },
                    {
                        "type": "keypoints",
                        "label": "waypoint",
                        "keypoints": {"points": [{"index": 0, "x": 100, "y": 100}]},  # <2 pts
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    parsed_mm = parse_annotation_file(mismatch_json, expected_width=320, expected_height=240)
    assert any("width mismatch" in e for e in parsed_mm.errors)
    assert any("height mismatch" in e for e in parsed_mm.errors)
    assert len(parsed_mm.polygons) == 0
    assert len(parsed_mm.waypoints) == 0


def test_resample_waypoints_preserves_order_and_endpoints() -> None:
    pts = np.array([[0.5, 1.0], [0.5, 0.8], [0.5, 0.6], [0.5, 0.4], [0.5, 0.2], [0.5, 0.0]], dtype=np.float32)
    resampled = resample_waypoints(pts, num_waypoints=5)
    assert resampled.shape == (5, 2)
    np.testing.assert_allclose(resampled[0], [0.5, 1.0], atol=1e-5)
    np.testing.assert_allclose(resampled[-1], [0.5, 0.0], atol=1e-5)
    assert all(resampled[i, 1] > resampled[i + 1, 1] for i in range(4))

    exact = resample_waypoints(pts[:5], num_waypoints=5)
    np.testing.assert_allclose(exact, pts[:5])


def test_transforms_flip_waypoints_and_mask_consistently() -> None:
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[:, :80] = 2  # plowed on left
    wp = np.array([[0.3, 0.9], [0.35, 0.5]], dtype=np.float32)

    sample = {"image": img, "mask": mask, "waypoints": wp}
    sample = Resize(128, 64)(sample)
    assert sample["image"].shape == (64, 128, 3)
    assert sample["mask"].shape == (64, 128)
    np.testing.assert_allclose(sample["waypoints"], wp)

    flipped = RandomHorizontalFlip(probability=1.0)(sample)
    # Plowed region moved to right side; u coordinates mirrored to 1 - u
    assert flipped["mask"][32, 120] == 2
    assert flipped["mask"][32, 5] == 0
    np.testing.assert_allclose(flipped["waypoints"][:, 0], [0.7, 0.65], atol=1e-5)
    np.testing.assert_allclose(flipped["waypoints"][:, 1], [0.9, 0.5], atol=1e-5)


def test_phi_and_navigation_boundary_extraction() -> None:
    mask = np.zeros((80, 120), dtype=np.uint8)
    mask[20:, :60] = CLASS_TO_ID["plowed"]
    mask[20:, 60:] = CLASS_TO_ID["unplowed"]

    b_nav = extract_navigation_boundary(mask)
    assert b_nav.any()
    # Interface should be concentrated around x = 60
    cols = np.argwhere(b_nav > 0)[:, 1]
    assert abs(float(np.mean(cols)) - 60.0) < 3.0

    # largest_component should keep only the biggest component
    two_blobs = np.zeros((50, 50), dtype=np.uint8)
    two_blobs[5:10, 5:10] = 1
    two_blobs[20:40, 20:40] = 1
    lcc = largest_component(two_blobs)
    assert lcc[30, 30] == 1 and lcc[7, 7] == 0

    wps = phi(mask, num_waypoints=5, normalize=True)
    assert wps.shape == (5, 2)
    assert np.all((wps >= 0.0) & (wps <= 1.0))

    # Empty mask fallback
    empty_wps = phi(np.zeros((80, 120), dtype=np.uint8), num_waypoints=5, normalize=True)
    assert empty_wps.shape == (5, 2)
    assert np.all(empty_wps[:, 0] == pytest.approx(0.5))


def test_model_and_multitask_loss_gradients() -> None:
    assert AgroADAS is AgriBoundaryNet
    model = AgriBoundaryNet(num_classes=4, num_waypoints=5, pretrained=False)
    x = torch.randn(2, 3, 128, 160)
    pred_seg, pred_wp = model(x)

    assert pred_seg.shape == (2, 4, 128, 160)
    assert pred_wp.shape == (2, 5, 2)
    assert float(pred_wp.min()) >= 0.0 and float(pred_wp.max()) <= 1.0

    gt_seg = torch.zeros(2, 128, 160, dtype=torch.long)
    gt_seg[:, 40:, :80] = 2
    gt_seg[:, 40:, 80:] = 1
    gt_wp = torch.tensor(
        [[[0.6, 0.95], [0.6, 0.80], [0.6, 0.65], [0.6, 0.50], [0.6, 0.40]]] * 2,
        dtype=torch.float32,
    )
    target_bdist = torch.full((2, 5), 0.05, dtype=torch.float32)
    has_boundary = torch.tensor([True, True])

    criterion = MultiTaskLoss(lambda_seg=1.0, lambda_wp=5.0, lambda_bc=0.5, use_offset_bc=True)
    loss, comps = criterion(
        pred_seg,
        gt_seg,
        pred_wp,
        gt_wp,
        target_boundary_dist=target_bdist,
        has_boundary=has_boundary,
        return_components=True,
    )
    assert torch.isfinite(loss)
    assert set(comps.keys()) == {"total", "seg", "dice", "ce", "wp", "bc"}

    loss.backward()
    seg_grad_norm = sum(p.grad.norm().item() for p in model.segmentation.parameters() if p.grad is not None)
    wp_grad_norm = sum(p.grad.norm().item() for p in model.waypoints.parameters() if p.grad is not None)
    assert seg_grad_norm > 0.0
    assert wp_grad_norm > 0.0

    # Zero-offset mode (original PDF L_bc)
    bc_zero = _boundary_consistency_loss(pred_seg.detach(), pred_wp.detach().requires_grad_(True))
    assert torch.isfinite(bc_zero)
    bc_zero.backward()


def test_real_dataset_validation_and_leak_free_split() -> None:
    dataset_dir = Path("datasets/train")
    if not dataset_dir.exists():
        pytest.skip("datasets/train not present")

    report = validate_dataset(dataset_dir)
    assert report["total_images"] == 22
    assert report["unique_images_by_md5"] == 15
    assert report["usable_waypoint_sequences"] == 22
    assert report["samples_with_both_plowed_and_unplowed"] == 22
    assert report["error_count"] == 0
    assert report["unknown_label_counts"] == {}

    ds = AgroADASDataset(dataset_dir, num_waypoints=5, mask_size=(256, 144))
    dedup, dropped = deduplicate_samples_by_md5(ds.samples)
    assert len(dedup) == 15
    assert len(dropped) == 7

    train_s, val_s = split_by_session(dedup)
    train_sessions = {s.session_id for s in train_s}
    val_sessions = {s.session_id for s in val_s}
    assert train_sessions.isdisjoint(val_sessions)
    assert len(train_s) > 0 and len(val_s) > 0
