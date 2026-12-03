"""Unit and replay-based tests for AgroADAS mapping and perception modules."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from mapping.camera_model import WideAngleCameraModel
from mapping.evaluate_sequence import run_evaluation
from mapping.replay import MappingReplayPipeline, ReplayFrame
from mapping.scale_estimator import MotionMeasurement, ScaleMode
from perception.common.types import (
    BBox2D,
    HandGestureEvent,
    HandGestureType,
    MissingWeightsError,
    ModelBackendKind,
    ModelWeightStatus,
    PersonDetection,
    UnsupportedHardwareError,
    VoiceCommandType,
    preprocess_image_nchw,
)
from perception.depth_estimation.depth_estimator import (
    GroundPlaneDepthBaseline,
    OnnxDepthEstimator,
)
from perception.hand_gesture.gesture_recognizer import (
    OnnxHandGestureRecognizer,
    ReplayGestureRecognizer,
    UnweightedGestureRecognizerStub,
)
from perception.obstacle_traversability.traversability import TraversabilityEstimator
from perception.person_tracking.tracker import (
    ClassicalMotionPersonDetector,
    OnnxPersonDetector,
    PersistentPersonTracker,
    UnweightedPersonDetectorStub,
)
from perception.terrain_segmentation.segmenter import (
    TerrainClass,
    TerrainSegmentationOutput,
    TorchScriptTerrainSegmenter,
    UnweightedTerrainSegmenterStub,
    extract_boundary_waypoints,
)
from perception.voice_stop.keyword_spotter import (
    OnnxVoiceStopDetector,
    ReplayVoiceStopDetector,
    UnweightedVoiceStopStub,
    compute_log_spectrum_features,
)


def _make_synthetic_textured_sequence(num_frames: int = 5) -> list[np.ndarray]:
    """Create deterministic textured frames with horizontal/forward camera shift for VO replay."""
    rng = np.random.default_rng(42)
    base = np.zeros((480, 760, 3), dtype=np.uint8)
    for _ in range(180):
        x = int(rng.integers(10, 750))
        y = int(rng.integers(10, 470))
        r = int(rng.integers(4, 16))
        color = tuple(int(c) for c in rng.integers(80, 255, size=3))
        cv2.circle(base, (x, y), r, color, -1)
    frames = []
    for i in range(num_frames):
        offset = i * 18
        frames.append(base[:, offset : offset + 640].copy())
    return frames


def test_wide_angle_camera_undistort_and_project():
    cam = WideAngleCameraModel(width=640, height=480, fx=320.0, fy=320.0, cx=320.0, cy=240.0)
    img = np.full((480, 640, 3), 120, dtype=np.uint8)
    undist = cam.undistort_image(img)
    assert undist.shape == img.shape
    u, v = cam.project_point(np.array([0.0, 0.0, 2.0]))
    assert abs(u - 320.0) < 1e-6 and abs(v - 240.0) < 1e-6


def test_mapping_replay_relative_vs_metric_scale():
    cam = WideAngleCameraModel(width=640, height=480, fx=320.0, fy=320.0, cx=320.0, cy=240.0, k1=0.0, k2=0.0, k3=0.0)
    images = _make_synthetic_textured_sequence(5)

    # 1. Pure monocular replay (no wheel odometry) -> must report RELATIVE scale
    rel_pipeline = MappingReplayPipeline(cam)
    rel_frames = [ReplayFrame(timestamp_ms=1000 + i * 200, image=img, motion=None) for i, img in enumerate(images)]
    rel_snaps = rel_pipeline.replay(rel_frames, undistort=False)
    assert len(rel_snaps) == 5
    assert rel_snaps[-1]["pose"]["scale_mode"] == ScaleMode.RELATIVE.value
    assert rel_snaps[-1]["pose"]["scale_uncertainty"] == 1.0

    # 2. Wheel odometry + IMU fused replay -> must report METRIC scale with forward progress
    met_pipeline = MappingReplayPipeline(cam)
    met_frames = [
        ReplayFrame(
            timestamp_ms=1000 + i * 200,
            image=img,
            motion=MotionMeasurement(timestamp_ms=1000 + i * 200, wheel_linear_mps=0.5, imu_yaw_rate_radps=0.0),
        )
        for i, img in enumerate(images)
    ]
    met_snaps = met_pipeline.replay(met_frames, undistort=False)
    assert met_snaps[-1]["pose"]["scale_mode"] == ScaleMode.METRIC.value
    assert met_snaps[-1]["pose"]["x"] > 0.35
    assert met_snaps[-1]["pose"]["scale_uncertainty"] < 1.0


def test_person_tracker_persistent_id_and_velocity():
    tracker = PersistentPersonTracker(focal_length_px=320.0, image_width=640)
    t0 = tracker.update([PersonDetection(BBox2D(280, 140, 80, 180), 0.9)], timestamp_ms=1000)
    assert len(t0) == 1
    tid = t0[0].track_id

    # Same person moves slightly -> same persistent track ID
    t1 = tracker.update([PersonDetection(BBox2D(282, 142, 80, 180), 0.92)], timestamp_ms=1200)
    assert len(t1) == 1
    assert t1[0].track_id == tid
    assert t1[0].is_stationary is True
    assert t1[0].distance_uncertainty_m > 0.0


def test_gesture_and_voice_stop_replay_and_honest_stubs():
    assert UnweightedPersonDetectorStub().weight_status == ModelWeightStatus.MISSING_WEIGHTS
    assert UnweightedGestureRecognizerStub().weight_status == ModelWeightStatus.MISSING_WEIGHTS
    assert UnweightedVoiceStopStub().weight_status == ModelWeightStatus.MISSING_WEIGHTS
    assert UnweightedTerrainSegmenterStub().weight_status == ModelWeightStatus.MISSING_WEIGHTS

    g_rec = ReplayGestureRecognizer({2000: [HandGestureEvent(HandGestureType.OPEN_PALM_STOP, 1, 0.94, 2000)]})
    ev = g_rec.recognize(np.zeros((10, 10, 3), dtype=np.uint8), [], 2000)
    assert len(ev) == 1 and ev[0].gesture == HandGestureType.OPEN_PALM_STOP

    v_det = ReplayVoiceStopDetector({2500})
    vev = v_det.process_audio_chunk(np.zeros(1600, dtype=np.float32), 16000, 2500)
    assert vev is not None and vev.command == VoiceCommandType.STOP


def test_existing_agroadas_sample_mask_boundary_waypoints():
    mask_path = Path("datasets/sample/20231229_131009_mask.png")
    assert mask_path.exists(), "Existing AgroADAS sample mask should remain intact"
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    assert mask is not None
    waypoints = extract_boundary_waypoints(mask, num_waypoints=3)
    assert len(waypoints) == 3
    # Verify bottom-to-top ordering (row v decreases as lookahead increases)
    assert waypoints[0][1] >= waypoints[1][1] >= waypoints[2][1]


def test_depth_uncertainty_and_traversability_obstacles():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    depth_est = GroundPlaneDepthBaseline()
    depth_out = depth_est.estimate(frame, metric_scale=1.0)
    assert depth_out.depth_map.shape == (480, 640)
    assert depth_out.uncertainty_map.shape == (480, 640)
    assert depth_out.mean_uncertainty > 0.0

    seg_mask = np.full((480, 640), int(TerrainClass.LAWN_UNCUT), dtype=np.uint8)
    seg_mask[360:420, 290:350] = int(TerrainClass.OBSTACLE)
    seg_out = TerrainSegmentationOutput(
        mask=seg_mask,
        confidence=np.ones((480, 640), dtype=np.float32),
        boundary_waypoints_uv=[],
        weight_status=ModelWeightStatus.CLASSICAL_HEURISTIC,
    )
    trav = TraversabilityEstimator().evaluate(seg_out, depth_out, timestamp_ms=3000)
    assert len(trav.obstacles) == 1
    assert trav.min_clearance_m < 4.0


def test_perception_missing_weights_and_unsupported_hardware_errors(tmp_path):
    import pytest

    missing = tmp_path / "nonexistent.onnx"
    for cls in (OnnxPersonDetector, OnnxHandGestureRecognizer, OnnxVoiceStopDetector, OnnxDepthEstimator, TorchScriptTerrainSegmenter):
        with pytest.raises(MissingWeightsError):
            cls(missing)

    # Create a dummy existing file to trigger UnsupportedHardwareError (missing runtime or unsupported device)
    dummy = tmp_path / "dummy.onnx"
    dummy.write_bytes(b"not-a-real-model")
    for cls in (OnnxPersonDetector, OnnxHandGestureRecognizer, OnnxVoiceStopDetector, OnnxDepthEstimator, TorchScriptTerrainSegmenter):
        with pytest.raises(UnsupportedHardwareError):
            cls(dummy, device="hailo")

    # Preprocessing & classical motion baseline verification
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    tensor = preprocess_image_nchw(img, 64, 48)
    assert tensor.shape == (1, 3, 48, 64) and tensor.dtype == np.float32

    feats = compute_log_spectrum_features(np.zeros(16000, dtype=np.float32), 16000)
    assert feats.ndim == 2 and feats.shape[1] == 257

    motion_det = ClassicalMotionPersonDetector(min_area_px=500)
    assert motion_det.backend_kind == ModelBackendKind.CLASSICAL_ALGORITHM
    assert motion_det.detect(img) == []
    img2 = img.copy()
    cv2.rectangle(img2, (100, 40), (140, 160), (255, 255, 255), -1)
    dets = motion_det.detect(img2)
    assert len(dets) == 1


def test_mapping_recorded_sequence_evaluation():
    report = run_evaluation()
    assert report.undistortion_reproj_error_px < 0.5
    assert report.tracking_failure_handled is True
    assert report.degenerate_zero_motion_finite is True
    assert report.relative_scale_mode == ScaleMode.RELATIVE.value
    assert report.relative_scale_uncertainty == 1.0
    assert report.metric_scale_mode == ScaleMode.METRIC.value
    assert report.metric_ate_rmse_m < 0.05
    assert report.metric_final_drift_m < 0.05
    assert report.sparse_landmarks_reconstructed > 0
