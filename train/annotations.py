"""Robust annotation parsing and dataset validation for AgroADAS SBCWL.

Supports:
- Separate mask JSON (`masks/<stem>.contours.json`) and waypoint JSON
  (`waypoints/<stem>.contours.json`).
- Mixed single-JSON files containing both polygons/contours and keypoints.
- Legacy raster masks (`masks/<stem>.png` / `.jpg`) when JSON is absent.

Distinguishes annotation objects strictly by `type`, `label`, and geometry:
polygons/contours are never interpreted as waypoints, and keypoints are never
rasterized as polygons. Unknown labels are preserved in validation warnings
rather than silently remapped.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

CLASS_TO_ID: Dict[str, int] = {
    "background": 0,
    "unplowed": 1,
    "plowed": 2,
    "path": 3,
}
ID_TO_CLASS: Dict[int, str] = {v: k for k, v in CLASS_TO_ID.items()}

# Deterministic rasterization priority (later classes overwrite earlier on border overlap)
RASTER_ORDER: Tuple[str, ...] = ("path", "unplowed", "plowed")

POLYGON_TYPES = {"polygon", "contour"}
KEYPOINT_TYPES = {"keypoints", "keypoint", "point"}
WAYPOINT_LABELS = {"waypoint", "waypoints", "trajectory"}


@dataclass
class PolygonAnnotation:
    obj_type: str
    label: str
    points_px: np.ndarray  # [M, 2] float32 (x, y)
    points_norm: np.ndarray  # [M, 2] float32 (u, v) in [0, 1]
    source_file: str


@dataclass
class WaypointAnnotation:
    label: str
    points_px: np.ndarray  # [K, 2] float32 (x, y)
    points_norm: np.ndarray  # [K, 2] float32 (u, v) in [0, 1]
    indices: List[int]
    source_file: str


@dataclass
class ParsedAnnotationFile:
    path: str
    image_width: Optional[int]
    image_height: Optional[int]
    polygons: List[PolygonAnnotation] = field(default_factory=list)
    waypoints: List[WaypointAnnotation] = field(default_factory=list)
    unknown_labels: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


@dataclass
class SampleAnnotations:
    image_path: Path
    stem: str
    session_id: str
    image_width: int
    image_height: int
    image_md5: str
    polygons: List[PolygonAnnotation] = field(default_factory=list)
    waypoints: Optional[WaypointAnnotation] = None
    waypoint_source: str = "none"  # "waypoints_dir", "masks_dir_mixed", "none"
    legacy_mask_path: Optional[Path] = None
    unknown_labels: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


def infer_session_id(image_path: Path | str) -> str:
    """Extract recording session identifier from an image filename.

    Examples:
        20261226_134117_frame_000001.jpg -> 20261226_134117
        20231229_131009.png              -> 20231229_131009
    """
    stem = Path(image_path).stem
    match = re.match(r"^(.+?)_frame_\d+$", stem)
    if match:
        return match.group(1)
    return stem


def file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _extract_polygon_coords(
    obj: Dict[str, Any],
    obj_type: str,
    width: Optional[int],
    height: Optional[int],
    warnings: List[str],
    source_file: str,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    geom = obj.get(obj_type)
    if not isinstance(geom, dict):
        # Fallback if a contour stores geometry under "polygon" or vice versa
        geom = obj.get("polygon") or obj.get("contour")
    if not isinstance(geom, dict):
        warnings.append(f"{source_file}: {obj_type} object missing geometry dict")
        return None

    raw_pts = geom.get("points")
    raw_norm = geom.get("normalized")

    pts_px: Optional[np.ndarray] = None
    pts_norm: Optional[np.ndarray] = None

    if isinstance(raw_pts, list) and len(raw_pts) > 0:
        try:
            pts_px = np.asarray(raw_pts, dtype=np.float32)
        except (TypeError, ValueError):
            warnings.append(f"{source_file}: invalid pixel points in {obj_type}")
            return None

    if isinstance(raw_norm, list) and len(raw_norm) > 0:
        try:
            pts_norm = np.asarray(raw_norm, dtype=np.float32)
        except (TypeError, ValueError):
            warnings.append(f"{source_file}: invalid normalized points in {obj_type}")
            pts_norm = None

    if pts_px is None and pts_norm is None:
        warnings.append(f"{source_file}: empty {obj_type} geometry")
        return None

    if pts_px is None and pts_norm is not None:
        if width and height:
            pts_px = pts_norm * np.array([width, height], dtype=np.float32)
        else:
            warnings.append(f"{source_file}: normalized-only {obj_type} without image dimensions")
            return None

    if pts_norm is None and pts_px is not None:
        if width and height:
            pts_norm = pts_px / np.array([width, height], dtype=np.float32)
        else:
            warnings.append(f"{source_file}: pixel-only {obj_type} without image dimensions")
            return None

    assert pts_px is not None and pts_norm is not None
    if pts_px.ndim != 2 or pts_px.shape[1] != 2 or pts_norm.ndim != 2 or pts_norm.shape[1] != 2:
        warnings.append(f"{source_file}: malformed coordinate shape in {obj_type}")
        return None

    if len(pts_px) < 3:
        warnings.append(f"{source_file}: degenerate {obj_type} with {len(pts_px)} points (< 3)")
        return None

    if width and height and len(pts_px) == len(pts_norm):
        expected_norm = pts_px / np.array([width, height], dtype=np.float32)
        max_err = float(np.max(np.abs(expected_norm - pts_norm)))
        if max_err > 1e-2:
            warnings.append(
                f"{source_file}: {obj_type} pixel/normalized mismatch (max_err={max_err:.4f})"
            )

    if width and height:
        oob = (
            (pts_px[:, 0] < -1.0)
            | (pts_px[:, 0] > width + 1.0)
            | (pts_px[:, 1] < -1.0)
            | (pts_px[:, 1] > height + 1.0)
        )
        if np.any(oob):
            warnings.append(f"{source_file}: {obj_type} has {int(oob.sum())} out-of-bounds points")

    # Detect consecutive duplicate points
    if len(pts_px) > 1:
        diffs = np.linalg.norm(np.diff(pts_px, axis=0), axis=1)
        n_dup = int(np.sum(diffs < 1e-5))
        if n_dup > 0:
            warnings.append(f"{source_file}: {obj_type} has {n_dup} duplicate consecutive points")

    return pts_px, np.clip(pts_norm, 0.0, 1.0)


def _extract_keypoint_coords(
    obj: Dict[str, Any],
    width: Optional[int],
    height: Optional[int],
    warnings: List[str],
    source_file: str,
) -> Optional[Tuple[np.ndarray, np.ndarray, List[int]]]:
    geom = obj.get("keypoints") or obj.get("points")
    if not isinstance(geom, dict):
        warnings.append(f"{source_file}: keypoints object missing 'keypoints' dict")
        return None

    raw_pts = geom.get("points")
    raw_norm = geom.get("normalized")

    pts_px_list: List[Tuple[float, float]] = []
    indices: List[int] = []

    if isinstance(raw_pts, list) and len(raw_pts) > 0:
        indexed_items: List[Tuple[int, int, float, float]] = []
        for pos, item in enumerate(raw_pts):
            if isinstance(item, dict) and "x" in item and "y" in item:
                idx_val = int(item.get("index", pos))
                indexed_items.append((idx_val, pos, float(item["x"]), float(item["y"])))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                indexed_items.append((pos, pos, float(item[0]), float(item[1])))
            else:
                warnings.append(f"{source_file}: malformed keypoint entry at pos {pos}")
                return None

        # Sort by explicit index while keeping original position as tie-breaker
        indexed_items.sort(key=lambda t: (t[0], t[1]))
        indices = [t[0] for t in indexed_items]
        pts_px_list = [(t[2], t[3]) for t in indexed_items]

    pts_px = np.asarray(pts_px_list, dtype=np.float32) if pts_px_list else None
    pts_norm: Optional[np.ndarray] = None
    if isinstance(raw_norm, list) and len(raw_norm) > 0:
        try:
            pts_norm = np.asarray(raw_norm, dtype=np.float32)
        except (TypeError, ValueError):
            warnings.append(f"{source_file}: invalid normalized keypoints")
            pts_norm = None

    if pts_px is None and pts_norm is None:
        warnings.append(f"{source_file}: empty keypoints object")
        return None

    if pts_px is None and pts_norm is not None:
        if width and height:
            pts_px = pts_norm * np.array([width, height], dtype=np.float32)
            indices = list(range(len(pts_norm)))
        else:
            warnings.append(f"{source_file}: normalized-only keypoints without image dimensions")
            return None

    if pts_norm is None and pts_px is not None:
        if width and height:
            pts_norm = pts_px / np.array([width, height], dtype=np.float32)
        else:
            warnings.append(f"{source_file}: pixel-only keypoints without image dimensions")
            return None

    assert pts_px is not None and pts_norm is not None
    if len(pts_px) < 2:
        warnings.append(f"{source_file}: waypoint sequence has fewer than 2 points ({len(pts_px)})")
        return None

    if width and height:
        computed_norm = pts_px / np.array([width, height], dtype=np.float32)
        if len(pts_norm) == len(pts_px):
            max_err = float(np.max(np.abs(computed_norm - pts_norm)))
            if max_err > 1e-2:
                warnings.append(
                    f"{source_file}: keypoints pixel/normalized mismatch (max_err={max_err:.4f})"
                )
        # Always derive normalized coords from sorted pixel coords to preserve index order
        pts_norm = computed_norm

        oob = (
            (pts_px[:, 0] < -1.0)
            | (pts_px[:, 0] > width + 1.0)
            | (pts_px[:, 1] < -1.0)
            | (pts_px[:, 1] > height + 1.0)
        )
        if np.any(oob):
            warnings.append(f"{source_file}: keypoints has {int(oob.sum())} out-of-bounds points")

    if len(pts_px) > 1:
        diffs = np.linalg.norm(np.diff(pts_px, axis=0), axis=1)
        n_dup = int(np.sum(diffs < 1e-5))
        if n_dup > 0:
            warnings.append(f"{source_file}: keypoints has {n_dup} duplicate consecutive points")

    return pts_px, np.clip(pts_norm, 0.0, 1.0), indices


def parse_annotation_file(
    json_path: Path | str,
    expected_width: Optional[int] = None,
    expected_height: Optional[int] = None,
) -> ParsedAnnotationFile:
    """Parse a gak-contour-annotation JSON file containing polygons, contours, and/or keypoints."""
    path = Path(json_path)
    result = ParsedAnnotationFile(path=str(path), image_width=None, image_height=None)

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        result.errors.append(f"{path.name}: failed to parse JSON ({exc})")
        return result

    if not isinstance(data, dict):
        result.errors.append(f"{path.name}: top-level JSON must be an object")
        return result

    img_meta = data.get("image")
    if isinstance(img_meta, dict):
        w = img_meta.get("width")
        h = img_meta.get("height")
        if isinstance(w, (int, float)) and isinstance(h, (int, float)) and w > 0 and h > 0:
            result.image_width = int(w)
            result.image_height = int(h)

    eff_w = result.image_width or expected_width
    eff_h = result.image_height or expected_height

    if expected_width and result.image_width and result.image_width != expected_width:
        result.errors.append(
            f"{path.name}: width mismatch (json={result.image_width}, image={expected_width})"
        )
    if expected_height and result.image_height and result.image_height != expected_height:
        result.errors.append(
            f"{path.name}: height mismatch (json={result.image_height}, image={expected_height})"
        )

    objects = data.get("objects")
    if not isinstance(objects, list):
        result.errors.append(f"{path.name}: missing or non-list 'objects' field")
        return result

    for obj in objects:
        if not isinstance(obj, dict):
            result.warnings.append(f"{path.name}: skipping non-dict object entry")
            continue

        obj_type = str(obj.get("type", "")).strip().lower()
        label = str(obj.get("label", "")).strip().lower()

        if obj_type in POLYGON_TYPES:
            if label not in CLASS_TO_ID:
                result.unknown_labels.append(label)
                result.warnings.append(
                    f"{path.name}: unknown {obj_type} label '{label}' (not mapped to any class)"
                )
            coords = _extract_polygon_coords(
                obj, obj_type, eff_w, eff_h, result.warnings, path.name
            )
            if coords is not None:
                pts_px, pts_norm = coords
                result.polygons.append(
                    PolygonAnnotation(
                        obj_type=obj_type,
                        label=label,
                        points_px=pts_px,
                        points_norm=pts_norm,
                        source_file=str(path),
                    )
                )
        elif obj_type in KEYPOINT_TYPES:
            if label and label not in WAYPOINT_LABELS:
                result.warnings.append(
                    f"{path.name}: unexpected keypoint label '{label}'"
                )
            kp = _extract_keypoint_coords(obj, eff_w, eff_h, result.warnings, path.name)
            if kp is not None:
                pts_px, pts_norm, indices = kp
                result.waypoints.append(
                    WaypointAnnotation(
                        label=label or "waypoint",
                        points_px=pts_px,
                        points_norm=pts_norm,
                        indices=indices,
                        source_file=str(path),
                    )
                )
        else:
            result.warnings.append(f"{path.name}: unsupported annotation type '{obj_type}'")

    return result


def _find_annotation_json(directory: Optional[Path], stem: str) -> Optional[Path]:
    if directory is None or not directory.exists():
        return None
    for candidate in (
        directory / f"{stem}.contours.json",
        directory / f"{stem}.json",
    ):
        if candidate.exists():
            return candidate
    return None


def _find_legacy_mask(mask_dir: Optional[Path], image_path: Path) -> Optional[Path]:
    if mask_dir is None or not mask_dir.exists():
        return None
    for candidate in (
        mask_dir / image_path.name,
        mask_dir / f"{image_path.stem}.png",
        mask_dir / f"{image_path.stem}.jpg",
    ):
        if candidate.exists():
            return candidate
    return None


def load_sample_annotations(
    image_path: Path | str,
    mask_dir: Optional[Path | str] = None,
    waypoint_dir: Optional[Path | str] = None,
) -> SampleAnnotations:
    """Load and merge annotations for one image from masks/ and waypoints/ directories.

    Supports both separate annotation JSONs and mixed single-JSON files.
    """
    img_path = Path(image_path)
    img = cv2.imread(str(img_path))
    if img is None:
        raise RuntimeError(f"Cannot read image: {img_path}")
    h, w = img.shape[:2]

    sample = SampleAnnotations(
        image_path=img_path,
        stem=img_path.stem,
        session_id=infer_session_id(img_path),
        image_width=w,
        image_height=h,
        image_md5=file_md5(img_path),
    )

    m_dir = Path(mask_dir) if mask_dir is not None else None
    w_dir = Path(waypoint_dir) if waypoint_dir is not None else None

    mask_json = _find_annotation_json(m_dir, img_path.stem)
    wp_json = _find_annotation_json(w_dir, img_path.stem)

    mask_parsed: Optional[ParsedAnnotationFile] = None
    wp_parsed: Optional[ParsedAnnotationFile] = None

    if mask_json is not None:
        mask_parsed = parse_annotation_file(mask_json, expected_width=w, expected_height=h)
        sample.polygons.extend(mask_parsed.polygons)
        sample.unknown_labels.extend(mask_parsed.unknown_labels)
        sample.warnings.extend(mask_parsed.warnings)
        sample.errors.extend(mask_parsed.errors)
    else:
        legacy = _find_legacy_mask(m_dir, img_path)
        if legacy is not None:
            sample.legacy_mask_path = legacy
        elif m_dir is not None:
            sample.warnings.append(f"{img_path.name}: missing mask annotation in {m_dir}")

    if wp_json is not None:
        wp_parsed = parse_annotation_file(wp_json, expected_width=w, expected_height=h)
        # If a future mixed JSON lives in waypoints/, keep any polygons too
        if wp_parsed.polygons and not sample.polygons:
            sample.polygons.extend(wp_parsed.polygons)
        sample.unknown_labels.extend(wp_parsed.unknown_labels)
        sample.warnings.extend(wp_parsed.warnings)
        sample.errors.extend(wp_parsed.errors)

    # Waypoint selection: prefer dedicated waypoints/ file over keypoints embedded in masks/
    if wp_parsed is not None and wp_parsed.waypoints:
        sample.waypoints = wp_parsed.waypoints[0]
        sample.waypoint_source = "waypoints_dir"
        if len(wp_parsed.waypoints) > 1:
            sample.warnings.append(
                f"{img_path.name}: multiple waypoint objects ({len(wp_parsed.waypoints)}) in {wp_json.name}; using first"
            )
        if mask_parsed is not None and mask_parsed.waypoints:
            mkp = mask_parsed.waypoints[0].points_norm
            wkp = sample.waypoints.points_norm
            if mkp.shape != wkp.shape or not np.allclose(mkp, wkp, atol=1e-4):
                sample.warnings.append(
                    f"{img_path.name}: conflicting keypoints in masks/ and waypoints/; using waypoints/"
                )
    elif mask_parsed is not None and mask_parsed.waypoints:
        sample.waypoints = mask_parsed.waypoints[0]
        sample.waypoint_source = "masks_dir_mixed"
    elif w_dir is not None:
        sample.warnings.append(f"{img_path.name}: missing waypoint annotation")

    return sample


def rasterize_polygons(
    polygons: Sequence[PolygonAnnotation],
    width: int,
    height: int,
    class_to_id: Dict[str, int] = CLASS_TO_ID,
    raster_order: Sequence[str] = RASTER_ORDER,
) -> np.ndarray:
    """Rasterize known-class polygons/contours into a [H, W] uint8 semantic label map."""
    mask = np.zeros((height, width), dtype=np.uint8)
    by_label: Dict[str, List[PolygonAnnotation]] = {}
    for poly in polygons:
        if poly.label in class_to_id and poly.label != "background":
            by_label.setdefault(poly.label, []).append(poly)

    scale = np.array([width, height], dtype=np.float32)
    for label in raster_order:
        cls_id = class_to_id.get(label)
        if cls_id is None or label not in by_label:
            continue
        for poly in by_label[label]:
            pts = np.round(poly.points_norm * scale).astype(np.int32)
            pts[:, 0] = np.clip(pts[:, 0], 0, width - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, height - 1)
            if len(pts) >= 3:
                cv2.fillPoly(mask, [pts], int(cls_id))
    return mask


def resample_waypoints(points: np.ndarray, num_waypoints: int) -> np.ndarray:
    """Resample an ordered [K, 2] waypoint polyline to [num_waypoints, 2] by arc length.

    Preserves exact endpoints and ordering. If K == num_waypoints, returns a copy unchanged.
    """
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) == 0:
        raise ValueError(f"Expected [K, 2] non-empty waypoint array, got shape {pts.shape}")
    if num_waypoints <= 0:
        raise ValueError("num_waypoints must be positive")
    if len(pts) == num_waypoints:
        return pts.copy()
    if len(pts) == 1:
        return np.repeat(pts, num_waypoints, axis=0)

    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum_s = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(cum_s[-1])
    if total_len < 1e-8:
        return np.repeat(pts[:1], num_waypoints, axis=0)

    target_s = np.linspace(0.0, total_len, num_waypoints, dtype=np.float32)
    u = np.interp(target_s, cum_s, pts[:, 0])
    v = np.interp(target_s, cum_s, pts[:, 1])
    return np.stack([u, v], axis=-1).astype(np.float32)


def validate_dataset(dataset_dir: Path | str) -> Dict[str, Any]:
    """Validate an entire dataset directory (images/, masks/, waypoints/)."""
    root = Path(dataset_dir)
    image_dir = root / "images"
    mask_dir = root / "masks"
    waypoint_dir = root / "waypoints"

    image_paths = sorted(
        p for p in image_dir.glob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    samples: List[SampleAnnotations] = []
    md5_groups: Dict[str, List[str]] = {}
    session_counts: Dict[str, int] = {}
    class_polygon_counts: Dict[str, int] = {k: 0 for k in CLASS_TO_ID if k != "background"}
    unknown_label_counts: Dict[str, int] = {}
    wp_length_counts: Dict[int, int] = {}
    pixel_class_counts = np.zeros(len(CLASS_TO_ID), dtype=np.int64)

    usable_wp = 0
    usable_plowed_unplowed = 0
    all_warnings: List[str] = []
    all_errors: List[str] = []

    for img_path in image_paths:
        s = load_sample_annotations(img_path, mask_dir, waypoint_dir)
        samples.append(s)
        md5_groups.setdefault(s.image_md5, []).append(img_path.name)
        session_counts[s.session_id] = session_counts.get(s.session_id, 0) + 1

        present_labels = set()
        for poly in s.polygons:
            if poly.label in class_polygon_counts:
                class_polygon_counts[poly.label] += 1
                present_labels.add(poly.label)
        for ul in s.unknown_labels:
            unknown_label_counts[ul] = unknown_label_counts.get(ul, 0) + 1

        if "plowed" in present_labels and "unplowed" in present_labels:
            usable_plowed_unplowed += 1

        if s.waypoints is not None and len(s.waypoints.points_norm) >= 2:
            usable_wp += 1
            n_pts = len(s.waypoints.points_norm)
            wp_length_counts[n_pts] = wp_length_counts.get(n_pts, 0) + 1

        # Compute pixel class distribution at 320x180 for speed
        mask_small = rasterize_polygons(s.polygons, width=320, height=180)
        for cls_id in range(len(CLASS_TO_ID)):
            pixel_class_counts[cls_id] += int(np.sum(mask_small == cls_id))

        all_warnings.extend(s.warnings)
        all_errors.extend(s.errors)

    duplicate_groups = {h: names for h, names in md5_groups.items() if len(names) > 1}
    total_pixels = int(pixel_class_counts.sum()) or 1
    pixel_class_fractions = {
        ID_TO_CLASS[i]: round(float(pixel_class_counts[i] / total_pixels), 4)
        for i in range(len(CLASS_TO_ID))
    }

    return {
        "dataset_dir": str(root),
        "total_images": len(image_paths),
        "unique_images_by_md5": len(md5_groups),
        "duplicate_image_groups": duplicate_groups,
        "sessions": session_counts,
        "usable_waypoint_sequences": usable_wp,
        "samples_with_both_plowed_and_unplowed": usable_plowed_unplowed,
        "polygon_label_counts": class_polygon_counts,
        "unknown_label_counts": unknown_label_counts,
        "waypoint_length_distribution": wp_length_counts,
        "pixel_class_fractions": pixel_class_fractions,
        "warning_count": len(all_warnings),
        "error_count": len(all_errors),
        "warnings": all_warnings,
        "errors": all_errors,
    }
