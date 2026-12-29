"""
AgroADAS Dataset Loader (SBCWL)

Loads RGB images, semantic segmentation masks rasterized from polygon/contour
annotations, and manually annotated ordered waypoints (with optional Phi(B)
fallback when manual waypoints are absent).

Supports both separate `masks/` + `waypoints/` JSONs and mixed single-JSON
annotation files, as well as leak-free session-grouped train/val splitting.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch.utils.data import Dataset

try:
    from . import config
    from .annotations import (
        IMAGE_EXTENSIONS,
        SampleAnnotations,
        load_sample_annotations,
        rasterize_polygons,
        resample_waypoints,
    )
    from .phi import extract_navigation_boundary, phi
except ImportError:
    import config
    from annotations import (
        IMAGE_EXTENSIONS,
        SampleAnnotations,
        load_sample_annotations,
        rasterize_polygons,
        resample_waypoints,
    )
    from phi import extract_navigation_boundary, phi


def compute_waypoint_boundary_distances(
    mask_np: np.ndarray,
    waypoints_norm: np.ndarray,
) -> Tuple[np.ndarray, bool]:
    """Compute normalized Euclidean distance from each waypoint to the navigation boundary.

    Distances are normalized by the image diagonal sqrt(H^2 + W^2) so they are
    resolution-independent and on the same [0, 1] scale as normalized waypoints.
    """
    h, w = mask_np.shape[:2]
    boundary = extract_navigation_boundary(mask_np)
    if not np.any(boundary > 0):
        return np.zeros((len(waypoints_norm),), dtype=np.float32), False

    dist_px = distance_transform_edt(boundary == 0).astype(np.float32)
    diag = math.hypot(float(h), float(w))
    dist_norm = dist_px / max(diag, 1.0)

    us = np.clip(np.round(waypoints_norm[:, 0] * (w - 1)).astype(np.int32), 0, w - 1)
    vs = np.clip(np.round(waypoints_norm[:, 1] * (h - 1)).astype(np.int32), 0, h - 1)
    return dist_norm[vs, us].astype(np.float32), True


def deduplicate_samples_by_md5(
    samples: Sequence[SampleAnnotations],
) -> Tuple[List[SampleAnnotations], List[str]]:
    """Keep one representative sample per unique image MD5 hash.

    When duplicate images exist with differing annotation quality, prefers the
    copy with fewer unknown labels and with both plowed+unplowed present.
    """
    groups: Dict[str, List[SampleAnnotations]] = {}
    for s in samples:
        groups.setdefault(s.image_md5, []).append(s)

    kept: List[SampleAnnotations] = []
    dropped: List[str] = []

    def _quality_key(s: SampleAnnotations) -> Tuple[int, int, int, str]:
        labels = {p.label for p in s.polygons}
        has_pair = int("plowed" in labels and "unplowed" in labels)
        return (
            has_pair,
            -len(s.unknown_labels),
            -len(s.warnings),
            s.stem,
        )

    for md5_hash, grp in groups.items():
        grp_sorted = sorted(grp, key=_quality_key, reverse=True)
        kept.append(grp_sorted[0])
        for dup in grp_sorted[1:]:
            dropped.append(dup.image_path.name)

    kept.sort(key=lambda s: s.image_path.name)
    return kept, dropped


def split_by_session(
    samples: Sequence[SampleAnnotations],
    val_sessions: Optional[Sequence[str]] = None,
    val_fraction: float = 0.2,
) -> Tuple[List[SampleAnnotations], List[SampleAnnotations]]:
    """Split samples into train and validation sets grouped by recording session_id.

    Prevents frame-level temporal leakage across consecutive video frames.
    """
    by_session: Dict[str, List[SampleAnnotations]] = {}
    for s in samples:
        by_session.setdefault(s.session_id, []).append(s)

    if len(by_session) < 2:
        raise ValueError(
            f"Need at least 2 distinct recording sessions for a leak-free split, found {len(by_session)}"
        )

    if val_sessions is not None:
        val_set = set(val_sessions)
    else:
        # Prefer holding out smaller/independent sessions first so training retains
        # multi-frame diversity while validation tests unseen sessions.
        ordered_sessions = sorted(by_session.keys(), key=lambda k: (len(by_session[k]), k))
        target_val = max(1, int(round(len(samples) * val_fraction)))
        val_set = set()
        val_count = 0
        for sess in ordered_sessions:
            if len(val_set) >= len(by_session) - 1:
                break
            val_set.add(sess)
            val_count += len(by_session[sess])
            if val_count >= target_val:
                break

    train_samples = [s for s in samples if s.session_id not in val_set]
    val_samples = [s for s in samples if s.session_id in val_set]
    return train_samples, val_samples


class AgroADASDataset(Dataset):
    """Dataset yielding RGB images, semantic masks, normalized waypoints, and boundary offsets."""

    def __init__(
        self,
        root_dir: Path | str,
        transforms=None,
        num_waypoints: int = config.NUM_WAYPOINTS,
        samples: Optional[Sequence[SampleAnnotations]] = None,
        allow_phi_fallback: bool = True,
        mask_size: Optional[Tuple[int, int]] = None,
    ):
        self.root_dir = Path(root_dir)
        self.image_dir = self.root_dir / "images"
        self.mask_dir = self.root_dir / "masks"
        self.waypoint_dir = self.root_dir / "waypoints"
        self.transforms = transforms
        self.num_waypoints = num_waypoints
        self.allow_phi_fallback = allow_phi_fallback
        self.mask_size = mask_size

        if samples is not None:
            self.samples = list(samples)
        else:
            image_paths = sorted(
                p
                for p in self.image_dir.glob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not image_paths:
                raise RuntimeError(f"No images found inside {self.image_dir}")
            self.samples = [
                load_sample_annotations(p, self.mask_dir, self.waypoint_dir)
                for p in image_paths
            ]

        if not self.samples:
            raise RuntimeError("AgroADASDataset initialized with zero samples")

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image(self, path: Path) -> np.ndarray:
        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError(f"Cannot read image: {path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def _load_mask(self, meta: SampleAnnotations, width: int, height: int) -> np.ndarray:
        if meta.polygons:
            return rasterize_polygons(meta.polygons, width=width, height=height)
        if meta.legacy_mask_path is not None:
            mask = cv2.imread(str(meta.legacy_mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise RuntimeError(f"Cannot read legacy mask: {meta.legacy_mask_path}")
            if mask.shape[:2] != (height, width):
                mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
            return mask
        return np.zeros((height, width), dtype=np.uint8)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        meta = self.samples[idx]
        image = self._load_image(meta.image_path)
        h, w = image.shape[:2]

        # Rasterize polygons at target resolution if known, else image resolution
        rw, rh = self.mask_size if self.mask_size is not None else (w, h)
        mask = self._load_mask(meta, width=rw, height=rh)

        if meta.waypoints is not None and len(meta.waypoints.points_norm) >= 2:
            waypoints = resample_waypoints(meta.waypoints.points_norm, self.num_waypoints)
            wp_source = meta.waypoint_source
        elif self.allow_phi_fallback:
            waypoints = phi(mask, num_waypoints=self.num_waypoints, normalize=True)
            wp_source = "phi_fallback"
        else:
            raise RuntimeError(f"Sample {meta.stem} has no manual waypoint annotations")

        sample: Dict[str, object] = {
            "image": image,
            "mask": mask,
            "waypoints": waypoints,
        }

        if self.transforms is not None:
            sample = self.transforms(sample)

        mask_np = (
            sample["mask"].numpy()
            if isinstance(sample["mask"], torch.Tensor)
            else np.asarray(sample["mask"])
        )
        wp_np = (
            sample["waypoints"].numpy()
            if isinstance(sample["waypoints"], torch.Tensor)
            else np.asarray(sample["waypoints"], dtype=np.float32)
        )
        target_bdist, has_boundary = compute_waypoint_boundary_distances(mask_np, wp_np)

        sample["target_boundary_dist"] = torch.tensor(target_bdist, dtype=torch.float32)
        sample["has_boundary"] = torch.tensor(has_boundary, dtype=torch.bool)
        sample["stem"] = meta.stem
        sample["session_id"] = meta.session_id
        sample["waypoint_source"] = wp_source
        return sample