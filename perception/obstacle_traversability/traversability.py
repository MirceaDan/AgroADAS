"""Obstacle detection and traversability estimation from depth + semantic segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from perception.common.types import Obstacle2D
from perception.depth_estimation.depth_estimator import DepthEstimationOutput
from perception.terrain_segmentation.segmenter import TerrainClass, TerrainSegmentationOutput


@dataclass
class TraversabilityResult:
    traversable_mask: np.ndarray  # [H, W] bool
    obstacles: List[Obstacle2D]
    min_clearance_m: float


class TraversabilityEstimator:
    """Combines semantic obstacle mask and depth+uncertainty into robot-frame obstacles."""

    def __init__(self, max_acceptable_uncertainty_m: float = 1.5, obstacle_range_m: float = 4.0):
        self.max_uncertainty = max_acceptable_uncertainty_m
        self.obstacle_range_m = obstacle_range_m

    def evaluate(
        self,
        seg: TerrainSegmentationOutput,
        depth: DepthEstimationOutput,
        timestamp_ms: int,
    ) -> TraversabilityResult:
        is_obs_class = seg.mask == int(TerrainClass.OBSTACLE)
        valid_depth = (depth.depth_map > 0.1) & (depth.uncertainty_map <= self.max_uncertainty)
        traversable = (~is_obs_class) & valid_depth

        obstacles: List[Obstacle2D] = []
        min_clearance = float("inf")

        if np.any(is_obs_class):
            obs_depths = depth.depth_map[is_obs_class & (depth.depth_map > 0.1)]
            if obs_depths.size > 0:
                nearest = float(np.min(obs_depths))
                min_clearance = min(min_clearance, nearest)
                if nearest <= self.obstacle_range_m:
                    obstacles.append(
                        Obstacle2D(
                            x=nearest,
                            y=0.0,
                            radius_m=0.35,
                            confidence=0.80,
                            timestamp_ms=timestamp_ms,
                        )
                    )

        return TraversabilityResult(
            traversable_mask=traversable,
            obstacles=obstacles,
            min_clearance_m=min_clearance,
        )
