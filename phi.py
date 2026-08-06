"""
==========================================================================
SBCWL - Semantic Boundary Constrained Waypoint Learning

phi.py

Boundary-to-Waypoint Mapping Operator

    Φ : B -> W_gt

Author:
    Mircea Suceveanu

Description
-----------
Transforms a semantic segmentation mask into an ordered sequence of
ground-truth waypoints.

Pipeline

Semantic Mask
        │
        ▼
Boundary Extraction
        │
        ▼
Largest Connected Boundary
        │
        ▼
Boundary Graph
        │
        ▼
Ordered Boundary
        │
        ▼
Arc-Length Sampling
        │
        ▼
Ground Truth Waypoints

Unlike conventional datasets, waypoint annotations are never stored.
They are generated online from the semantic mask during training.
==========================================================================
"""

from __future__ import annotations

import cv2
import numpy as np

from collections import defaultdict, deque
from typing import Dict, List, Tuple

Point = Tuple[int, int]

# -------------------------------------------------------------------------
# Boundary Extraction
# -------------------------------------------------------------------------
def extract_boundary(label_map: np.ndarray) -> np.ndarray:
    """
    Computes the semantic boundary

        B = ∂L

    using a morphological gradient.

    Parameters
    ----------
    label_map : ndarray [H,W]

        Integer semantic labels.

    Returns
    -------
    boundary : ndarray [H,W]

        Binary image containing only boundary pixels.
    """
    labels = label_map.astype(np.uint8)
    kernel = np.ones((3,3), np.uint8)
    dilated = cv2.dilate(labels, kernel)
    eroded = cv2.erode(labels, kernel)
    boundary = (dilated != eroded).astype(np.uint8)
    return boundary

# -------------------------------------------------------------------------
# Boundary Pixels
# -------------------------------------------------------------------------
def boundary_pixels(boundary: np.ndarray) -> List[Point]:
    """
    Returns all boundary pixels.

    Coordinates are returned as

        (row, column)

    because NumPy indexing follows

        image[row, column]
    """
    pts = np.argwhere(boundary > 0)
    return [tuple(p) for p in pts]

# -------------------------------------------------------------------------
# Boundary Graph
# -------------------------------------------------------------------------
def build_graph(points: List[Point]) -> Dict[Point, List[Point]]:
    """
    Builds an 8-connected graph from the boundary pixels.
    """
    point_set = set(points)
    graph = defaultdict(list)
    neighbours = [
        (-1,-1), (-1,0), (-1,1),
        ( 0,-1),         ( 0,1),
        ( 1,-1), ( 1,0), ( 1,1)
    ]
    for r, c in points:
        for dr, dc in neighbours:
            q = (r + dr, c + dc)
            if q in point_set:
                graph[(r,c)].append(q)

    return graph

# -------------------------------------------------------------------------
# Start Node
# -------------------------------------------------------------------------
def select_start_node(points: List[Point],
                      image_width: int) -> Point:
    """
    Chooses the waypoint ordering origin.

    Strategy

    1. largest row (closest to vehicle)

    2. closest to image centre
    """
    max_row = max(r for r, _ in points)
    candidates = [
        p for p in points
        if p[0] == max_row
    ]

    centre = image_width / 2.0
    start = min(
        candidates,
        key=lambda p: abs(p[1] - centre)
    )

    return start

# -------------------------------------------------------------------------
# Euclidean Distance
# -------------------------------------------------------------------------
def euclidean(a: Point,
              b: Point) -> float:
    return float(
        np.hypot(
            a[0]-b[0],
            a[1]-b[1]
        )
    )

# -------------------------------------------------------------------------
# Boundary Ordering
# -------------------------------------------------------------------------
def order_boundary(graph: Dict[Point, List[Point]],
                   start: Point) -> List[Point]:
    """
    Orders the boundary pixels into a continuous polyline.

    Starting from the closest point to the vehicle,
    neighbouring pixels are visited exactly once.

    Returns
    -------
    ordered_points
    """
    ordered = []
    visited = set()
    current = start
    previous = None
    while True:
        ordered.append(current)
        visited.add(current)
        neighbours = [
            p for p in graph[current]
            if p not in visited
        ]

        if len(neighbours) == 0:
            break

        #
        # If multiple neighbours exist,
        # continue with the closest direction.
        #
        if previous is None:
            next_point = min(
                neighbours,
                key=lambda p: euclidean(current, p)
            )
        else:
            #
            # Direction continuity.
            #
            direction = np.array(current) - np.array(previous)
            best_score = -1e9
            next_point = neighbours[0]
            for candidate in neighbours:
                d = np.array(candidate) - np.array(current)
                score = np.dot(direction, d)
                if score > best_score:
                    best_score = score
                    next_point = candidate

        previous = current
        current = next_point
    return ordered

# -------------------------------------------------------------------------
# Arc Length Parameterization
# -------------------------------------------------------------------------
def arc_length(points: List[Point]) -> np.ndarray:
    """
    Computes cumulative arc length.

    Returns

        s[i]

    where

        s[0]=0

        s[-1]=total boundary length
    """
    if len(points) == 0:
        return np.array([])

    s = [0.0]
    for i in range(1, len(points)):
        ds = euclidean(
            points[i],
            points[i-1]
        )
        s.append(
            s[-1] + ds
        )

    return np.asarray(
        s,
        dtype=np.float32
    )

# -------------------------------------------------------------------------
# Uniform Arc-Length Sampling
# -------------------------------------------------------------------------
def sample_boundary(points: List[Point],
                    s: np.ndarray,
                    num_waypoints: int) -> np.ndarray:
    """
    Samples equally spaced waypoints
    along the ordered boundary.
    """
    if len(points) == 0:
        return np.zeros(
            (num_waypoints,2),
            dtype=np.float32
        )

    total = s[-1]
    targets = np.linspace(
        0,
        total,
        num_waypoints
    )
    waypoints = []
    for t in targets:
        idx = np.searchsorted(
            s,
            t
        )

        idx = min(
            idx,
            len(points)-1
        )

        r, c = points[idx]

        #
        # Image coordinates
        #
        waypoints.append(
            [
                float(c),
                float(r)
            ]
        )

    return np.asarray(
        waypoints,
        dtype=np.float32
    )

# -------------------------------------------------------------------------
# Phi Operator
# -------------------------------------------------------------------------
def phi(label_map: np.ndarray,
        num_waypoints: int = 5) -> np.ndarray:
    """
    Boundary-to-Waypoint Mapping Operator

        Φ : B → W_gt

    Parameters
    ----------
    label_map

        Integer semantic segmentation.

    num_waypoints

        Number of generated waypoints.

    Returns
    -------

    ndarray [N,2]

        Ordered image-space waypoints

            (u,v)
    """
    H, W = label_map.shape[:2]

    #
    # Step 1
    #
    boundary = extract_boundary(label_map)

    #
    # Step 2
    #
    boundary = largest_component(boundary)

    #
    # Step 3
    #
    points = boundary_pixels(boundary)

    #
    # Fallback
    #
    if len(points) < 2:
        return np.array([
            [
                W/2.0,
                H*(0.9-i*0.1)
            ]

            for i in range(num_waypoints)
        ], dtype=np.float32)

    #
    # Step 4
    #
    graph = build_graph(points)

    #
    # Step 5
    #
    start = select_start_node(
        points,
        W
    )

    #
    # Step 6
    #
    ordered = order_boundary(
        graph,
        start
    )

    #
    # Step 7
    #
    s = arc_length(
        ordered
    )

    #
    # Step 8
    #
    waypoints = sample_boundary(
        ordered,
        s,
        num_waypoints
    )

    return waypoints

# -------------------------------------------------------------------------
# Debug Visualization
# -------------------------------------------------------------------------
def draw_waypoints(image,
                   waypoints,
                   radius=6):
    img = image.copy()
    for i, (u,v) in enumerate(waypoints):
        cv2.circle(
            img,
            (int(u), int(v)),
            radius,
            (0,0,255),
            -1
        )

        cv2.putText(
            img,
            str(i),
            (int(u)+5,int(v)-5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255,255,0),
            1,
            cv2.LINE_AA
        )

    return img

def draw_boundary(image,
                  boundary):
    img = image.copy()
    img[boundary>0] = (0,255,255)
    return img

def visualize_phi(image,
                  mask,
                  num_waypoints=5):
    boundary = extract_boundary(mask)
    boundary = largest_component(boundary)
    waypoints = phi(
        mask,
        num_waypoints
    )

    overlay = draw_boundary(
        image,
        boundary
    )

    overlay = draw_waypoints(
        overlay,
        waypoints
    )

    return overlay