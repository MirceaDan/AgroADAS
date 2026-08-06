"""
SBCWL — Boundary-to-Waypoint Mapping Operator

    Phi : B -> W_gt

Derives an ordered sequence of N navigation waypoints from the semantic
boundary extracted from the discrete label map:

    B = { (x, y) | nabla L(x, y) != 0 }

Algorithm
---------
1.  Extract the semantic boundary B = partial L using a morphological
    gradient (dilation - erosion) on the label map.
2.  Collect all boundary pixel coordinates.
3.  Divide the boundary into N horizontal strips ordered from bottom
    (near vehicle) to top (far ahead).
4.  Return the centroid (u, v) of each strip as the corresponding
    waypoint.  If a strip is empty, fall back to the nearest boundary
    pixel.

The output is fully determined by the semantic mask — no separate
waypoint annotation is required.

Reference
---------
SBCWL paper, Section 3:
    W_gt = Phi(B),   pipeline: I -> S -> L -> B -> Phi(B) -> W_gt
"""

import numpy as np
import cv2


# ---------------------------------------------------------------------------
# Boundary extraction  B = partial L
# ---------------------------------------------------------------------------

def extract_boundary(label_map: np.ndarray) -> np.ndarray:
    """Extract semantic boundary B = partial L.

    B = { (x, y) | nabla L(x, y) != 0 }

    Uses a 3x3 morphological gradient to detect pixels where the
    label transitions between semantic classes.

    Args:
        label_map : [H, W] integer label map (any integer dtype).

    Returns:
        boundary  : [H, W] binary uint8 mask — 1 at boundary pixels,
                    0 elsewhere.
    """
    label = label_map.astype(np.uint8)
    kernel  = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(label, kernel, iterations=1)
    eroded  = cv2.erode(label,  kernel, iterations=1)
    return (dilated != eroded).astype(np.uint8)


# ---------------------------------------------------------------------------
# Boundary-to-Waypoint Mapping Operator  Phi
# ---------------------------------------------------------------------------

def phi(label_map: np.ndarray, num_waypoints: int) -> np.ndarray:
    """Boundary-to-Waypoint Mapping Operator  Phi: B -> W_gt.

    Transforms the semantic boundary into an ordered sequence of N
    navigation waypoints in image coordinates.

    Args:
        label_map     : [H, W] discrete semantic label map (numpy array).
        num_waypoints : N — number of waypoints to generate.

    Returns:
        waypoints : [N, 2] float32 array of (u, v) image coordinates
                    ordered from near (large v) to far (small v),
                    where u = column index and v = row index.
    """
    H, W = label_map.shape[:2]

    # --- Step 1: extract boundary -----------------------------------------
    boundary = extract_boundary(label_map)
    yx = np.argwhere(boundary > 0)   # [M, 2]  — (row, col)

    # Fallback when no boundary is detected
    if len(yx) == 0:
        vs = np.linspace(H - 1, H // 3, num_waypoints)
        us = np.full(num_waypoints, W / 2.0)
        return np.stack([us, vs], axis=1).astype(np.float32)

    rows = yx[:, 0].astype(np.float32)
    cols = yx[:, 1].astype(np.float32)

    v_min = float(rows.min())
    v_max = float(rows.max())

    # --- Step 2: N strip centres from bottom to top -----------------------
    strip_centers = np.linspace(v_max, v_min, num_waypoints)
    strip_radius  = max((v_max - v_min) / max(num_waypoints, 1) / 2.0, 5.0)

    # --- Step 3: centroid of each strip -----------------------------------
    waypoints = []
    for v_c in strip_centers:
        in_strip = np.abs(rows - v_c) <= strip_radius

        if in_strip.any():
            u = float(cols[in_strip].mean())
            v = float(rows[in_strip].mean())
        else:
            # nearest boundary pixel
            idx = int(np.argmin(np.abs(rows - v_c)))
            u = float(cols[idx])
            v = float(rows[idx])

        waypoints.append([u, v])

    return np.array(waypoints, dtype=np.float32)
