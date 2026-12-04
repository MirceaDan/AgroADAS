#!/usr/bin/env python3
"""
AgroADAS Custom Android App Icon Generator (GPU-accelerated 3D SDF Studio Renderer).

Renders an original, studio-lit 3D miniature of the AgroADAS autonomous garden tractor
from a front three-quarter angle using physically-based shading (GGX specular, ambient
occlusion, softbox reflections, emissive DRL bloom, and soft contact shadows).

Outputs:
  - High-resolution 1024x1024 source artwork in android/branding/:
      * agroadas_icon_1024.png             (primary square app icon)
      * agroadas_icon_foreground_1024.png  (transparent adaptive-icon foreground, 66% safe zone)
      * agroadas_icon_background_1024.png  (deep charcoal + subtle green studio background)
      * agroadas_icon_monochrome_1024.png  (simplified monochrome themed icon preview)
  - All Android launcher mipmap & drawable resources in android/app/src/main/res/
  - Optional visual review contact sheet (including circle, squircle, and 48x48 previews)
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Signed Distance Field (SDF) primitives in PyTorch (vectorized over pixels)
# ---------------------------------------------------------------------------

def sd_box(p: torch.Tensor, b: tuple[float, float, float]) -> torch.Tensor:
    bx, by, bz = b
    q = torch.abs(p) - torch.tensor([bx, by, bz], device=p.device, dtype=p.dtype)
    return torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1) + torch.clamp(
        torch.amax(q, dim=-1), max=0.0
    )


def sd_round_box(p: torch.Tensor, b: tuple[float, float, float], r: float) -> torch.Tensor:
    return sd_box(p, b) - r


def sd_cylinder_x(p: torch.Tensor, radius: float, half_w: float) -> torch.Tensor:
    d_rad = torch.sqrt(p[..., 1] ** 2 + p[..., 2] ** 2 + 1e-12) - radius
    d_ax = torch.abs(p[..., 0]) - half_w
    outside = torch.sqrt(torch.clamp(d_rad, min=0.0) ** 2 + torch.clamp(d_ax, min=0.0) ** 2 + 1e-12)
    inside = torch.clamp(torch.maximum(d_rad, d_ax), max=0.0)
    return outside + inside


def sd_capsule(
    p: torch.Tensor, a: tuple[float, float, float], b: tuple[float, float, float], r: float
) -> torch.Tensor:
    va = torch.tensor(a, device=p.device, dtype=p.dtype)
    vb = torch.tensor(b, device=p.device, dtype=p.dtype)
    pa = p - va
    ba = vb - va
    h = torch.clamp(torch.sum(pa * ba, dim=-1) / (torch.sum(ba * ba) + 1e-12), 0.0, 1.0)
    return torch.linalg.norm(pa - ba * h.unsqueeze(-1), dim=-1) - r


def smin(a: torch.Tensor, b: torch.Tensor, k: float) -> torch.Tensor:
    h = torch.clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def smax(a: torch.Tensor, b: torch.Tensor, k: float) -> torch.Tensor:
    return -smin(-a, -b, k)


# ---------------------------------------------------------------------------
# AgroADAS Autonomous Garden Tractor 3D SDF Scene
# Coordinate convention:
#   +X = right side of tractor (facing viewer in 3/4 view)
#   +Y = up (ground plane at y = 0.0)
#   +Z = front of tractor (facing viewer-left in 3/4 view)
# ---------------------------------------------------------------------------

# Material IDs:
#   1 = Forest-green satin metallic armor body
#   2 = Matte charcoal-black front fascia / sills / chassis
#   3 = Blue-black solar panel array (with procedural cell grid)
#   4 = Emissive crisp white front LED light bar
#   5 = Dark rugged rubber tire
#   6 = Dark satin-alloy wheel rim
#   7 = Front CV camera housing / optical glass lens
#   8 = Subtle crimson-red rear safety beacon / E-stop
#   9 = Subtle emerald technical accent trim


def tractor_body_sdf(p: torch.Tensor) -> torch.Tensor:
    """Sculpted angular forest-green autonomous tractor shell with crisp automotive chamfers."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]

    # Angular base hull with tight automotive bevel (r=0.045, not blobby)
    base = sd_round_box(
        torch.stack([x, y - 0.43, z], dim=-1),
        (0.50, 0.255, 0.74),
        0.045,
    )

    # Crisp sloped aerodynamic front hood plane
    hood_cut = (y - 0.65) * 0.89 + (z - 0.36) * 0.46
    # Subtle flat-crowned roof plane so the solar panel sits flush & unified
    roof_cut = (y - 0.705) * 0.995 + (z - 0.05) * 0.09
    # Angular rear chamfer
    rear_cut = (y - 0.68) * 0.88 - (z + 0.54) * 0.47
    # Muscular chamfered side shoulder (angled greenhouse above vertical fender)
    shoulder_cut = (torch.abs(x) - 0.47) * 0.84 + (y - 0.50) * 0.54
    # Subtle front nose taper in X
    nose_taper = (torch.abs(x) - 0.51) * 0.94 + (z - 0.58) * 0.34
    # Clean bottom chassis clearance
    bottom_cut = -(y - 0.145)

    body = smax(base, hood_cut, 0.032)
    body = smax(body, roof_cut, 0.025)
    body = smax(body, rear_cut, 0.032)
    body = smax(body, shoulder_cut, 0.028)
    body = smax(body, nose_taper, 0.028)
    body = smax(body, bottom_cut, 0.02)

    # Carve wheel arches cleanly into the dark forest-green fenders
    for sx in (-1.0, 1.0):
        # Hero front wheel arch
        wf = torch.stack([x - sx * 0.47, y - 0.27, z - 0.21], dim=-1)
        d_wf = sd_cylinder_x(wf, 0.315, 0.165)
        body = smax(body, -d_wf, 0.018)
        # Smaller tucked rear wheel arch
        wr = torch.stack([x - sx * 0.44, y - 0.20, z + 0.46], dim=-1)
        d_wr = sd_cylinder_x(wr, 0.225, 0.14)
        body = smax(body, -d_wr, 0.018)

    return body


def wheel_sdf(
    p: torch.Tensor, cx: float, cy: float, cz: float, radius: float, half_w: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (tire_sdf, rim_sdf) for one rugged off-road wheel."""
    q = torch.stack([p[..., 0] - cx, p[..., 1] - cy, p[..., 2] - cz], dim=-1)
    r_yz = torch.sqrt(q[..., 1] ** 2 + q[..., 2] ** 2 + 1e-12)
    ang = torch.atan2(q[..., 1], q[..., 2])

    # Crisp off-road tread lugs around the outer circumference
    lug_wave = torch.clamp(torch.cos(ang * 20.0), -0.35, 1.0)
    lug_mask = torch.clamp((r_yz - (radius - 0.042)) / 0.032, 0.0, 1.0)
    tread_boost = 0.014 * lug_wave * lug_mask

    tire = sd_cylinder_x(q, radius, half_w) - 0.014 - tread_boost
    tire = smax(tire, torch.abs(q[..., 0]) - (half_w + 0.010), 0.014)

    # Deep dark concave 5-spoke alloy rim
    rim_outer = sd_cylinder_x(q, radius * 0.68, half_w + 0.006) - 0.005
    side_sign = 1.0 if cx > 0 else -1.0
    dish_center_x = side_sign * (half_w + 0.018)
    dish = sd_cylinder_x(
        torch.stack([q[..., 0] - dish_center_x, q[..., 1], q[..., 2]], dim=-1),
        radius * 0.59,
        0.044,
    )
    spoke_wave = torch.abs(torch.sin(ang * 2.5))
    spoke_ridge = 0.028 * (1.0 - torch.clamp(spoke_wave * 2.5, 0.0, 1.0))
    hub = sd_cylinder_x(
        torch.stack([q[..., 0] - side_sign * (half_w - 0.004), q[..., 1], q[..., 2]], dim=-1),
        radius * 0.20,
        0.022,
    ) - 0.004

    rim = smax(rim_outer, -(dish - spoke_ridge), 0.008)
    rim = smin(rim, hub, 0.006)

    tire_clean = smax(tire, -(sd_cylinder_x(q, radius * 0.67, half_w + 0.04)), 0.004)
    return tire_clean, rim


def scene_sdf(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate complete tractor SDF -> (distance, material_id)."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]

    # 1. Dark forest-green sculpted angular chassis
    d_body = tractor_body_sdf(p)
    # Matte charcoal-black front fascia, lower sills, and recessed rear side armor
    is_front_fascia = (z > 0.56) & (torch.abs(x) < 0.37) & (y < 0.60)
    is_lower_sill = (y < 0.24) & (z > -0.68) & (z < 0.78)
    is_side_panel = (torch.abs(x) > 0.38) & (z < -0.10) & (z > -0.58) & (y > 0.26) & (y < 0.53)
    mat = torch.ones_like(d_body)
    mat = torch.where(is_front_fascia | is_lower_sill | is_side_panel, torch.full_like(mat, 2.0), mat)

    # Lower front bumper guard
    d_bumper = sd_round_box(
        torch.stack([x, y - 0.165, z - 0.72], dim=-1),
        (0.41, 0.050, 0.085),
        0.018,
    )
    d_min = smin(d_body, d_bumper, 0.015)
    mat = torch.where(d_bumper < d_body + 0.010, torch.full_like(mat, 2.0), mat)

    # Sleek matte charcoal lower rocker rail behind hero front wheel
    d_sill_rail = sd_round_box(
        torch.stack([torch.abs(x) - 0.47, y - 0.24, z + 0.34], dim=-1),
        (0.055, 0.065, 0.28),
        0.016,
    )
    use_rail = d_sill_rail < d_min
    d_min = smin(d_min, d_sill_rail, 0.012)
    mat = torch.where(use_rail, torch.full_like(mat, 2.0), mat)

    # 3. Unified flush blue-black solar panel array on the angled roof crown
    roof_y = 0.706 - 0.090 * (z - 0.05)
    d_solar = sd_round_box(
        torch.stack([x, y - roof_y, z + 0.08], dim=-1),
        (0.285, 0.016, 0.39),
        0.008,
    )
    use_solar = d_solar < d_min
    d_min = torch.minimum(d_min, d_solar)
    mat = torch.where(use_solar, torch.full_like(mat, 3.0), mat)

    # 4. Signature crisp glowing white front LED light strip (proud of the dark front fascia!)
    led_left = sd_capsule(p, (-0.34, 0.455, 0.755), (-0.13, 0.432, 0.802), 0.0175)
    led_mid = sd_capsule(p, (-0.13, 0.432, 0.802), (0.13, 0.432, 0.802), 0.0175)
    led_right = sd_capsule(p, (0.13, 0.432, 0.802), (0.34, 0.455, 0.755), 0.0175)
    d_led = torch.minimum(torch.minimum(led_left, led_mid), led_right)
    use_led = d_led < d_min
    d_min = torch.minimum(d_min, d_led)
    mat = torch.where(use_led, torch.full_like(mat, 4.0), mat)

    # 7. Front CV camera pod centered above the LED strip
    d_cam_housing = sd_round_box(
        torch.stack([x, y - 0.555, z - 0.675], dim=-1),
        (0.058, 0.044, 0.058),
        0.012,
    )
    use_cam_h = d_cam_housing < d_min
    d_min = smin(d_min, d_cam_housing, 0.008)
    mat = torch.where(use_cam_h, torch.full_like(mat, 2.0), mat)

    d_lens = torch.linalg.norm(
        torch.stack([x, y - 0.552, z - 0.738], dim=-1), dim=-1
    ) - 0.025
    use_lens = d_lens < d_min
    d_min = torch.minimum(d_min, d_lens)
    mat = torch.where(use_lens, torch.full_like(mat, 7.0), mat)

    # 8. Compact crimson-red rear safety beacon / E-stop cap on top-rear edge
    d_beacon = sd_round_box(
        torch.stack([x, y - 0.742, z + 0.48], dim=-1),
        (0.082, 0.024, 0.042),
        0.010,
    )
    use_beacon = d_beacon < d_min
    d_min = torch.minimum(d_min, d_beacon)
    mat = torch.where(use_beacon, torch.full_like(mat, 8.0), mat)

    # 5 & 6. Rugged off-road wheels (large hero front wheels + compact tucked rear wheels)
    wheel_specs = [
        (0.495, 0.270, 0.21, 0.270, 0.098),   # front-right hero wheel
        (-0.495, 0.270, 0.21, 0.270, 0.098),  # front-left
        (0.435, 0.195, -0.46, 0.190, 0.072),  # rear-right tucked wheel
        (-0.435, 0.195, -0.46, 0.190, 0.072), # rear-left
    ]
    for cx, cy, cz, rad, hw in wheel_specs:
        d_tire, d_rim = wheel_sdf(p, cx, cy, cz, rad, hw)
        use_tire = d_tire < d_min
        d_min = torch.minimum(d_min, d_tire)
        mat = torch.where(use_tire, torch.full_like(mat, 5.0), mat)

        use_rim = d_rim < d_min
        d_min = torch.minimum(d_min, d_rim)
        mat = torch.where(use_rim, torch.full_like(mat, 6.0), mat)

    return d_min, mat


def estimate_normal(p: torch.Tensor, eps: float = 0.0018) -> torch.Tensor:
    ex = torch.tensor([eps, 0.0, 0.0], device=p.device, dtype=p.dtype)
    ey = torch.tensor([0.0, eps, 0.0], device=p.device, dtype=p.dtype)
    ez = torch.tensor([0.0, 0.0, eps], device=p.device, dtype=p.dtype)
    nx = scene_sdf(p + ex)[0] - scene_sdf(p - ex)[0]
    ny = scene_sdf(p + ey)[0] - scene_sdf(p - ey)[0]
    nz = scene_sdf(p + ez)[0] - scene_sdf(p - ez)[0]
    n = torch.stack([nx, ny, nz], dim=-1)
    return n / (torch.linalg.norm(n, dim=-1, keepdim=True) + 1e-12)


def compute_ao(p: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    ao = torch.zeros(p.shape[:-1], device=p.device, dtype=p.dtype)
    scale = 1.0
    for i in range(1, 6):
        h = 0.025 + 0.055 * i
        d = scene_sdf(p + n * h)[0]
        ao = ao + (h - d) * scale
        scale *= 0.68
    return torch.clamp(1.0 - 1.65 * ao, 0.12, 1.0)


def soft_shadow(ro: torch.Tensor, rd: torch.Tensor, t_min: float = 0.04, t_max: float = 2.6, k: float = 6.0) -> torch.Tensor:
    res = torch.ones(ro.shape[:-1], device=ro.device, dtype=ro.dtype)
    t = torch.full(ro.shape[:-1], t_min, device=ro.device, dtype=ro.dtype)
    for _ in range(28):
        h = scene_sdf(ro + rd * t.unsqueeze(-1))[0]
        res = torch.minimum(res, torch.clamp(k * h / (t + 1e-6), 0.0, 1.0))
        t = t + torch.clamp(h, 0.02, 0.18)
        if torch.all(t > t_max):
            break
    return torch.clamp(res, 0.08, 1.0)


def render_tractor_rgba(render_size: int = 1024, zoom_fov: float = 30.5) -> Image.Image:
    """
    Ray-march the 3D AgroADAS tractor into a crisp RGBA studio image (transparent bg)
    with soft ground contact shadow and LED DRL glow.
    """
    # Camera: heroic low automotive front three-quarter perspective
    cam_pos = torch.tensor([1.95, 1.00, 2.38], device=DEVICE, dtype=torch.float32)
    target = torch.tensor([0.00, 0.38, 0.04], device=DEVICE, dtype=torch.float32)
    world_up = torch.tensor([0.0, 1.0, 0.0], device=DEVICE, dtype=torch.float32)

    forward = target - cam_pos
    forward = forward / torch.linalg.norm(forward)
    right = torch.linalg.cross(forward, world_up)
    right = right / torch.linalg.norm(right)
    up = torch.linalg.cross(right, forward)

    # Pixel grid [-1, 1]
    coords = torch.linspace(-1.0, 1.0, render_size, device=DEVICE, dtype=torch.float32)
    yy, xx = torch.meshgrid(-coords, coords, indexing="ij")
    tan_half = math.tan(math.radians(zoom_fov * 0.5))

    # Process in horizontal chunks to keep GPU VRAM modest even at 2048x2048
    out_rgba = np.zeros((render_size, render_size, 4), dtype=np.float32)
    chunk_rows = 128

    # Studio lights
    key_dir = torch.tensor([0.55, 0.78, 0.30], device=DEVICE)
    key_dir = key_dir / torch.linalg.norm(key_dir)
    fill_dir = torch.tensor([-0.68, 0.42, 0.60], device=DEVICE)
    fill_dir = fill_dir / torch.linalg.norm(fill_dir)
    rim_dir = torch.tensor([-0.30, 0.55, -0.78], device=DEVICE)
    rim_dir = rim_dir / torch.linalg.norm(rim_dir)

    for r0 in range(0, render_size, chunk_rows):
        r1 = min(render_size, r0 + chunk_rows)
        cx = xx[r0:r1]
        cy = yy[r0:r1]
        rd = (
            forward.view(1, 1, 3)
            + right.view(1, 1, 3) * (cx * tan_half).unsqueeze(-1)
            + up.view(1, 1, 3) * (cy * tan_half).unsqueeze(-1)
        )
        rd = rd / torch.linalg.norm(rd, dim=-1, keepdim=True)
        ro = cam_pos.view(1, 1, 3).expand_as(rd)

        t = torch.zeros((r1 - r0, render_size), device=DEVICE, dtype=torch.float32)
        hit = torch.zeros_like(t, dtype=torch.bool)
        min_led_dist = torch.full_like(t, 1e3)

        # Ray-march against tractor SDF
        for _ in range(96):
            p = ro + rd * t.unsqueeze(-1)
            d, _ = scene_sdf(p)

            # Track closest pass to LED bar for crisp studio bloom
            led_l = sd_capsule(p, (-0.34, 0.455, 0.755), (-0.13, 0.432, 0.802), 0.0175)
            led_m = sd_capsule(p, (-0.13, 0.432, 0.802), (0.13, 0.432, 0.802), 0.0175)
            led_r = sd_capsule(p, (0.13, 0.432, 0.802), (0.34, 0.455, 0.755), 0.0175)
            d_led_now = torch.minimum(torch.minimum(led_l, led_m), led_r)
            min_led_dist = torch.minimum(min_led_dist, torch.where(hit, min_led_dist, d_led_now))

            newly_hit = (~hit) & (d < 0.0012)
            hit = hit | newly_hit
            step = torch.where(hit, torch.zeros_like(d), torch.clamp(d * 0.85, 0.0015, 0.35))
            t = t + step
            if torch.all(hit | (t > 6.5)):
                break

        p_hit = ro + rd * t.unsqueeze(-1)
        _, mat = scene_sdf(p_hit)
        n = estimate_normal(p_hit)
        v = -rd

        # Physically-calibrated linear-space albedos (produce rich dark forest-green & charcoal after sRGB gamma!)
        albedo = torch.zeros_like(p_hit)
        rough = torch.full_like(t, 0.38)
        metal = torch.full_like(t, 0.18)
        emissive = torch.zeros_like(p_hit)

        # 1: Rich dark forest-green satin automotive armor (sRGB ~ #223B29)
        m1 = mat == 1.0
        albedo = torch.where(m1.unsqueeze(-1), torch.tensor([0.017, 0.045, 0.023], device=DEVICE), albedo)
        rough = torch.where(m1, torch.full_like(rough, 0.24), rough)
        metal = torch.where(m1, torch.full_like(metal, 0.30), metal)

        # 2: Deep matte charcoal-black front fascia & sills (sRGB ~ #171B1F)
        m2 = mat == 2.0
        grille_mask = (p_hit[..., 2] > 0.68) & (p_hit[..., 1] < 0.39) & (p_hit[..., 1] > 0.20) & (torch.abs(p_hit[..., 0]) < 0.30)
        rib = 0.004 * torch.sin(p_hit[..., 1] * 155.0) * grille_mask.float()
        c2 = torch.tensor([0.011, 0.014, 0.017], device=DEVICE) + rib.unsqueeze(-1)
        albedo = torch.where(m2.unsqueeze(-1), torch.clamp(c2, 0.006, 0.025), albedo)
        rough = torch.where(m2, torch.full_like(rough, 0.52), rough)
        metal = torch.where(m2, torch.full_like(metal, 0.15), metal)

        # 3: Deep photovoltaic blue-black solar panel array with crisp silver-blue cell grid
        m3 = mat == 3.0
        gx = torch.abs(torch.sin(p_hit[..., 0] * 34.0))
        gz = torch.abs(torch.sin(p_hit[..., 2] * 26.0))
        grid_line = ((gx < 0.065) | (gz < 0.055)).float()
        solar_col = (
            torch.tensor([0.008, 0.020, 0.052], device=DEVICE) * (1.0 - 0.65 * grid_line).unsqueeze(-1)
            + torch.tensor([0.13, 0.19, 0.27], device=DEVICE) * (0.65 * grid_line).unsqueeze(-1)
        )
        albedo = torch.where(m3.unsqueeze(-1), solar_col, albedo)
        rough = torch.where(m3, torch.full_like(rough, 0.12), rough)
        metal = torch.where(m3, torch.full_like(metal, 0.50), metal)

        # 4: Emissive crisp white front LED light strip (signature glowing automotive DRL)
        m4 = mat == 4.0
        albedo = torch.where(m4.unsqueeze(-1), torch.tensor([1.0, 1.0, 1.0], device=DEVICE), albedo)
        emissive = torch.where(m4.unsqueeze(-1), torch.tensor([2.6, 2.85, 3.0], device=DEVICE), emissive)
        rough = torch.where(m4, torch.full_like(rough, 0.08), rough)

        # 5: Deep dark rugged rubber tires
        m5 = mat == 5.0
        albedo = torch.where(m5.unsqueeze(-1), torch.tensor([0.009, 0.010, 0.011], device=DEVICE), albedo)
        rough = torch.where(m5, torch.full_like(rough, 0.74), rough)
        metal = torch.where(m5, torch.full_like(metal, 0.05), metal)

        # 6: Dark stealth gunmetal alloy wheel rim
        m6 = mat == 6.0
        albedo = torch.where(m6.unsqueeze(-1), torch.tensor([0.022, 0.026, 0.030], device=DEVICE), albedo)
        rough = torch.where(m6, torch.full_like(rough, 0.26), rough)
        metal = torch.where(m6, torch.full_like(metal, 0.70), metal)

        # 7: Front CV camera optical glass lens (subtle cyan-emerald optical reflection)
        m7 = mat == 7.0
        albedo = torch.where(m7.unsqueeze(-1), torch.tensor([0.01, 0.06, 0.08], device=DEVICE), albedo)
        emissive = torch.where(m7.unsqueeze(-1), torch.tensor([0.03, 0.14, 0.17], device=DEVICE), emissive)
        rough = torch.where(m7, torch.full_like(rough, 0.06), rough)
        metal = torch.where(m7, torch.full_like(metal, 0.85), metal)

        # 8: Subtle crimson-red rear safety beacon / E-stop
        m8 = mat == 8.0
        albedo = torch.where(m8.unsqueeze(-1), torch.tensor([0.45, 0.025, 0.02], device=DEVICE), albedo)
        emissive = torch.where(m8.unsqueeze(-1), torch.tensor([0.35, 0.02, 0.015], device=DEVICE), emissive)
        rough = torch.where(m8, torch.full_like(rough, 0.20), rough)

        # Ambient occlusion & soft shadow from key light
        ao = torch.where(hit, compute_ao(p_hit, n), torch.ones_like(t))
        sh = torch.where(hit, soft_shadow(p_hit + n * 0.015, key_dir), torch.ones_like(t))

        def blinn_spec(l_dir: torch.Tensor, r_val: torch.Tensor) -> torch.Tensor:
            h_vec = l_dir.view(1, 1, 3) + v
            h_vec = h_vec / (torch.linalg.norm(h_vec, dim=-1, keepdim=True) + 1e-12)
            ndh = torch.clamp(torch.sum(n * h_vec, dim=-1), 0.0, 1.0)
            exp = torch.clamp(2.0 / (r_val ** 2 + 1e-4) - 2.0, 4.0, 180.0)
            return torch.pow(ndh, exp) * (0.25 + 0.75 * (1.0 - r_val))

        # Studio 3-point lighting + Fresnel studio softbox reflection
        nd_key = torch.clamp(torch.sum(n * key_dir.view(1, 1, 3), dim=-1), 0.0, 1.0)
        nd_fill = torch.clamp(torch.sum(n * fill_dir.view(1, 1, 3), dim=-1), 0.0, 1.0)
        nd_rim = torch.clamp(torch.sum(n * rim_dir.view(1, 1, 3), dim=-1), 0.0, 1.0)
        ndv = torch.clamp(torch.sum(n * v, dim=-1), 0.0, 1.0)
        fresnel = torch.pow(1.0 - ndv, 4.0)

        spec_col = (1.0 - metal).unsqueeze(-1) * 0.16 + metal.unsqueeze(-1) * albedo
        # Studio overhead softbox reflection along reflection vector
        refl = 2.0 * ndv.unsqueeze(-1) * n - v
        softbox = torch.clamp((refl[..., 1] - 0.35) * 2.2, 0.0, 1.0) * (1.0 - rough)

        color = (
            albedo * (0.30 * ao.unsqueeze(-1)) * torch.tensor([0.85, 0.98, 0.94], device=DEVICE)
            + albedo * (nd_key * sh).unsqueeze(-1) * torch.tensor([1.55, 1.52, 1.46], device=DEVICE)
            + albedo * (nd_fill * ao).unsqueeze(-1) * torch.tensor([0.48, 0.60, 0.62], device=DEVICE)
            + albedo * (nd_rim * ao).unsqueeze(-1) * torch.tensor([0.38, 0.85, 0.62], device=DEVICE)
            + spec_col * (blinn_spec(key_dir, rough) * sh * 1.45).unsqueeze(-1) * torch.tensor([1.0, 0.99, 0.96], device=DEVICE)
            + spec_col * (blinn_spec(fill_dir, rough) * 0.45).unsqueeze(-1) * torch.tensor([0.85, 0.95, 1.0], device=DEVICE)
            + spec_col * (softbox * 0.55 + fresnel * (1.0 - rough) * 0.48).unsqueeze(-1) * torch.tensor([0.75, 0.96, 0.86], device=DEVICE)
            + emissive
        )

        # Ground contact shadow on y=0.0 plane for non-hit rays (gives grounded automotive studio look)
        t_ground = -ro[..., 1] / torch.where(rd[..., 1] < -1e-4, rd[..., 1], torch.full_like(rd[..., 1], -1e-4))
        valid_g = (~hit) & (rd[..., 1] < -1e-4) & (t_ground > 0.0) & (t_ground < 6.0)
        pg = ro + rd * t_ground.unsqueeze(-1)
        # Soft elliptical contact shadow under chassis & wheels
        g_ell = torch.sqrt((pg[..., 0] / 0.72) ** 2 + ((pg[..., 2] + 0.02) / 0.96) ** 2 + 1e-12)
        shadow_alpha = torch.where(
            valid_g,
            torch.clamp((1.18 - g_ell) * 0.72, 0.0, 0.68),
            torch.zeros_like(t),
        )

        # Subtle cool-white emissive bloom around the front LED light strip
        glow = torch.exp(-min_led_dist * 17.0) * 0.62
        glow_col = torch.tensor([0.85, 0.96, 1.0], device=DEVICE) * glow.unsqueeze(-1)

        # Tone-map (ACES-like curve) & sRGB gamma
        lit = torch.where(hit.unsqueeze(-1), color + glow_col * 0.35, glow_col)
        lit = (lit * (2.51 * lit + 0.03)) / (lit * (2.43 * lit + 0.59) + 0.14)
        lit = torch.clamp(lit, 0.0, 1.0)
        srgb = torch.pow(lit, 1.0 / 2.2)

        # Alpha channel: 1.0 on tractor, soft contact shadow + subtle LED bloom outside
        alpha = torch.where(
            hit,
            torch.ones_like(t),
            torch.clamp(torch.maximum(shadow_alpha, glow * 0.55), 0.0, 1.0),
        )
        # For pure shadow pixels (no glow), keep RGB near black so compositing darkens cleanly
        rgb_final = torch.where(
            hit.unsqueeze(-1),
            srgb,
            torch.where((glow > 0.04).unsqueeze(-1), srgb, torch.zeros_like(srgb)),
        )

        out_rgba[r0:r1, :, :3] = rgb_final.detach().cpu().numpy()
        out_rgba[r0:r1, :, 3] = alpha.detach().cpu().numpy()

    img = Image.fromarray(np.clip(out_rgba * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGBA")
    return img


def generate_background(size: int = 1024) -> Image.Image:
    """Deep charcoal automotive studio background with subtle forest-green rim glow."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size - 1)
    cx, cy = 0.50, 0.47
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)

    # Deep charcoal vignette (#090F14 edges -> #16232B center)
    radial = np.clip(1.0 - dist * 1.38, 0.0, 1.0) ** 1.45
    # Subtle studio floor emerald-green ambient glow below center
    floor_glow = np.exp(-(((xx - 0.50) / 0.42) ** 2 + ((yy - 0.63) / 0.24) ** 2))
    # Subtle top-right cool softbox sheen
    top_glow = np.exp(-(((xx - 0.64) / 0.40) ** 2 + ((yy - 0.26) / 0.30) ** 2))

    r = 0.042 + 0.052 * radial + 0.020 * floor_glow + 0.025 * top_glow
    g = 0.060 + 0.088 * radial + 0.095 * floor_glow + 0.042 * top_glow
    b = 0.075 + 0.095 * radial + 0.062 * floor_glow + 0.048 * top_glow

    rgb = np.stack([r, g, b], axis=-1)
    rgb = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB").convert("RGBA")


def build_adaptive_foreground(raw_tractor: Image.Image, target_size: int = 1024) -> Image.Image:
    """
    Crop to tractor bounding box and place cleanly centered inside Android's
    108dp adaptive-icon canvas (~62% safe-zone occupancy so circles/squircles never clip).
    """
    bbox = raw_tractor.getbbox()
    cropped = raw_tractor.crop(bbox) if bbox else raw_tractor
    cw, ch = cropped.size
    # Safe zone is 66/108 = 61.1%; use 63% width so silhouette is bold yet unclipped
    max_dim = int(target_size * 0.635)
    scale = min(max_dim / cw, max_dim / ch)
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    resized = cropped.resize((nw, nh), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0))
    ox = (target_size - nw) // 2
    oy = (target_size - nh) // 2 + int(target_size * 0.015)
    canvas.alpha_composite(resized, (ox, oy))
    return canvas


def build_square_icon(bg: Image.Image, raw_tractor: Image.Image, target_size: int = 1024) -> Image.Image:
    """Primary square app icon (Play Store / legacy launcher) with bold 76% framing."""
    bbox = raw_tractor.getbbox()
    cropped = raw_tractor.crop(bbox) if bbox else raw_tractor
    cw, ch = cropped.size
    max_dim = int(target_size * 0.78)
    scale = min(max_dim / cw, max_dim / ch)
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    resized = cropped.resize((nw, nh), Image.Resampling.LANCZOS)

    canvas = bg.resize((target_size, target_size), Image.Resampling.LANCZOS).copy()
    ox = (target_size - nw) // 2
    oy = (target_size - nh) // 2 + int(target_size * 0.02)
    canvas.alpha_composite(resized, (ox, oy))
    return canvas


def build_round_icon(square_icon: Image.Image) -> Image.Image:
    size = square_icon.size[0]
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    draw.ellipse((0, 0, size - 1, size - 1), fill=255)
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(square_icon, (0, 0), mask)
    return out


def build_monochrome_preview(fg_1024: Image.Image) -> Image.Image:
    """Clean white-on-transparent monochrome silhouette derived from the adaptive foreground."""
    arr = np.array(fg_1024)
    alpha = arr[..., 3]
    # Keep solid tractor body (exclude faint contact shadow alpha < 175)
    body_mask = (alpha > 180).astype(np.uint8) * 255
    mask_img = Image.fromarray(body_mask, mode="L").filter(ImageFilter.GaussianBlur(radius=1.5))
    mask_arr = (np.array(mask_img) > 128).astype(np.uint8) * 255
    # Punch out a crisp bright-LED cutout & subtle solar-panel separator lines so the silhouette reads cleanly
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    led_cutout = (lum > 215) & (alpha > 200)
    mask_arr[led_cutout] = 0

    mono = np.zeros_like(arr)
    mono[..., :3] = 255
    mono[..., 3] = mask_arr
    return Image.fromarray(mono, mode="RGBA")


def write_android_xml_resources(res_dir: Path) -> None:
    """Write Android adaptive icon XMLs (API 26+) and monochrome themed vector drawable."""
    anydpi = res_dir / "mipmap-anydpi-v26"
    drawable = res_dir / "drawable"
    anydpi.mkdir(parents=True, exist_ok=True)
    drawable.mkdir(parents=True, exist_ok=True)

    adaptive_xml = """<?xml version="1.0" encoding="utf-8"?>
<adaptive-icon xmlns:android="http://schemas.android.com/apk/res/android">
    <background android:drawable="@drawable/ic_launcher_background" />
    <foreground android:drawable="@mipmap/ic_launcher_foreground" />
    <monochrome android:drawable="@drawable/ic_launcher_monochrome" />
</adaptive-icon>
"""
    (anydpi / "ic_launcher.xml").write_text(adaptive_xml, encoding="utf-8")
    (anydpi / "ic_launcher_round.xml").write_text(adaptive_xml, encoding="utf-8")

    # Deep charcoal radial studio gradient with subtle emerald floor accent
    bg_xml = """<?xml version="1.0" encoding="utf-8"?>
<vector xmlns:android="http://schemas.android.com/apk/res/android"
    xmlns:aapt="http://schemas.android.com/aapt"
    android:width="108dp"
    android:height="108dp"
    android:viewportWidth="108"
    android:viewportHeight="108">
    <path android:pathData="M0,0h108v108h-108z">
        <aapt:attr name="android:fillColor">
            <gradient
                android:centerX="54"
                android:centerY="51"
                android:gradientRadius="76"
                android:type="radial">
                <item android:color="#FF1A2D2B" android:offset="0.0" />
                <item android:color="#FF111C22" android:offset="0.58" />
                <item android:color="#FF090E13" android:offset="1.0" />
            </gradient>
        </aapt:attr>
    </path>
    <path android:pathData="M18,70 C36,58 72,58 90,70 C76,84 32,84 18,70 Z">
        <aapt:attr name="android:fillColor">
            <gradient
                android:centerX="54"
                android:centerY="70"
                android:gradientRadius="36"
                android:type="radial">
                <item android:color="#442E6E4E" android:offset="0.0" />
                <item android:color="#001A2D2B" android:offset="1.0" />
            </gradient>
        </aapt:attr>
    </path>
</vector>
"""
    (drawable / "ic_launcher_background.xml").write_text(bg_xml, encoding="utf-8")

    # Simplified, bold monochrome vector silhouette for Android 13+ themed icons
    # Designed strictly inside the 108dp safe zone (x: 24..84, y: 28..78)
    mono_xml = """<?xml version="1.0" encoding="utf-8"?>
<vector xmlns:android="http://schemas.android.com/apk/res/android"
    android:width="108dp"
    android:height="108dp"
    android:viewportWidth="108"
    android:viewportHeight="108">
    <!-- Angular tractor body silhouette (front three-quarter) -->
    <path
        android:fillColor="#FFFFFFFF"
        android:fillType="evenOdd"
        android:pathData="M31,45 L42,35 L67,33 L77,42 L80,55 L76,65 L69,66 A10,11 0 0,0 50,67 L31,64 L27,54 Z M31,49 L41,51 L51,51 L55,48.5 L55,51.5 L51,54 L41,54 L31,52 Z M44,37.5 L64,36 L69,40.5 L49,42 Z" />
    <!-- Hero front rugged wheel -->
    <path
        android:fillColor="#FFFFFFFF"
        android:fillType="evenOdd"
        android:pathData="M59,54 A9.5,11.5 0 1,0 59.01,54 Z M59,59.5 A4.5,5.5 0 1,1 58.99,59.5 Z" />
    <!-- Rear wheel -->
    <path
        android:fillColor="#FFFFFFFF"
        android:pathData="M75,57 A5.5,7 0 1,0 75.01,57 Z" />
    <!-- Subtle rear safety beacon -->
    <path
        android:fillColor="#FFFFFFFF"
        android:pathData="M61,30 L68,29.5 L69,32 L61,32.5 Z" />
</vector>
"""
    (drawable / "ic_launcher_monochrome.xml").write_text(mono_xml, encoding="utf-8")


def write_mipmap_densities(
    res_dir: Path,
    square_1024: Image.Image,
    round_1024: Image.Image,
    fg_1024: Image.Image,
) -> None:
    legacy_sizes = {
        "mipmap-mdpi": 48,
        "mipmap-hdpi": 72,
        "mipmap-xhdpi": 96,
        "mipmap-xxhdpi": 144,
        "mipmap-xxxhdpi": 192,
    }
    fg_sizes = {
        "mipmap-mdpi": 108,
        "mipmap-hdpi": 162,
        "mipmap-xhdpi": 216,
        "mipmap-xxhdpi": 324,
        "mipmap-xxxhdpi": 432,
    }
    for bucket, sz in legacy_sizes.items():
        d = res_dir / bucket
        d.mkdir(parents=True, exist_ok=True)
        square_1024.resize((sz, sz), Image.Resampling.LANCZOS).save(d / "ic_launcher.png", optimize=True)
        round_1024.resize((sz, sz), Image.Resampling.LANCZOS).save(d / "ic_launcher_round.png", optimize=True)
        fg_sz = fg_sizes[bucket]
        fg_1024.resize((fg_sz, fg_sz), Image.Resampling.LANCZOS).save(d / "ic_launcher_foreground.png", optimize=True)


def save_preview_sheet(
    out_path: Path,
    square_1024: Image.Image,
    fg_1024: Image.Image,
    bg_1024: Image.Image,
    mono_1024: Image.Image,
) -> None:
    """Create a visual review contact sheet (square, circle, rounded-square, 48x48, mono)."""
    sheet = Image.new("RGB", (1200, 620), (22, 26, 30))
    draw = ImageDraw.Draw(sheet)

    # Composite adaptive icon (bg + fg)
    adaptive = bg_1024.copy()
    adaptive.alpha_composite(fg_1024)

    # 1. Primary square (360x360)
    sq_p = square_1024.resize((360, 360), Image.Resampling.LANCZOS).convert("RGB")
    sheet.paste(sq_p, (30, 50))
    draw.text((30, 22), "Primary Square (1024px)", fill=(220, 230, 235))

    # 2. Adaptive Circle mask (220x220)
    circ = adaptive.resize((220, 220), Image.Resampling.LANCZOS)
    cmask = Image.new("L", (220, 220), 0)
    ImageDraw.Draw(cmask).ellipse((0, 0, 219, 219), fill=255)
    sheet.paste(circ.convert("RGB"), (430, 50), cmask)
    draw.text((430, 22), "Adaptive Circle Mask", fill=(220, 230, 235))

    # 3. Adaptive Rounded-Square mask (220x220)
    rsq = adaptive.resize((220, 220), Image.Resampling.LANCZOS)
    rmask = Image.new("L", (220, 220), 0)
    ImageDraw.Draw(rmask).rounded_rectangle((0, 0, 219, 219), radius=52, fill=255)
    sheet.paste(rsq.convert("RGB"), (685, 50), rmask)
    draw.text((685, 22), "Adaptive Rounded-Square", fill=(220, 230, 235))

    # 4. Monochrome themed preview (220x220 on Material You sage tint)
    mono_tile = Image.new("RGBA", (220, 220), (42, 62, 52, 255))
    mono_icon = mono_1024.resize((220, 220), Image.Resampling.LANCZOS)
    mono_tile.alpha_composite(mono_icon)
    sheet.paste(mono_tile.convert("RGB"), (940, 50), cmask)
    draw.text((940, 22), "Monochrome Themed", fill=(220, 230, 235))

    # 5. Isolated adaptive foreground on checkerboard (220x220)
    checker = Image.new("RGB", (220, 220), (45, 50, 56))
    cd = ImageDraw.Draw(checker)
    for y in range(0, 220, 20):
        for x in range(0, 220, 20):
            if ((x // 20) + (y // 20)) % 2 == 0:
                cd.rectangle((x, y, x + 19, y + 19), fill=(62, 68, 76))
    fg_p = fg_1024.resize((220, 220), Image.Resampling.LANCZOS)
    checker.paste(fg_p.convert("RGB"), (0, 0), fg_p.split()[3])
    sheet.paste(checker, (430, 340))
    draw.text((430, 312), "Adaptive Foreground (66% Safe)", fill=(220, 230, 235))

    # 6. 48x48 legibility test (actual size + 3x nearest upscale)
    icon_48 = square_1024.resize((48, 48), Image.Resampling.LANCZOS).convert("RGB")
    sheet.paste(icon_48, (685, 350))
    sheet.paste(icon_48.resize((144, 144), Image.Resampling.NEAREST), (760, 350))
    draw.text((685, 312), "48x48 Actual & 3x Zoom", fill=(220, 230, 235))

    # 7. Background swatch
    bg_p = bg_1024.resize((220, 220), Image.Resampling.LANCZOS).convert("RGB")
    sheet.paste(bg_p, (940, 340))
    draw.text((940, 312), "Adaptive Background", fill=(220, 230, 235))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate AgroADAS Android launcher icon assets.")
    parser.add_argument("--render-size", type=int, default=1536, help="Supersampled internal render resolution.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--preview", type=Path, default=None, help="Optional contact-sheet preview PNG.")
    args = parser.parse_args()

    print(f"Rendering AgroADAS 3D tractor icon on {DEVICE} at {args.render_size}x{args.render_size}...")
    raw_tractor = render_tractor_rgba(render_size=args.render_size)
    bg_1024 = generate_background(1024)
    fg_1024 = build_adaptive_foreground(raw_tractor, 1024)
    square_1024 = build_square_icon(bg_1024, raw_tractor, 1024)
    round_1024 = build_round_icon(square_1024)
    mono_1024 = build_monochrome_preview(fg_1024)

    branding_dir = args.repo_root / "android" / "branding"
    branding_dir.mkdir(parents=True, exist_ok=True)
    square_1024.save(branding_dir / "agroadas_icon_1024.png", optimize=True)
    fg_1024.save(branding_dir / "agroadas_icon_foreground_1024.png", optimize=True)
    bg_1024.save(branding_dir / "agroadas_icon_background_1024.png", optimize=True)
    mono_1024.save(branding_dir / "agroadas_icon_monochrome_1024.png", optimize=True)

    res_dir = args.repo_root / "android" / "app" / "src" / "main" / "res"
    write_android_xml_resources(res_dir)
    write_mipmap_densities(res_dir, square_1024, round_1024, fg_1024)

    if args.preview is not None:
        save_preview_sheet(args.preview, square_1024, fg_1024, bg_1024, mono_1024)
        print(f"Saved preview sheet: {args.preview}")

    print(f"Generated high-res branding assets in {branding_dir} and Android launcher resources in {res_dir}")


if __name__ == "__main__":
    main()
