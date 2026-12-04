#!/usr/bin/env python3
"""Procedural generator for the AgroADAS autonomous garden tractor glTF 2.0 (.glb) 3D asset.

Visual direction inspired by the compact angular dark-green & charcoal electric garden
tractor concept:
  - Beveled dark forest-green bodywork & sculpted wheel arches
  - Charcoal lower chassis, front grille, and side armor sills
  - Flush roof solar panel with frame
  - Signature angular white front LED light bar & recessed vision camera pod
  - Red roof safety/E-STOP beacon and rear tail strip
  - Wide rugged front & rear wheels with tread lugs and metallic hubs
  - Modular rear hitch and rotary disc cultivator attachment

Outputs a self-contained, standards-compliant binary glTF 2.0 (.glb) file with
POSITION, NORMAL, and uint16 INDICES per material primitive.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


class MeshBuilder:
    """Accumulates triangle meshes grouped by material name."""

    def __init__(self) -> None:
        self.primitives: Dict[str, Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]] = {}

    def _bucket(self, mat: str) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        if mat not in self.primitives:
            self.primitives[mat] = ([], [], [])
        return self.primitives[mat]

    def add_triangles(self, mat: str, verts: np.ndarray, normals: np.ndarray, indices: np.ndarray) -> None:
        pos_list, nrm_list, idx_list = self._bucket(mat)
        offset = sum(len(v) for v in pos_list)
        pos_list.append(verts.astype(np.float32))
        nrm_list.append(normals.astype(np.float32))
        idx_list.append((indices.astype(np.uint32) + offset))

    def add_quad(self, mat: str, p0, p1, p2, p3) -> None:
        """Add a flat-shaded CCW quad (p0, p1, p2, p3)."""
        pts = np.array([p0, p1, p2, p3], dtype=np.float32)
        e1 = pts[1] - pts[0]
        e2 = pts[2] - pts[0]
        n = np.cross(e1, e2)
        norm = np.linalg.norm(n)
        if norm < 1e-8:
            return
        n = n / norm
        normals = np.tile(n, (4, 1))
        indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
        self.add_triangles(mat, pts, normals, indices)

    def add_box(self, mat: str, center: Tuple[float, float, float], size: Tuple[float, float, float]) -> None:
        cx, cy, cz = center
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        x0, x1 = cx - hx, cx + hx
        y0, y1 = cy - hy, cy + hy
        z0, z1 = cz - hz, cz + hz
        # +Z front
        self.add_quad(mat, (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))
        # -Z back
        self.add_quad(mat, (x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0))
        # +X right
        self.add_quad(mat, (x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1))
        # -X left
        self.add_quad(mat, (x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0))
        # +Y top
        self.add_quad(mat, (x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0))
        # -Y bottom
        self.add_quad(mat, (x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1))

    def add_tapered_prism(
        self,
        mat: str,
        x_half_bottom: float,
        x_half_top: float,
        profile_yz: List[Tuple[float, float]],
    ) -> None:
        """Extrude a closed 2D (y, z) polygon along X with optional top-to-bottom X taper."""
        n = len(profile_yz)
        if n < 3:
            return
        y_min = min(p[0] for p in profile_yz)
        y_max = max(p[0] for p in profile_yz)
        y_span = max(y_max - y_min, 1e-5)

        def x_at(y: float) -> float:
            t = (y - y_min) / y_span
            return x_half_bottom + t * (x_half_top - x_half_bottom)

        # Ensure CCW in (z, y) plane so outward normals point away from body
        right_pts = [(x_at(y), y, z) for (y, z) in profile_yz]
        left_pts = [(-x_at(y), y, z) for (y, z) in profile_yz]

        # Side walls around perimeter
        for i in range(n):
            j = (i + 1) % n
            self.add_quad(mat, right_pts[i], right_pts[j], left_pts[j], left_pts[i])

        # Cap +X and -X using fan from centroid
        cy = sum(p[0] for p in profile_yz) / n
        cz = sum(p[1] for p in profile_yz) / n
        cx_r = x_at(cy)
        cx_l = -cx_r
        r_center = np.array([cx_r, cy, cz], dtype=np.float32)
        l_center = np.array([cx_l, cy, cz], dtype=np.float32)
        for i in range(n):
            j = (i + 1) % n
            # +X cap
            p0, p1, p2 = r_center, np.array(right_pts[j], dtype=np.float32), np.array(right_pts[i], dtype=np.float32)
            normal = np.cross(p1 - p0, p2 - p0)
            nl = np.linalg.norm(normal)
            if nl > 1e-8:
                normal /= nl
                self.add_triangles(mat, np.stack([p0, p1, p2]), np.tile(normal, (3, 1)), np.array([0, 1, 2]))
            # -X cap
            q0, q1, q2 = l_center, np.array(left_pts[i], dtype=np.float32), np.array(left_pts[j], dtype=np.float32)
            normal = np.cross(q1 - q0, q2 - q0)
            nl = np.linalg.norm(normal)
            if nl > 1e-8:
                normal /= nl
                self.add_triangles(mat, np.stack([q0, q1, q2]), np.tile(normal, (3, 1)), np.array([0, 1, 2]))

    def add_cylinder_x(
        self,
        mat: str,
        center: Tuple[float, float, float],
        radius: float,
        width: float,
        segments: int = 24,
    ) -> None:
        """Add a cylinder aligned along the X axis (ideal for wheels and cultivator discs)."""
        cx, cy, cz = center
        x0 = cx - width * 0.5
        x1 = cx + width * 0.5

        # Side barrel (smooth normals)
        verts = []
        norms = []
        idxs = []
        for i in range(segments):
            ang = 2.0 * math.pi * i / segments
            ny = math.cos(ang)
            nz = math.sin(ang)
            py = cy + radius * ny
            pz = cz + radius * nz
            verts.append((x0, py, pz))
            norms.append((0.0, ny, nz))
            verts.append((x1, py, pz))
            norms.append((0.0, ny, nz))
        for i in range(segments):
            j = (i + 1) % segments
            a0, a1 = 2 * i, 2 * i + 1
            b0, b1 = 2 * j, 2 * j + 1
            idxs.extend([a0, b0, b1, a0, b1, a1])
        self.add_triangles(
            mat,
            np.array(verts, dtype=np.float32),
            np.array(norms, dtype=np.float32),
            np.array(idxs, dtype=np.uint32),
        )

        # Caps (+X and -X)
        for cap_x, nx, flip in [(x1, 1.0, False), (x0, -1.0, True)]:
            c_verts = [(cap_x, cy, cz)]
            c_norms = [(nx, 0.0, 0.0)]
            c_idxs = []
            for i in range(segments):
                ang = 2.0 * math.pi * i / segments
                c_verts.append((cap_x, cy + radius * math.cos(ang), cz + radius * math.sin(ang)))
                c_norms.append((nx, 0.0, 0.0))
            for i in range(segments):
                j = (i + 1) % segments
                if flip:
                    c_idxs.extend([0, j + 1, i + 1])
                else:
                    c_idxs.extend([0, i + 1, j + 1])
            self.add_triangles(
                mat,
                np.array(c_verts, dtype=np.float32),
                np.array(c_norms, dtype=np.float32),
                np.array(c_idxs, dtype=np.uint32),
            )

    def add_wheel_with_treads(
        self,
        center: Tuple[float, float, float],
        radius: float,
        width: float,
        lugs: int = 16,
    ) -> None:
        cx, cy, cz = center
        self.add_cylinder_x("tire_rubber", center, radius * 0.96, width, segments=24)
        # Metallic inner rim / hub protruding slightly on outer face
        hub_dir = 1.0 if cx >= 0 else -1.0
        self.add_cylinder_x(
            "wheel_hub",
            (cx + hub_dir * 0.012, cy, cz),
            radius * 0.58,
            width * 0.94,
            segments=18,
        )
        # Center axle cap
        self.add_cylinder_x(
            "chassis_charcoal",
            (cx + hub_dir * 0.02, cy, cz),
            radius * 0.22,
            width * 0.98,
            segments=12,
        )
        # Rugged agricultural tire tread lugs around circumference
        lug_h = radius * 0.075
        lug_len = (2.0 * math.pi * radius / lugs) * 0.42
        for i in range(lugs):
            ang = 2.0 * math.pi * i / lugs
            ny = math.cos(ang)
            nz = math.sin(ang)
            ty = -nz
            tz = ny
            r_in = radius * 0.93
            r_out = radius * 0.93 + lug_h
            half_l = lug_len * 0.5
            x0 = cx - width * 0.46
            x1 = cx + width * 0.46

            def pt(x: float, r: float, t_off: float) -> Tuple[float, float, float]:
                return (x, cy + r * ny + t_off * ty, cz + r * nz + t_off * tz)

            # Top outer lug face
            self.add_quad(
                "tire_rubber",
                pt(x0, r_out, -half_l),
                pt(x1, r_out, -half_l),
                pt(x1, r_out, half_l),
                pt(x0, r_out, half_l),
            )
            # Leading & trailing lug walls
            self.add_quad(
                "tire_rubber",
                pt(x0, r_in, half_l),
                pt(x1, r_in, half_l),
                pt(x1, r_out, half_l),
                pt(x0, r_out, half_l),
            )
            self.add_quad(
                "tire_rubber",
                pt(x0, r_out, -half_l),
                pt(x1, r_out, -half_l),
                pt(x1, r_in, -half_l),
                pt(x0, r_in, -half_l),
            )


def build_agroadas_tractor() -> Tuple[MeshBuilder, Dict[str, dict]]:
    """Construct the complete AgroADAS autonomous electric garden tractor mesh."""
    mb = MeshBuilder()

    # Materials inspired by the dark-green & charcoal concept (AgroADAS branding)
    materials: Dict[str, dict] = {
        "body_green": {
            "name": "body_green",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.17, 0.30, 0.22, 1.0],
                "metallicFactor": 0.12,
                "roughnessFactor": 0.45,
            },
        },
        "chassis_charcoal": {
            "name": "chassis_charcoal",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.13, 0.15, 0.17, 1.0],
                "metallicFactor": 0.18,
                "roughnessFactor": 0.62,
            },
        },
        "solar_panel": {
            "name": "solar_panel",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.10, 0.20, 0.34, 1.0],
                "metallicFactor": 0.35,
                "roughnessFactor": 0.22,
            },
        },
        "solar_trim": {
            "name": "solar_trim",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.48, 0.54, 0.58, 1.0],
                "metallicFactor": 0.65,
                "roughnessFactor": 0.30,
            },
        },
        "led_white": {
            "name": "led_white",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.95, 0.99, 1.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.10,
            },
            "emissiveFactor": [0.85, 0.95, 1.0],
        },
        "beacon_red": {
            "name": "beacon_red",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.85, 0.16, 0.16, 1.0],
                "metallicFactor": 0.05,
                "roughnessFactor": 0.25,
            },
            "emissiveFactor": [0.45, 0.05, 0.05],
        },
        "tire_rubber": {
            "name": "tire_rubber",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.09, 0.10, 0.11, 1.0],
                "metallicFactor": 0.05,
                "roughnessFactor": 0.88,
            },
        },
        "wheel_hub": {
            "name": "wheel_hub",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.28, 0.32, 0.36, 1.0],
                "metallicFactor": 0.65,
                "roughnessFactor": 0.35,
            },
        },
        "steel_attachment": {
            "name": "steel_attachment",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.34, 0.38, 0.42, 1.0],
                "metallicFactor": 0.72,
                "roughnessFactor": 0.36,
            },
        },
        "camera_lens": {
            "name": "camera_lens",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.12, 0.45, 0.75, 1.0],
                "metallicFactor": 0.4,
                "roughnessFactor": 0.1,
            },
        },
    }

    # 1. Lower charcoal armored chassis & side sills (centered around z=0.05)
    mb.add_box("chassis_charcoal", (0.0, 0.19, 0.05), (0.46, 0.14, 0.96))
    # Front bumper & lower fascia
    mb.add_box("chassis_charcoal", (0.0, 0.24, 0.56), (0.44, 0.22, 0.10))
    # Side charcoal armor accent panels
    mb.add_box("chassis_charcoal", (0.245, 0.27, -0.10), (0.04, 0.16, 0.44))
    mb.add_box("chassis_charcoal", (-0.245, 0.27, -0.10), (0.04, 0.16, 0.44))
    # Rear power-station recessed panel
    mb.add_box("chassis_charcoal", (0.0, 0.34, -0.45), (0.38, 0.28, 0.05))

    # 2. Sculpted dark-green main body shell (angular sloped nose -> flat solar roof -> tapered tail)
    # Profile in (y, z) ordered so side walls face outward
    body_profile_yz = [
        (0.24, 0.55),   # lower front nose
        (0.39, 0.57),   # mid front brow
        (0.50, 0.44),   # sloped hood top
        (0.58, 0.18),   # front roof crest
        (0.58, -0.32),  # rear roof crest
        (0.46, -0.46),  # upper rear bevel
        (0.24, -0.46),  # lower rear
    ]
    mb.add_tapered_prism("body_green", x_half_bottom=0.25, x_half_top=0.21, profile_yz=body_profile_yz)

    # Sculpted green side fenders over the large front drive wheels
    for sign in (-1.0, 1.0):
        mb.add_box("body_green", (sign * 0.265, 0.41, 0.24), (0.07, 0.08, 0.34))
        mb.add_box("body_green", (sign * 0.255, 0.38, -0.25), (0.05, 0.07, 0.24))

    # 3. Flush roof solar panel + metallic trim frame
    mb.add_box("solar_trim", (0.0, 0.585, -0.06), (0.37, 0.022, 0.50))
    mb.add_box("solar_panel", (0.0, 0.594, -0.06), (0.34, 0.014, 0.46))
    # Subtle solar cell divider strips
    for z_div in (-0.18, -0.06, 0.06):
        mb.add_box("solar_trim", (0.0, 0.602, z_div), (0.34, 0.004, 0.008))
    mb.add_box("solar_trim", (0.0, 0.602, -0.06), (0.008, 0.004, 0.46))

    # 4. Signature front white LED light bar & recessed vision camera module
    mb.add_box("led_white", (0.0, 0.365, 0.582), (0.34, 0.026, 0.022))
    # Angled side LED tips
    mb.add_box("led_white", (0.195, 0.378, 0.562), (0.06, 0.024, 0.032))
    mb.add_box("led_white", (-0.195, 0.378, 0.562), (0.06, 0.024, 0.032))
    # Front camera pod above LED bar
    mb.add_box("chassis_charcoal", (0.0, 0.455, 0.505), (0.095, 0.065, 0.065))
    mb.add_box("camera_lens", (0.0, 0.455, 0.540), (0.042, 0.038, 0.012))

    # 5. Red roof safety / E-STOP beacon & rear status tail strip
    mb.add_box("beacon_red", (0.0, 0.615, -0.34), (0.12, 0.042, 0.065))
    mb.add_box("beacon_red", (0.0, 0.47, -0.475), (0.20, 0.024, 0.018))

    # 6. Four wide rugged agricultural wheels (large front traction wheels + compact rear wheels)
    # Front drive wheels (radius 0.21m, center y=0.21m so bottom touches y=0)
    mb.add_wheel_with_treads(center=(0.32, 0.21, 0.24), radius=0.21, width=0.13, lugs=16)
    mb.add_wheel_with_treads(center=(-0.32, 0.21, 0.24), radius=0.21, width=0.13, lugs=16)
    # Rear wheels (radius 0.145m, center y=0.145m so bottom touches y=0)
    mb.add_wheel_with_treads(center=(0.28, 0.145, -0.26), radius=0.145, width=0.10, lugs=14)
    mb.add_wheel_with_treads(center=(-0.28, 0.145, -0.26), radius=0.145, width=0.10, lugs=14)

    # 7. Modular rear cultivator / disc-tiller attachment (inspired by concept image)
    # Two green hitch arms extending rearward
    mb.add_box("body_green", (0.14, 0.24, -0.58), (0.035, 0.04, 0.28))
    mb.add_box("body_green", (-0.14, 0.24, -0.58), (0.035, 0.04, 0.28))
    # Upper link strut
    mb.add_box("steel_attachment", (0.0, 0.34, -0.57), (0.03, 0.03, 0.26))
    # Cross toolbar beam
    mb.add_box("body_green", (0.0, 0.27, -0.73), (0.64, 0.05, 0.055))
    # Side vertical brackets
    mb.add_box("body_green", (0.30, 0.20, -0.73), (0.03, 0.16, 0.05))
    mb.add_box("body_green", (-0.30, 0.20, -0.73), (0.03, 0.16, 0.05))
    # Red depth-adjustment lever on right side
    mb.add_box("beacon_red", (0.34, 0.17, -0.75), (0.04, 0.025, 0.09))
    # Cultivator axle bar + 6 steel rotary discs
    mb.add_cylinder_x("steel_attachment", (0.0, 0.125, -0.73), radius=0.018, width=0.60, segments=10)
    for dx in (-0.24, -0.145, -0.05, 0.05, 0.145, 0.24):
        mb.add_cylinder_x("steel_attachment", (dx, 0.125, -0.73), radius=0.105, width=0.014, segments=16)

    return mb, materials


def export_glb(builder: MeshBuilder, materials: Dict[str, dict], out_path: Path) -> dict:
    """Serialize MeshBuilder + materials to a standards-compliant glTF 2.0 .glb binary."""
    bin_chunks = bytearray()
    buffer_views = []
    accessors = []
    gltf_materials = []
    mat_index_map: Dict[str, int] = {}
    primitives_json = []

    def append_bytes(data: bytes, target: int) -> int:
        # 4-byte alignment per glTF 2.0 spec
        while len(bin_chunks) % 4 != 0:
            bin_chunks.append(0)
        offset = len(bin_chunks)
        bin_chunks.extend(data)
        bv_idx = len(buffer_views)
        buffer_views.append(
            {
                "buffer": 0,
                "byteOffset": offset,
                "byteLength": len(data),
                "target": target,
            }
        )
        return bv_idx

    total_vertices = 0
    total_triangles = 0

    for mat_name, (pos_list, nrm_list, idx_list) in builder.primitives.items():
        if not pos_list:
            continue
        positions = np.concatenate(pos_list, axis=0).astype(np.float32)
        normals = np.concatenate(nrm_list, axis=0).astype(np.float32)
        indices_u32 = np.concatenate(idx_list, axis=0)
        assert len(positions) < 65535, f"Primitive {mat_name} exceeds uint16 index limit"
        indices = indices_u32.astype(np.uint16)

        total_vertices += len(positions)
        total_triangles += len(indices) // 3

        if mat_name not in mat_index_map:
            mat_index_map[mat_name] = len(gltf_materials)
            gltf_materials.append(materials[mat_name])

        pos_bv = append_bytes(positions.tobytes(), 34962)  # ARRAY_BUFFER
        nrm_bv = append_bytes(normals.tobytes(), 34962)    # ARRAY_BUFFER
        idx_bv = append_bytes(indices.tobytes(), 34963)    # ELEMENT_ARRAY_BUFFER

        pos_acc = len(accessors)
        accessors.append(
            {
                "bufferView": pos_bv,
                "componentType": 5126,  # FLOAT
                "count": int(len(positions)),
                "type": "VEC3",
                "min": [float(v) for v in positions.min(axis=0)],
                "max": [float(v) for v in positions.max(axis=0)],
            }
        )
        nrm_acc = len(accessors)
        accessors.append(
            {
                "bufferView": nrm_bv,
                "componentType": 5126,  # FLOAT
                "count": int(len(normals)),
                "type": "VEC3",
            }
        )
        idx_acc = len(accessors)
        accessors.append(
            {
                "bufferView": idx_bv,
                "componentType": 5123,  # UNSIGNED_SHORT
                "count": int(len(indices)),
                "type": "SCALAR",
            }
        )

        primitives_json.append(
            {
                "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc},
                "indices": idx_acc,
                "material": mat_index_map[mat_name],
            }
        )

    while len(bin_chunks) % 4 != 0:
        bin_chunks.append(0)

    gltf_doc = {
        "asset": {
            "version": "2.0",
            "generator": "AgroADAS Procedural Tractor Generator",
        },
        "scene": 0,
        "scenes": [{"name": "AgroADASTractorScene", "nodes": [0]}],
        "nodes": [{"name": "AgroADASTractor", "mesh": 0}],
        "meshes": [{"name": "TractorMesh", "primitives": primitives_json}],
        "materials": gltf_materials,
        "buffers": [{"byteLength": len(bin_chunks)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }

    json_bytes = json.dumps(gltf_doc, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_chunks)
    header = struct.pack("<III", 0x46546C67, 2, total_length)  # 'glTF', version 2
    json_chunk_hdr = struct.pack("<II", len(json_bytes), 0x4E4F534A)  # 'JSON'
    bin_chunk_hdr = struct.pack("<II", len(bin_chunks), 0x004E4942)   # 'BIN\0'

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(header)
        f.write(json_chunk_hdr)
        f.write(json_bytes)
        f.write(bin_chunk_hdr)
        f.write(bin_chunks)

    return {
        "path": str(out_path),
        "bytes": total_length,
        "primitives": len(primitives_json),
        "materials": len(gltf_materials),
        "vertices": total_vertices,
        "triangles": total_triangles,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate AgroADAS 3D tractor GLB asset")
    parser.add_argument(
        "--output",
        default="android/app/src/main/assets/models/agroadas_tractor.glb",
        help="Destination .glb file path",
    )
    args = parser.parse_args()
    builder, materials = build_agroadas_tractor()
    stats = export_glb(builder, materials, Path(args.output))
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
