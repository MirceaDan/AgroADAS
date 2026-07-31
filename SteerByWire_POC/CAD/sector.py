"""AgroADAS steering PoC - parametric steering sector generator.

The sector is generated as a 90-degree segment extracted from a compatible
involute gear definition, then merged with a support plate and mechanical stop
features.
"""

import math
import os

import FreeCAD as App
import Part

from config import (
    MODULE,
    PRESSURE_ANGLE_DEG,
    SECTOR_TEETH,
    SECTOR_OUTER_DIAMETER,
    SECTOR_THICKNESS,
    PIVOT_DIAMETER,
    SECTOR_ANGLE_DEG,
    STEERING_LIMIT_DEG,
    DEFAULT_FILLET_SEGMENTS,
    STOP_TAB_WIDTH,
    STOP_TAB_LENGTH,
)


def get_script_directory():
    """Return folder where this script resides."""
    if "__file__" in globals():
        return os.path.dirname(os.path.abspath(__file__))
    return os.getcwd()


def involute_point(base_radius, involute_angle):
    """Evaluate one involute point for a base circle."""
    x_val = base_radius * (math.cos(involute_angle) + involute_angle * math.sin(involute_angle))
    y_val = base_radius * (math.sin(involute_angle) - involute_angle * math.cos(involute_angle))
    return App.Vector(x_val, y_val, 0.0)


def rotate_xy(vector, angle_rad):
    """Rotate vector in XY plane by angle_rad."""
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    return App.Vector(
        vector.x * cos_a - vector.y * sin_a,
        vector.x * sin_a + vector.y * cos_a,
        0.0,
    )


def build_single_tooth_profile(module, teeth_count, pressure_angle_deg, involute_segments):
    """Build one closed tooth wire for an involute gear."""
    pressure_angle = math.radians(pressure_angle_deg)

    pitch_radius = 0.5 * module * teeth_count
    addendum = module
    dedendum = 1.25 * module

    outer_radius = pitch_radius + addendum
    root_radius = max(0.05, pitch_radius - dedendum)
    base_radius = pitch_radius * math.cos(pressure_angle)

    circular_pitch = math.pi * module
    half_tooth_thickness_angle = (0.5 * circular_pitch) / pitch_radius

    t_pitch = math.sqrt(max(0.0, (pitch_radius / base_radius) ** 2 - 1.0))
    t_outer = math.sqrt(max(0.0, (outer_radius / base_radius) ** 2 - 1.0))

    pitch_point = involute_point(base_radius, t_pitch)
    flank_center_offset = half_tooth_thickness_angle - math.atan2(pitch_point.y, pitch_point.x)

    flank_points = []
    for index in range(involute_segments + 1):
        t_val = t_pitch + (t_outer - t_pitch) * (index / involute_segments)
        flank_points.append(rotate_xy(involute_point(base_radius, t_val), flank_center_offset))

    mirrored_flank = [App.Vector(pt.x, -pt.y, 0.0) for pt in reversed(flank_points)]

    left_root_angle = math.atan2(flank_points[0].y, flank_points[0].x)
    right_root_angle = -left_root_angle

    left_root = App.Vector(root_radius * math.cos(left_root_angle), root_radius * math.sin(left_root_angle), 0.0)
    right_root = App.Vector(root_radius * math.cos(right_root_angle), root_radius * math.sin(right_root_angle), 0.0)

    left_tip = flank_points[-1]
    right_tip = mirrored_flank[0]

    top_mid_angle = 0.5 * (math.atan2(left_tip.y, left_tip.x) + math.atan2(right_tip.y, right_tip.x))
    top_mid = App.Vector(outer_radius * math.cos(top_mid_angle), outer_radius * math.sin(top_mid_angle), 0.0)

    root_mid = App.Vector(root_radius, 0.0, 0.0)

    edges = [
        Part.Arc(right_root, root_mid, left_root).toShape(),
    ]

    current = left_root
    for pt in flank_points:
        edges.append(Part.LineSegment(current, pt).toShape())
        current = pt

    edges.append(Part.Arc(left_tip, top_mid, right_tip).toShape())

    current = right_tip
    for pt in mirrored_flank[1:]:
        edges.append(Part.LineSegment(current, pt).toShape())
        current = pt

    edges.append(Part.LineSegment(current, right_root).toShape())

    return Part.Wire(edges)


def build_full_gear_face(module, teeth_count, pressure_angle_deg, involute_segments):
    """Build a closed face for full involute gear outline.

    The face is assembled by patterning one tooth face and fusing all copies,
    which is robust for scripted generation.
    """
    one_tooth = build_single_tooth_profile(module, teeth_count, pressure_angle_deg, involute_segments)
    tooth_step = (2.0 * math.pi) / teeth_count

    tooth_face = Part.Face(one_tooth)
    fused_face = None

    for idx in range(teeth_count):
        face_copy = tooth_face.copy()
        face_copy.Placement = App.Placement(
            App.Vector(0.0, 0.0, 0.0),
            App.Rotation(App.Vector(0.0, 0.0, 1.0), math.degrees(tooth_step * idx)),
        )
        if fused_face is None:
            fused_face = face_copy
        else:
            fused_face = fused_face.fuse(face_copy)

    return fused_face


def build_sector_clip_prism(outer_radius, thickness, angle_deg):
    """Create a clipping prism that keeps only a centered angular sector."""
    half_angle = math.radians(0.5 * angle_deg)
    radial_margin = outer_radius * 1.5

    # Define a wedge in XY and extrude along Z.
    p0 = App.Vector(0.0, 0.0, 0.0)
    p1 = App.Vector(radial_margin * math.cos(-half_angle), radial_margin * math.sin(-half_angle), 0.0)
    p2 = App.Vector(radial_margin * math.cos(half_angle), radial_margin * math.sin(half_angle), 0.0)

    wire = Part.makePolygon([p0, p1, p2, p0])
    face = Part.Face(wire)

    return face.extrude(App.Vector(0.0, 0.0, thickness))


def build_stop_tab(tab_angle_deg, radius, thickness):
    """Create one rectangular stop tab at a polar angle."""
    tab = Part.makeBox(
        STOP_TAB_LENGTH,
        STOP_TAB_WIDTH,
        thickness,
        App.Vector(radius, -0.5 * STOP_TAB_WIDTH, 0.0),
    )
    tab.Placement = App.Placement(
        App.Vector(0.0, 0.0, 0.0),
        App.Rotation(App.Vector(0.0, 0.0, 1.0), tab_angle_deg),
    )
    return tab


def build_sector_shape():
    """Build steering sector solid with pivot hole and rotation stop tabs."""
    outer_radius = 0.5 * SECTOR_OUTER_DIAMETER

    full_gear_face = build_full_gear_face(
        MODULE,
        SECTOR_TEETH,
        PRESSURE_ANGLE_DEG,
        DEFAULT_FILLET_SEGMENTS,
    )

    full_gear_solid = full_gear_face.extrude(App.Vector(0.0, 0.0, SECTOR_THICKNESS))

    # Keep only a 90-degree sector from the compatible involute gear.
    clip_solid = build_sector_clip_prism(outer_radius * 1.2, SECTOR_THICKNESS, SECTOR_ANGLE_DEG)
    toothed_sector = full_gear_solid.common(clip_solid)

    # Add a backing plate with fixed outer diameter to satisfy packaging envelope.
    backing_disc = Part.makeCylinder(outer_radius, SECTOR_THICKNESS, App.Vector(0.0, 0.0, 0.0))
    clip_disc = backing_disc.common(clip_solid)

    sector_body = toothed_sector.fuse(clip_disc)

    # Center pivot hole intended for M3 hardware.
    pivot_radius = 0.5 * PIVOT_DIAMETER
    pivot_hole = Part.makeCylinder(pivot_radius, SECTOR_THICKNESS + 2.0, App.Vector(0.0, 0.0, -1.0))
    sector_body = sector_body.cut(pivot_hole)

    # Mechanical stop tabs enforce +/-35 degree range when mated with a fixed stop.
    tab_radius = outer_radius * 0.72
    positive_tab = build_stop_tab(STEERING_LIMIT_DEG, tab_radius, SECTOR_THICKNESS)
    negative_tab = build_stop_tab(-STEERING_LIMIT_DEG, tab_radius, SECTOR_THICKNESS)

    sector_body = sector_body.fuse(positive_tab).fuse(negative_tab)

    return sector_body


def create_document_and_save():
    """Create FreeCAD document, add sector solid, recompute and save."""
    document = App.newDocument("Sector")

    sector_feature = document.addObject("Part::Feature", "Sector")
    sector_feature.Shape = build_sector_shape()

    document.recompute()

    output_path = os.path.join(get_script_directory(), "sector.FCStd")
    document.saveAs(output_path)

    return output_path


if __name__ == "__main__":
    saved = create_document_and_save()
    print(f"Sector model saved to: {saved}")
