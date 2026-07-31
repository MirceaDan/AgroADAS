"""AgroADAS steering PoC - parametric pinion generator.

This script builds a small involute pinion for an N20 motor shaft using the
FreeCAD Python API only. The geometry is fully parametric and driven by values
from config.py.
"""

import math
import os

import FreeCAD as App
import Part

from config import (
    MODULE,
    PRESSURE_ANGLE_DEG,
    PINION_TEETH,
    PINION_THICKNESS,
    MOTOR_SHAFT_DIAMETER,
    MOTOR_SHAFT_FLAT_RATIO,
    DEFAULT_FILLET_SEGMENTS,
    PINION_CHAMFER,
)


def get_script_directory():
    """Return the directory containing this script.

    In some FreeCAD execution contexts __file__ can be unavailable; in that
    case, fallback to the current working directory.
    """
    if "__file__" in globals():
        return os.path.dirname(os.path.abspath(__file__))
    return os.getcwd()


def involute_point(base_radius, involute_angle):
    """Evaluate one point on an involute curve.

    The parametric involute definition for a base circle is:
        x = rb * (cos(t) + t * sin(t))
        y = rb * (sin(t) - t * cos(t))
    where rb is base radius and t is involute parameter.
    """
    x_val = base_radius * (math.cos(involute_angle) + involute_angle * math.sin(involute_angle))
    y_val = base_radius * (math.sin(involute_angle) - involute_angle * math.cos(involute_angle))
    return App.Vector(x_val, y_val, 0.0)


def rotate_xy(vector, angle_rad):
    """Rotate a 2D vector around the Z axis by angle_rad."""
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    return App.Vector(
        vector.x * cos_a - vector.y * sin_a,
        vector.x * sin_a + vector.y * cos_a,
        0.0,
    )


def build_single_tooth_profile(module, teeth_count, pressure_angle_deg, involute_segments):
    """Build one closed tooth profile wire in the XY plane.

    The resulting wire is a manufacturable approximation made from line
    segments and arcs. It is then patterned around the center to form the full
    gear profile.
    """
    pressure_angle = math.radians(pressure_angle_deg)

    pitch_radius = 0.5 * module * teeth_count
    addendum = module
    dedendum = 1.25 * module

    outer_radius = pitch_radius + addendum
    root_radius = max(0.05, pitch_radius - dedendum)
    base_radius = pitch_radius * math.cos(pressure_angle)

    # Half tooth thickness measured at pitch circle.
    circular_pitch = math.pi * module
    half_tooth_thickness_angle = (0.5 * circular_pitch) / pitch_radius

    # Involute parameter at pitch and outer radii.
    t_pitch = math.sqrt(max(0.0, (pitch_radius / base_radius) ** 2 - 1.0))
    t_outer = math.sqrt(max(0.0, (outer_radius / base_radius) ** 2 - 1.0))

    # The involute has a natural roll angle at pitch radius; offset the flank so
    # that both flanks produce correct tooth thickness at pitch circle.
    involute_pitch_polar = math.atan2(
        involute_point(base_radius, t_pitch).y,
        involute_point(base_radius, t_pitch).x,
    )
    flank_center_offset = half_tooth_thickness_angle - involute_pitch_polar

    flank_points = []
    for index in range(involute_segments + 1):
        t_val = t_pitch + (t_outer - t_pitch) * (index / involute_segments)
        base_pt = involute_point(base_radius, t_val)
        flank_points.append(rotate_xy(base_pt, flank_center_offset))

    # Mirror one flank around tooth center line to obtain opposite flank.
    mirrored_flank_points = [App.Vector(point.x, -point.y, 0.0) for point in reversed(flank_points)]

    # Build root points at the same angular boundaries used by the involute flanks.
    left_root_angle = math.atan2(flank_points[0].y, flank_points[0].x)
    right_root_angle = -left_root_angle

    left_root = App.Vector(root_radius * math.cos(left_root_angle), root_radius * math.sin(left_root_angle), 0.0)
    right_root = App.Vector(root_radius * math.cos(right_root_angle), root_radius * math.sin(right_root_angle), 0.0)

    # Build top connection as an arc on the outer circle between both flank tips.
    left_tip = flank_points[-1]
    right_tip = mirrored_flank_points[0]

    # Mid point placed on outer radius along the angular midpoint ensures a clean arc.
    top_mid_angle = 0.5 * (math.atan2(left_tip.y, left_tip.x) + math.atan2(right_tip.y, right_tip.x))
    top_mid = App.Vector(outer_radius * math.cos(top_mid_angle), outer_radius * math.sin(top_mid_angle), 0.0)

    edges = []

    # Root arc between right and left root points.
    root_mid = App.Vector(root_radius, 0.0, 0.0)
    edges.append(Part.Arc(right_root, root_mid, left_root).toShape())

    # Left flank as polyline.
    current = left_root
    for point in flank_points:
        edges.append(Part.LineSegment(current, point).toShape())
        current = point

    # Tooth tip arc.
    edges.append(Part.Arc(left_tip, top_mid, right_tip).toShape())

    # Right flank back to root.
    current = right_tip
    for point in mirrored_flank_points[1:]:
        edges.append(Part.LineSegment(current, point).toShape())
        current = point

    edges.append(Part.LineSegment(current, right_root).toShape())

    return Part.Wire(edges)


def build_gear_profile(module, teeth_count, pressure_angle_deg, involute_segments):
    """Build a full 2D face for an involute gear profile.

    The face is created by patterning one closed tooth face and fusing all
    instances. This is more robust than trying to directly face a compound of
    disjoint wires.
    """
    single_tooth = build_single_tooth_profile(module, teeth_count, pressure_angle_deg, involute_segments)
    tooth_angle = (2.0 * math.pi) / teeth_count

    base_tooth_face = Part.Face(single_tooth)
    fused_face = None

    for tooth_index in range(teeth_count):
        placement = App.Placement(
            App.Vector(0.0, 0.0, 0.0),
            App.Rotation(App.Vector(0.0, 0.0, 1.0), math.degrees(tooth_angle * tooth_index)),
        )
        tooth_face = base_tooth_face.copy()
        tooth_face.Placement = placement

        if fused_face is None:
            fused_face = tooth_face
        else:
            fused_face = fused_face.fuse(tooth_face)

    return fused_face


def build_d_hole(total_height, shaft_diameter, flat_ratio):
    """Create a D-shaped prism used as subtraction tool for N20 shaft bore.

    The hole is formed from a circular bore with one side flattened by a box
    cutter. flat_ratio controls how much of diameter remains from center to flat.
    """
    shaft_radius = 0.5 * shaft_diameter
    through_height = total_height + 2.0

    cylinder = Part.makeCylinder(shaft_radius, through_height, App.Vector(0.0, 0.0, -1.0))

    # The flat is modeled by removing a rectangular half-space from the cylinder.
    flat_x = shaft_radius * flat_ratio
    cutter_width = shaft_diameter
    cutter_depth = shaft_diameter
    cutter_height = through_height

    cutter = Part.makeBox(
        cutter_width,
        cutter_depth,
        cutter_height,
        App.Vector(flat_x, -0.5 * cutter_depth, -1.0),
    )

    return cylinder.cut(cutter)


def add_outer_chamfers(shape, thickness, chamfer_size):
    """Apply chamfers to vertical outer edges for improved printability.

    Only vertical edges are targeted to avoid damaging tooth root geometry or
    the central bore.
    """
    candidate_edges = []
    z_low_tol = 1e-6
    z_high = thickness

    for edge in shape.Edges:
        vertices = edge.Vertexes
        if len(vertices) != 2:
            continue

        z1 = vertices[0].Point.z
        z2 = vertices[1].Point.z

        # A vertical edge spans the whole thickness while x/y change.
        if abs(z1 - 0.0) < z_low_tol and abs(z2 - z_high) < z_low_tol:
            candidate_edges.append(edge)
        elif abs(z2 - 0.0) < z_low_tol and abs(z1 - z_high) < z_low_tol:
            candidate_edges.append(edge)

    if not candidate_edges:
        return shape

    return shape.makeChamfer(chamfer_size, candidate_edges)


def build_pinion_shape():
    """Create final 3D pinion solid, including D-hole and chamfers."""
    gear_face = build_gear_profile(
        MODULE,
        PINION_TEETH,
        PRESSURE_ANGLE_DEG,
        DEFAULT_FILLET_SEGMENTS,
    )
    gear_solid = gear_face.extrude(App.Vector(0.0, 0.0, PINION_THICKNESS))

    d_hole_tool = build_d_hole(PINION_THICKNESS, MOTOR_SHAFT_DIAMETER, MOTOR_SHAFT_FLAT_RATIO)
    pinion_solid = gear_solid.cut(d_hole_tool)

    return add_outer_chamfers(pinion_solid, PINION_THICKNESS, PINION_CHAMFER)


def create_document_and_save():
    """Create FreeCAD document, add pinion body, recompute, and save."""
    document = App.newDocument("Pinion")

    pinion_feature = document.addObject("Part::Feature", "Pinion")
    pinion_feature.Shape = build_pinion_shape()

    document.recompute()

    output_path = os.path.join(get_script_directory(), "pinion.FCStd")
    document.saveAs(output_path)

    return output_path


if __name__ == "__main__":
    saved_path = create_document_and_save()
    print(f"Pinion model saved to: {saved_path}")
