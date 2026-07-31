"""AgroADAS steering PoC - parametric N20 motor mount.

The mount provides a printable base, snug rectangular cradle, two M2 holes,
and reinforcement ribs. Geometry is fully controlled by config values.
"""

import os

import FreeCAD as App
import Part

from config import (
    MOTOR_WIDTH,
    MOTOR_HEIGHT,
    MOTOR_LENGTH,
    MOTOR_MOUNT_CLEARANCE,
    MOTOR_MOUNT_WALL,
    MOTOR_MOUNT_BASE_THICKNESS,
    MOTOR_MOUNT_BOLT_DIAMETER,
    MOTOR_MOUNT_RIB_THICKNESS,
)


def get_script_directory():
    """Return folder where the script is stored."""
    if "__file__" in globals():
        return os.path.dirname(os.path.abspath(__file__))
    return os.getcwd()


def create_base_plate(total_length, total_width, base_thickness):
    """Create flat printable base plate."""
    return Part.makeBox(
        total_length,
        total_width,
        base_thickness,
        App.Vector(-0.5 * total_length, -0.5 * total_width, 0.0),
    )


def create_cradle_shell(length, width, height, wall, base_thickness):
    """Create U-shaped cradle by subtracting internal cavity from outer block."""
    outer = Part.makeBox(
        length,
        width,
        height,
        App.Vector(-0.5 * length, -0.5 * width, base_thickness),
    )

    cavity = Part.makeBox(
        length,
        max(0.1, width - 2.0 * wall),
        max(0.1, height - wall),
        App.Vector(-0.5 * length, -0.5 * (width - 2.0 * wall), base_thickness + wall),
    )

    return outer.cut(cavity)


def create_m2_hole(x_pos, y_pos, base_thickness, hole_diameter):
    """Create through-hole solid used to cut M2 mounting holes."""
    radius = 0.5 * hole_diameter
    return Part.makeCylinder(radius, base_thickness + 2.0, App.Vector(x_pos, y_pos, -1.0))


def create_reinforcement_rib(x_pos, y_sign, rib_length, rib_height, rib_thickness, base_thickness):
    """Create one triangular reinforcement rib between base and side wall."""
    y_offset = y_sign * 0.5 * rib_thickness

    p1 = App.Vector(x_pos, y_offset, base_thickness)
    p2 = App.Vector(x_pos + rib_length, y_offset, base_thickness)
    p3 = App.Vector(x_pos + rib_length, y_offset, base_thickness + rib_height)

    rib_profile = Part.Face(Part.makePolygon([p1, p2, p3, p1]))

    if y_sign > 0:
        extrusion = App.Vector(0.0, rib_thickness, 0.0)
    else:
        extrusion = App.Vector(0.0, -rib_thickness, 0.0)

    return rib_profile.extrude(extrusion)


def build_motor_mount_shape():
    """Build complete N20 motor holder shape."""
    inner_width = MOTOR_WIDTH + MOTOR_MOUNT_CLEARANCE
    inner_height = MOTOR_HEIGHT + MOTOR_MOUNT_CLEARANCE
    inner_length = MOTOR_LENGTH + MOTOR_MOUNT_CLEARANCE

    outer_width = inner_width + 2.0 * MOTOR_MOUNT_WALL
    outer_height = inner_height + MOTOR_MOUNT_WALL
    outer_length = inner_length + 2.0 * MOTOR_MOUNT_WALL

    base = create_base_plate(outer_length, outer_width, MOTOR_MOUNT_BASE_THICKNESS)
    cradle = create_cradle_shell(
        outer_length,
        outer_width,
        outer_height,
        MOTOR_MOUNT_WALL,
        MOTOR_MOUNT_BASE_THICKNESS,
    )

    mount = base.fuse(cradle)

    # M2 holes are placed symmetrically on the base for easy fastening.
    hole_span = outer_length * 0.6
    hole_y = 0.0

    hole_1 = create_m2_hole(-0.5 * hole_span, hole_y, MOTOR_MOUNT_BASE_THICKNESS, MOTOR_MOUNT_BOLT_DIAMETER)
    hole_2 = create_m2_hole(0.5 * hole_span, hole_y, MOTOR_MOUNT_BASE_THICKNESS, MOTOR_MOUNT_BOLT_DIAMETER)
    mount = mount.cut(hole_1).cut(hole_2)

    # Add four ribs, two per side, to reduce base flex.
    rib_length = MOTOR_MOUNT_WALL * 1.6
    rib_height = outer_height * 0.8
    rib_x_front = -0.5 * outer_length + MOTOR_MOUNT_WALL
    rib_x_back = 0.5 * outer_length - MOTOR_MOUNT_WALL - rib_length

    rib_front_left = create_reinforcement_rib(
        rib_x_front,
        1.0,
        rib_length,
        rib_height,
        MOTOR_MOUNT_RIB_THICKNESS,
        MOTOR_MOUNT_BASE_THICKNESS,
    )
    rib_front_right = create_reinforcement_rib(
        rib_x_front,
        -1.0,
        rib_length,
        rib_height,
        MOTOR_MOUNT_RIB_THICKNESS,
        MOTOR_MOUNT_BASE_THICKNESS,
    )
    rib_back_left = create_reinforcement_rib(
        rib_x_back,
        1.0,
        rib_length,
        rib_height,
        MOTOR_MOUNT_RIB_THICKNESS,
        MOTOR_MOUNT_BASE_THICKNESS,
    )
    rib_back_right = create_reinforcement_rib(
        rib_x_back,
        -1.0,
        rib_length,
        rib_height,
        MOTOR_MOUNT_RIB_THICKNESS,
        MOTOR_MOUNT_BASE_THICKNESS,
    )

    mount = mount.fuse(rib_front_left).fuse(rib_front_right).fuse(rib_back_left).fuse(rib_back_right)

    return mount


def create_document_and_save():
    """Create a new FreeCAD document, recompute and save motor mount."""
    document = App.newDocument("MotorMount")

    feature = document.addObject("Part::Feature", "MotorMount")
    feature.Shape = build_motor_mount_shape()

    document.recompute()

    output_path = os.path.join(get_script_directory(), "motor_mount.FCStd")
    document.saveAs(output_path)

    return output_path


if __name__ == "__main__":
    path = create_document_and_save()
    print(f"Motor mount saved to: {path}")
