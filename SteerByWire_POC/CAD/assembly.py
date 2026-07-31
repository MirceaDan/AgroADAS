"""AgroADAS steering PoC - assembly document generator.

This script assembles the generated parts into one demonstrator layout. The
assembly is positional and intended to show steering concept motion, not for
real-world kinematic validation.
"""

import os

import FreeCAD as App

from config import (
    PINION_THICKNESS,
    SECTOR_THICKNESS,
    PIVOT_SPACER_HEIGHT,
    MOTOR_MOUNT_BASE_THICKNESS,
    MOTOR_MOUNT_WALL,
)


PART_FILE_NAMES = {
    "motor_mount": "motor_mount.FCStd",
    "pinion": "pinion.FCStd",
    "sector": "sector.FCStd",
    "pivot": "pivot.FCStd",
}


def get_script_directory():
    """Return folder where this script is located."""
    if "__file__" in globals():
        return os.path.dirname(os.path.abspath(__file__))
    return os.getcwd()


def get_first_shape_object(source_doc):
    """Return first object containing a valid Shape from a source document."""
    for obj in source_doc.Objects:
        if hasattr(obj, "Shape") and not obj.Shape.isNull():
            return obj
    return None


def import_part_shape(target_doc, part_name, source_path):
    """Open a source FCStd, copy first solid shape into target document.

    The source document is closed immediately after shape transfer to keep
    memory footprint low when scripts are run repeatedly.
    """
    source_doc = App.openDocument(source_path)
    source_obj = get_first_shape_object(source_doc)

    if source_obj is None:
        App.closeDocument(source_doc.Name)
        raise RuntimeError(f"No valid shape found in: {source_path}")

    new_obj = target_doc.addObject("Part::Feature", part_name)
    new_obj.Shape = source_obj.Shape.copy()

    App.closeDocument(source_doc.Name)
    return new_obj


def build_assembly():
    """Create assembly document and place parts in stack order.

    Stack order requested by project:
    motor -> pinion -> sector -> pivot
    """
    cad_dir = get_script_directory()

    document = App.newDocument("SteerByWire_Assembly")

    source_paths = {}
    for key, file_name in PART_FILE_NAMES.items():
        source_paths[key] = os.path.join(cad_dir, file_name)
        if not os.path.exists(source_paths[key]):
            raise FileNotFoundError(f"Required part is missing: {source_paths[key]}")

    motor_obj = import_part_shape(document, "MotorMount", source_paths["motor_mount"])
    pinion_obj = import_part_shape(document, "Pinion", source_paths["pinion"])
    sector_obj = import_part_shape(document, "Sector", source_paths["sector"])
    pivot_obj = import_part_shape(document, "Pivot", source_paths["pivot"])

    # Place parts vertically along Z to communicate demonstrator architecture.
    motor_z = 0.0
    pinion_z = motor_z - (MOTOR_MOUNT_BASE_THICKNESS + MOTOR_MOUNT_WALL)
    sector_z = pinion_z - PINION_THICKNESS
    pivot_z = sector_z - SECTOR_THICKNESS

    motor_obj.Placement.Base = App.Vector(0.0, 0.0, motor_z)
    pinion_obj.Placement.Base = App.Vector(0.0, 0.0, pinion_z)
    sector_obj.Placement.Base = App.Vector(0.0, 0.0, sector_z)
    pivot_obj.Placement.Base = App.Vector(0.0, 0.0, pivot_z - PIVOT_SPACER_HEIGHT)

    document.recompute()

    output_path = os.path.join(cad_dir, "assembly.FCStd")
    document.saveAs(output_path)

    return output_path


if __name__ == "__main__":
    saved = build_assembly()
    print(f"Assembly saved to: {saved}")
