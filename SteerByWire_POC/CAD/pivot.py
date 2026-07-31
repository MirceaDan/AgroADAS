"""AgroADAS steering PoC - parametric steering pivot.

This script builds a printable pivot spacer with a central M3-compatible hole.
"""

import os

import FreeCAD as App
import Part

from config import PIVOT_DIAMETER, PIVOT_SPACER_DIAMETER, PIVOT_SPACER_HEIGHT


def get_script_directory():
    """Return script directory path."""
    if "__file__" in globals():
        return os.path.dirname(os.path.abspath(__file__))
    return os.getcwd()


def build_pivot_shape():
    """Create pivot spacer as a hollow cylinder."""
    outer_radius = 0.5 * PIVOT_SPACER_DIAMETER
    inner_radius = 0.5 * PIVOT_DIAMETER

    outer = Part.makeCylinder(outer_radius, PIVOT_SPACER_HEIGHT, App.Vector(0.0, 0.0, 0.0))
    hole = Part.makeCylinder(inner_radius, PIVOT_SPACER_HEIGHT + 2.0, App.Vector(0.0, 0.0, -1.0))

    return outer.cut(hole)


def create_document_and_save():
    """Create FreeCAD document, add pivot body, recompute, and save."""
    document = App.newDocument("Pivot")

    feature = document.addObject("Part::Feature", "Pivot")
    feature.Shape = build_pivot_shape()

    document.recompute()

    output_path = os.path.join(get_script_directory(), "pivot.FCStd")
    document.saveAs(output_path)

    return output_path


if __name__ == "__main__":
    save_path = create_document_and_save()
    print(f"Pivot model saved to: {save_path}")
