"""AgroADAS steering PoC - batch FCStd to STL exporter.

The script opens each FCStd document in CAD folder, exports every object with a
valid shape as STL into the project STL directory, then closes source document.
"""

import os

import FreeCAD as App
import Mesh


def get_script_directory():
    """Return script folder path."""
    if "__file__" in globals():
        return os.path.dirname(os.path.abspath(__file__))
    return os.getcwd()


def ensure_stl_directory(cad_dir):
    """Ensure STL output folder exists at project root level."""
    project_root = os.path.dirname(cad_dir)
    stl_dir = os.path.join(project_root, "STL")
    os.makedirs(stl_dir, exist_ok=True)
    return stl_dir


def list_fcstd_files(cad_dir):
    """List all FCStd files in CAD folder, sorted for deterministic export."""
    file_names = [name for name in os.listdir(cad_dir) if name.lower().endswith(".fcstd")]
    file_names.sort()
    return [os.path.join(cad_dir, name) for name in file_names]


def get_exportable_objects(document):
    """Collect objects that carry a non-null Shape for STL export."""
    exportable = []
    for obj in document.Objects:
        if hasattr(obj, "Shape") and not obj.Shape.isNull() and obj.Shape.Solids:
            exportable.append(obj)
    return exportable


def export_document_objects_to_stl(document, source_fcstd, stl_dir):
    """Export all solid objects from one document to individual STL files."""
    base_name = os.path.splitext(os.path.basename(source_fcstd))[0]
    exported_paths = []

    for obj in get_exportable_objects(document):
        stl_name = f"{base_name}_{obj.Name}.stl"
        stl_path = os.path.join(stl_dir, stl_name)
        Mesh.export([obj], stl_path)
        exported_paths.append(stl_path)

    return exported_paths


def export_all_fcstd_to_stl():
    """Open each FCStd file, export solids to STL, and close document."""
    cad_dir = get_script_directory()
    stl_dir = ensure_stl_directory(cad_dir)

    exported_files = []

    for source_fcstd in list_fcstd_files(cad_dir):
        document = App.openDocument(source_fcstd)
        document.recompute()

        exported_files.extend(export_document_objects_to_stl(document, source_fcstd, stl_dir))

        App.closeDocument(document.Name)

    return exported_files


if __name__ == "__main__":
    outputs = export_all_fcstd_to_stl()
    print("Exported STL files:")
    for path in outputs:
        print(f" - {path}")
