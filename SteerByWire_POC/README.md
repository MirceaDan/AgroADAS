# AgroADAS Steering Proof-of-Concept

This repository contains a fully script-driven FreeCAD mechanical demonstrator
for a future autonomous agricultural robot steering concept.

Important safety note:
This project does not steer a real vehicle. It is a desktop demonstrator only.

## Project Layout

- `CAD/config.py`: global parameters and derived design constants.
- `CAD/pinion.py`: involute pinion with N20 D-shaft hole.
- `CAD/sector.py`: steering sector with stop tabs.
- `CAD/motor_mount.py`: printable N20 mount with reinforcement and M2 holes.
- `CAD/pivot.py`: printable pivot spacer with M3-compatible hole.
- `CAD/assembly.py`: FreeCAD assembly placement for demonstrator visualization.
- `CAD/export.py`: batch export of all FCStd models to STL.
- `STL/`: generated STL output.
- `Drawings/`: optional 2D drawings and documentation assets.

## Requirements

- FreeCAD (with Python API available)
- Execution through `FreeCADCmd` or inside FreeCAD Python console

## Parametric Strategy

All dimensions are controlled from `CAD/config.py`. Scripts do not use manual
sketching, and geometry is generated entirely with the FreeCAD Python API.

## Generation Workflow

Run these commands from the `CAD` directory using FreeCADCmd:

```bash
FreeCADCmd pinion.py
FreeCADCmd sector.py
FreeCADCmd motor_mount.py
FreeCADCmd pivot.py
FreeCADCmd assembly.py
FreeCADCmd export.py
```

This will generate:

- `pinion.FCStd`
- `sector.FCStd`
- `motor_mount.FCStd`
- `pivot.FCStd`
- `assembly.FCStd`
- STL files inside `../STL`

## Engineering Notes

- The pinion and sector tooth geometry use involute-based construction logic.
- The steering sector includes mechanical stop tabs for +/-35 degree motion.
- The assembly is intended for concept communication, not load-bearing analysis.
