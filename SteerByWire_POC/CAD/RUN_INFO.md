# AgroADAS CAD - Run Info

## Structura folderului CAD

- config.py: parametri globali mecanici si parametri derivati pentru toate piesele.
- pinion.py: genereaza pinionul parametric si salveaza pinion.FCStd.
- sector.py: genereaza sectorul de directie si salveaza sector.FCStd.
- motor_mount.py: genereaza suportul motorului N20 si salveaza motor_mount.FCStd.
- pivot.py: genereaza pivotul printabil si salveaza pivot.FCStd.
- assembly.py: importa piesele generate si creeaza assembly.FCStd.
- export.py: deschide toate fisierele FCStd, exporta corpurile in STL si inchide documentele.

## Entry Point-uri

Fiecare script are propriul entry point:

- if __name__ == "__main__":

Asta inseamna ca poti rula fiecare script independent in FreeCADCmd.

Ordine recomandata:

1. pinion.py
2. sector.py
3. motor_mount.py
4. pivot.py
5. assembly.py
6. export.py

## Output generat

In folderul CAD (automat):

- pinion.FCStd
- sector.FCStd
- motor_mount.FCStd
- pivot.FCStd
- assembly.FCStd

In folderul STL (automat, prin export.py):

- fisiere STL pentru fiecare obiect exportabil gasit in FCStd.
- naming-ul este de forma: <nume_document>_<nume_obiect>.stl

## Cum se ruleaza

### Varianta 1 - FreeCADCmd din terminal (recomandat)

Din folderul CAD:

FreeCADCmd pinion.py
FreeCADCmd sector.py
FreeCADCmd motor_mount.py
FreeCADCmd pivot.py
FreeCADCmd assembly.py
FreeCADCmd export.py

### Varianta 2 - Consola Python din FreeCAD

- Deschizi FreeCAD.
- Rulezi scripturile in aceeasi ordine.
- Verifici fisierele FCStd si apoi rulezi export.py pentru STL.

## Observatii

- Toata geometria este parametrica si foloseste valorile din config.py.
- Evita modificari locale in scripturi pentru dimensiuni; modifica doar config.py.
- Proiectul este demonstrator desktop, nu pentru control direct al unui vehicul real.
