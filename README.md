# TPMS Geometry Studio

Makes gyroid and other lattice geometries and turns them into clean CAD (STEP) and STL.
No meshing: for surface and volume meshes use TPMS Studio, the same program with the meshing steps
(https://github.com/rajeshmayilsamy-git/TPMS-Studio).

## Start

| Computer | What to do |
|---|---|
| Windows, with the packed program | Unzip the whole folder, then double-click `Start_Windows.bat`. Nothing to install. |
| Windows, from the source code | Double-click `Start_Windows.bat`. Needs Python 3.10 or newer, and internet the first time. |
| Linux, Mac | Run `sh start_linux_mac.sh`. Needs Python 3.10 or newer, and internet the first time. |

Windows may show "Windows protected your PC" the first time, because the program is not signed: *More info*, *Run anyway*.

## Steps in the window

1. **Geometry.** Lattice, sheet or network, cell size, porosity, and the shape: round tube, rectangular duct,
   ring, or a sphere in a box. The preview follows every change.
   Lattices: gyroid, diamond, Schwarz P, IWP, Neovius, lidinoid, six strut lattices, and 42 new shapes
   (blends, shapes that change along the duct, new formulas, warped and combined lattices). Hover over a new
   shape in the list to read what it is. The window says whether clean CAD worked for it in the tests.
2. **Clean CAD.** Writes `lattice.step` and `fluid.step`: smooth faces, closed solids, millimetres.
3. **Save files.** `stl/` (fluid, lattice, print body), `cad/` (STEP), `report.json`, `project.json`.

## How the clean CAD is made

- The exact surface is covered with smooth patches (degree 4) that share their edges, so there are no gaps.
- The CAD kernel inside Gmsh (OpenCASCADE) trims them to the shape and builds the solids. Fluid = duct minus lattice.
- Every file is checked: distance to the exact surface, porosity against the formula, volume after reading it back.
  If a check fails the program tries another patch layout, and stops with a message if none works.

## Limits

- Clean CAD is refused where the surface is about to pinch (very thin necks). Change the porosity, or use the STL.
- Clean CAD is for the surface lattices (TPMS and the new shapes). Strut lattices: STL only.
- New shapes: 41 of 84 cases (42 shapes, sheet and network) give clean CAD in the tests. The others have detail too fine
  for the patches: you get the STL, but no STEP. The window says "STL only" when you pick such a form.
- 17 shapes gave no STEP in either form and are marked "(STL only)" in the list: A07, B02, B03, B04, B08, B09, B10,
  C07, D08, D09, D10, E01, E02, E03, E04, E06, E09.
- **Good flow:** 9 shapes are marked "(good flow)" in the list: C05, C06, C09, D03, D09, D10, E04, E06 and E07. All 42
  networks were solved in Fluent (tube 20 mm, cell 10 mm, 75 %, water at 0.5 and 5 mm/s, laminar). These 9 beat both
  the gyroid and the diamond network by more than 10 % in permeability x (area per volume)^2, so less pressure drop
  for the same area. Mixing, heat transfer, other tube sizes and the sheet form were not compared (only A08 sheet was
  solved, it did not beat the gyroid sheet). The score favours shapes with straight open holes, and D09 and D10 have one
  wide channel of about 10 mm, so check them for your own size.
- The porosity is solved for the real tube or duct, also where the wall cuts the cells: 74.0 to 75.8 % for 75 % asked, in 92
  cases. The results show the real value.
- The program warns when walls are too thin for the triangle size, and when part of the open space is closed off.
- CAD time grows faster than the size: about 30 s for a 20 x 20 mm tube with 10 mm cells, several minutes for
  larger ones or for the more complex new shapes.

## Command line

`program\tpms_cli.exe` (or `python -m tpms_portable cli`) does the same without a window:

    tpms_cli --out D:\results --kind gyroid --cell 10 --porosity 0.75 --shape cylinder --size 20 20

## Check a new computer

`program\TPMS_Geometry_Studio.exe --selftest C:\temp\test` presses every button once and writes `selftest.txt` with PASS or FAIL.

## Build the Windows program again

    python -m venv env
    env\Scripts\pip install -r build_tools\tested_versions.txt
    env\Scripts\python -m PyInstaller --distpath . build_tools\tpms_geometry_studio.spec

## Tested (December 2026, Windows 11, Gmsh 4.15.2)

| What | Result |
|---|---|
| Clean CAD, 6 TPMS types, sheet and network | works, within 1 to 8 micrometres, porosity equal to the formula within 0.2 % |
| 42 new shapes, sheet and network (84 cases) | 41 give clean CAD, all give a closed STL |
| Self-test, source code and packed Windows program | geometry, clean CAD, save: all pass |

Not tested: Linux and Mac, a second physical computer, SolidWorks.

## Licence

Copyright (C) 2026 Rajesh Mayilsamy. GNU General Public License, version 3 (GPL-3.0), see `LICENSE`. There is no warranty.
The program uses Gmsh (GPL 2 or later) and other open libraries, listed in `THIRD_PARTY.md`.
The geometry and CAD files you make with it are yours and are not covered by this licence.
