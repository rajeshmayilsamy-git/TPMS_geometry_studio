# Libraries used

TPMS Studio is under the GNU GPL, version 3 (see `LICENSE`). The packed Windows program in the Releases zip also
contains the libraries below, unchanged. Each keeps its own licence. The licence texts are in the folder `licenses`.

| Library | Used for | Licence |
|---|---|---|
| Gmsh 4.15.2 (contains OpenCASCADE and others, see `gmsh_CREDITS.txt`) | CAD, surface and volume mesh | GPL 2 or later, with a linking exception |
| Qt 6 and PySide6 Essentials 6.12.1 | the window | LGPL 3 |
| VTK, PyVista, pyvistaqt, QtPy | 3D view | BSD 3-Clause (VTK), MIT |
| NumPy, SciPy, scikit-image | numerics | BSD 3-Clause and compatible |
| trimesh | surface handling | MIT |
| Matplotlib | needed by PyVista | Matplotlib licence (PSF style) |
| Python 3.14 | runtime | PSF licence |

The full list with exact versions is in `build_tools/tested_versions.txt`.

Source code:

- This program: <https://github.com/rajeshmayilsamy-git/TPMS-Studio>, and inside the zip itself.
- Gmsh: <https://gmsh.info/src/gmsh-4.15.2-source.tgz>
- Qt and PySide6: <https://download.qt.io/official_releases/>

The Qt libraries are separate files in `program\_internal\PySide6`, so they can be replaced by another build.

Ansys Fluent is not included. The program only starts it if it is already installed and licensed on the computer.
