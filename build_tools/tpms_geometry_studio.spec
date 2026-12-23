# PyInstaller: one folder with the window program and its console twin.
import glob, os, sys
from PyInstaller.utils.hooks import collect_data_files, collect_submodules
root = os.path.dirname(SPECPATH)
libs = [p for pat in ("gmsh-*.dll", "libgmsh*.so*", "libgmsh*.dylib")
        for d in (os.path.join(sys.prefix, "Lib"), os.path.join(sys.prefix, "lib"), sys.prefix,
                  os.path.join(sys.prefix, "Lib", "site-packages"))
        for p in glob.glob(os.path.join(d, pat))]
assert libs, "gmsh library not found"
binaries = [(libs[0], ".")]
datas = collect_data_files("pyvista") + collect_data_files("trimesh")
datas += [(f, "tpms_portable/newshapes") for f in glob.glob(os.path.join(root, "tpms_portable", "newshapes", "*.json"))]
hidden = (collect_submodules("tpms_portable") +
          collect_submodules("vtkmodules", filter=lambda n: not n.startswith(("vtkmodules.test", "vtkmodules.web", "vtkmodules.wx", "vtkmodules.tk", "vtkmodules.gtk"))) +
          ["gmsh", "skimage.measure", "scipy.sparse.csgraph"])
skip = ["tkinter", "IPython", "jupyter", "pandas", "PyQt5", "PyQt6", "pytest"]
def ana(f):
    return Analysis([os.path.join(SPECPATH, f)], pathex=[root], binaries=binaries, datas=datas,
                    hiddenimports=hidden, excludes=skip, noarchive=False)
a, c = ana("launch.py"), ana("launch_cli.py")
win = EXE(PYZ(a.pure), a.scripts, [], exclude_binaries=True, name="TPMS_Geometry_Studio", console=False, upx=False)
cli = EXE(PYZ(c.pure), c.scripts, [], exclude_binaries=True, name="tpms_cli", console=True, upx=False)
COLLECT(win, a.binaries, a.datas, cli, c.binaries, c.datas, name="program", upx=False)
