"""File exports: surface zones (STL / named ASCII STL / NASTRAN / VTP / OBJ),
printable solids, volume meshes (VTU / gmsh MSH), JSON reports."""
import json
import os

import numpy as np

from .edition import NAME
from .meshtools import ZonedMesh


def permute(P, axis):
    """Internal frame has the flow along z. Cyclic permutation keeps handedness."""
    P = np.asarray(P)
    if axis == "z":
        return P
    if axis == "x":
        return P[:, [2, 0, 1]]
    return P[:, [1, 2, 0]]


def _write_stl_binary(path, V, F):
    t = V[F].astype(np.float32)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    rec = np.zeros(len(F), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, t
    with open(path, "wb") as fh:
        fh.write(NAME.encode().ljust(80, b" "))
        fh.write(np.uint32(len(F)).tobytes())
        fh.write(rec.tobytes())


def export_zone_stls(mesh, folder, axis="z", prefix=""):
    os.makedirs(folder, exist_ok=True)
    V = permute(mesh.V, axis)
    out = []
    for i, name in enumerate(mesh.names):
        m = mesh.Z == i
        if np.any(m):
            p = os.path.join(folder, f"{prefix}{name}.stl")
            _write_stl_binary(p, V, mesh.F[m])
            out.append(p)
    return out


def export_stl(mesh, path, axis="z"):
    _write_stl_binary(path, permute(mesh.V, axis), mesh.F)
    return path


def export_named_ascii_stl(mesh, path, axis="z"):
    """One file, one 'solid <zone>' block per zone (ANSA: one PID per solid; Fluent Meshing
    and most CAD tools keep the names)."""
    V = permute(mesh.V, axis)
    with open(path, "w") as fh:
        for i, name in enumerate(mesh.names):
            F = mesh.F[mesh.Z == i]
            if len(F) == 0:
                continue
            t = V[F]
            n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
            fh.write(f"solid {name}\n")
            blk = np.concatenate([n[:, None, :], t], axis=1).reshape(-1, 12)
            for r in blk:
                fh.write(" facet normal %.6e %.6e %.6e\n  outer loop\n"
                         "   vertex %.6e %.6e %.6e\n   vertex %.6e %.6e %.6e\n"
                         "   vertex %.6e %.6e %.6e\n  endloop\n endfacet\n" % tuple(r))
            fh.write(f"endsolid {name}\n")
    return path


def export_nastran(mesh, path, axis="z"):
    """NASTRAN bulk data (free field): GRID + CTRIA3 with one PSHELL id per zone.
    ANSA and HyperMesh read the PIDs as separate parts/properties."""
    V = permute(mesh.V, axis)
    with open(path, "w") as fh:
        fh.write(f"$ {NAME} surface mesh, units mm\nBEGIN BULK\n")
        for i, name in enumerate(mesh.names):
            if np.any(mesh.Z == i):
                fh.write(f"$ANSA_NAME;{i + 1};PSHELL;~\n${name}\n")
                fh.write(f"PSHELL,{i + 1},1,0.1\n")
        fh.write("MAT1,1,2.1E5,,0.3\n")
        for k, p in enumerate(V):
            fh.write(f"GRID,{k + 1},,{p[0]:.9g},{p[1]:.9g},{p[2]:.9g}\n")
        for k, (f, z) in enumerate(zip(mesh.F, mesh.Z)):
            fh.write(f"CTRIA3,{k + 1},{z + 1},{f[0] + 1},{f[1] + 1},{f[2] + 1}\n")
        fh.write("ENDDATA\n")
    return path


def export_obj(mesh, path, axis="z"):
    V = permute(mesh.V, axis)
    with open(path, "w") as fh:
        fh.write(f"# {NAME}\n")
        np.savetxt(fh, V, fmt="v %.9g %.9g %.9g")
        for i, name in enumerate(mesh.names):
            F = mesh.F[mesh.Z == i]
            if len(F):
                fh.write(f"g {name}\n")
                np.savetxt(fh, F + 1, fmt="f %d %d %d")
    return path


def export_vtp(mesh, path, axis="z"):
    pd = mesh.to_pyvista()
    pd.points = permute(mesh.V, axis)
    pd.field_data["zone_names"] = np.array(mesh.names)
    pd.save(path)
    return path


def volume_to_pyvista(vol, names=None):
    import pyvista as pv
    if vol.get("kind") == "fluent":
        return vol["grid"]
    cells = vol["cells"]
    k = cells.shape[1]
    vtype = {4: 10, 8: 12}[k]                      # VTK_TETRA / VTK_HEXAHEDRON
    arr = np.hstack([np.full((len(cells), 1), k), cells]).ravel()
    ug = pv.UnstructuredGrid(arr, np.full(len(cells), vtype, dtype=np.uint8), vol["nodes"])
    if "quality" in vol:
        ug.cell_data["quality"] = vol["quality"]
    return ug


def export_vtu(vol, path, axis="z"):
    ug = volume_to_pyvista(vol).copy()
    ug.points = permute(np.asarray(ug.points), axis)
    ug.save(path)
    return path


def export_gmsh_msh(vol, names, path, axis="z"):
    """Gmsh MSH 2.2: cells (physical 1 = fluid) + boundary faces (physical = zone id+100)."""
    nodes = permute(vol["nodes"], axis)
    tets, btri, bz = vol["cells"], vol["bfaces"], vol["bzone"]
    ctype = {4: 4, 8: 5}[tets.shape[1]]            # gmsh: 4 = tet, 5 = hex
    ftype = {3: 2, 4: 3}[btri.shape[1]]            # gmsh: 2 = triangle, 3 = quad
    with open(path, "w") as fh:
        fh.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n")
        used = sorted(set(int(z) for z in bz))
        fh.write(f"{len(used) + 1}\n3 1 \"fluid\"\n")
        for z in used:
            fh.write(f"2 {z + 100} \"{names[z]}\"\n")
        fh.write("$EndPhysicalNames\n$Nodes\n%d\n" % len(nodes))
        np.savetxt(fh, np.column_stack([np.arange(1, len(nodes) + 1), nodes]), fmt="%d %.12g %.12g %.12g")
        fh.write("$EndNodes\n$Elements\n%d\n" % (len(btri) + len(tets)))
        nb = len(btri)
        np.savetxt(fh, np.column_stack([np.arange(1, nb + 1), np.full(nb, ftype), np.full(nb, 2),
                                        bz + 100, bz + 100, btri + 1]), fmt="%d")
        nt = len(tets)
        np.savetxt(fh, np.column_stack([np.arange(nb + 1, nb + nt + 1), np.full(nt, ctype), np.full(nt, 2),
                                        np.ones(nt, int), np.ones(nt, int), tets + 1]), fmt="%d")
        fh.write("$EndElements\n")
    return path


GEOMETRY_FORMATS = {"STL (binary)": ".stl", "STL (ASCII)": ".stl", "OBJ": ".obj", "PLY": ".ply",
                    "VTP (ParaView)": ".vtp"}


def export_body(mesh, path_noext, fmt="STL (binary)", axis="z"):
    """One closed body (ZonedMesh or pyvista PolyData) in the chosen geometry format."""
    import pyvista as pv
    if isinstance(mesh, ZonedMesh):
        pd = pv.PolyData(permute(mesh.V, axis), np.hstack([np.full((len(mesh.F), 1), 3), mesh.F]).ravel())
    else:
        pd = mesh.triangulate().copy()
        pd.points = permute(np.asarray(pd.points), axis)
    ext = GEOMETRY_FORMATS[fmt]
    path = path_noext + ext
    if fmt == "STL (ASCII)":
        pd.save(path, binary=False)
    elif ext == ".stl":
        pd.save(path, binary=True)
    else:
        pd.save(path)
    return path


def export_gmsh_surface(mesh, path, axis="z"):
    """Gmsh MSH 2.2 surface mesh: triangles with one named physical group per zone."""
    V = permute(mesh.V, axis)
    used = [i for i in range(len(mesh.names)) if np.any(mesh.Z == i)]
    with open(path, "w") as fh:
        fh.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n%d\n" % len(used))
        for i in used:
            fh.write(f'2 {i + 1} "{mesh.names[i]}"\n')
        fh.write("$EndPhysicalNames\n$Nodes\n%d\n" % len(V))
        np.savetxt(fh, np.column_stack([np.arange(1, len(V) + 1), V]), fmt="%d %.12g %.12g %.12g")
        fh.write("$EndNodes\n$Elements\n%d\n" % len(mesh.F))
        n = len(mesh.F)
        np.savetxt(fh, np.column_stack([np.arange(1, n + 1), np.full(n, 2), np.full(n, 2),
                                        mesh.Z + 1, mesh.Z + 1, mesh.F + 1]), fmt="%d")
        fh.write("$EndElements\n")
    return path


def export_report(metrics, path):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    with open(path, "w") as fh:
        json.dump(metrics, fh, indent=2, default=conv)
    return path
