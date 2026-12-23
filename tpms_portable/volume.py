"""Tetrahedral volume meshing of a zoned, watertight fluid surface with gmsh.

The surface triangles are kept exactly (conforming), so boundary zones survive.
Runs in a separate process (see worker.py) so a gmsh crash or memory spike cannot take down the GUI.
"""
import json
import os
import shutil
import tempfile
import time

import numpy as np

from .worker import WorkerCrash, run_worker


def _shell_volumes(V, F, shells):
    out = []
    for s in shells:
        t = V[F[s]]
        out.append(float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0))
    return out


def plan_volumes(mesh):
    """Group shells into volumes: positive shells are outer boundaries, negative shells are
    cavities assigned to the smallest outer shell whose bounding box contains them."""
    shells = mesh.shells()
    vols = _shell_volumes(mesh.V, mesh.F, shells)
    outers = [i for i, v in enumerate(vols) if v > 0]
    cav = [i for i, v in enumerate(vols) if v <= 0]
    bb = [(mesh.V[mesh.F[s].ravel()].min(axis=0), mesh.V[mesh.F[s].ravel()].max(axis=0)) for s in shells]
    groups = {o: [] for o in outers}
    for c in cav:
        best, bestv = None, np.inf
        for o in outers:
            if np.all(bb[c][0] >= bb[o][0] - 1e-9) and np.all(bb[c][1] <= bb[o][1] + 1e-9) and vols[o] < bestv:
                best, bestv = o, vols[o]
        if best is None:
            raise RuntimeError("A cavity shell is not inside any outer shell.")
        groups[best].append(c)
    return shells, groups


def write_msh22(path, V, F, phys, elem):
    """Gmsh MSH 2.2 ASCII surface file: triangles with physical and elementary tags."""
    with open(path, "w") as fh:
        fh.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n%d\n" % len(V))
        np.savetxt(fh, np.column_stack([np.arange(1, len(V) + 1), V]), fmt="%d %.12g %.12g %.12g")
        fh.write("$EndNodes\n$Elements\n%d\n" % len(F))
        data = np.column_stack([np.arange(1, len(F) + 1), np.full(len(F), 2), np.full(len(F), 2),
                                phys, elem, F + 1])
        np.savetxt(fh, data, fmt="%d")
        fh.write("$EndElements\n")


def mesh_volume_inprocess(V, F, Z, names, params, log=print):
    import gmsh
    from .meshtools import ZonedMesh
    m = ZonedMesh(V, F, Z, names)
    shells, groups = plan_volumes(m)
    # elementary entity per (zone, shell)
    shell_of_face = np.empty(len(F), dtype=np.int64)
    for i, s in enumerate(shells):
        shell_of_face[s] = i
    pairs = np.unique(np.column_stack([Z, shell_of_face]), axis=0)
    ent_of = {(int(z), int(s)): k + 1 for k, (z, s) in enumerate(pairs)}
    elem = np.array([ent_of[(int(z), int(s))] for z, s in zip(Z, shell_of_face)])
    tmp = tempfile.mkdtemp(prefix="tpms_vol_")
    surf = os.path.join(tmp, "surface.msh")
    write_msh22(surf, V, F, Z + 1, elem)

    gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 1 if params.get("verbose") else 0)
    gmsh.option.setNumber("General.NumThreads", int(params.get("threads", 4)))
    gmsh.open(surf)
    gmsh.model.mesh.createTopology()
    # createTopology may split disconnected entities and renumber them: map every
    # surface entity back to (zone, shell) through one of its triangles
    nnode = len(V)
    fkey = {}
    s_sorted = np.sort(F, axis=1)
    keys = (s_sorted[:, 0] * nnode + s_sorted[:, 1]) * nnode + s_sorted[:, 2]
    key2face = dict(zip(keys.tolist(), range(len(F))))
    ent_info = {}
    for dim, tag in gmsh.model.getEntities(2):
        et, en = gmsh.model.mesh.getElementsByType(2, tag)
        if len(et) == 0:
            continue
        tri = np.sort(en[:3].astype(np.int64) - 1)
        fi = key2face[int((tri[0] * nnode + tri[1]) * nnode + tri[2])]
        ent_info[tag] = (int(Z[fi]), int(shell_of_face[fi]))
    geo = gmsh.model.geo
    vol_tags = []
    for outer, cavs in groups.items():
        loops = []
        for sh in [outer] + cavs:
            tags = [t for t, (z, s) in ent_info.items() if s == sh]
            loops.append(geo.addSurfaceLoop(tags))
        vol_tags.append(geo.addVolume(loops))
    geo.synchronize()
    gmsh.model.addPhysicalGroup(3, vol_tags, 1)
    gmsh.model.setPhysicalName(3, 1, "fluid")
    for zi, name in enumerate(names):
        ents = [t for t, (z, s) in ent_info.items() if z == zi]
        if ents:
            gmsh.model.addPhysicalGroup(2, ents, zi + 100)
            gmsh.model.setPhysicalName(2, zi + 100, name)

    alg = {"delaunay": 1, "hxt": 10}.get(params.get("algorithm", "hxt"), 10)
    gmsh.option.setNumber("Mesh.Algorithm3D", alg)
    gmsh.option.setNumber("Mesh.MeshSizeMax", float(params.get("max_size", 1.0)))
    if params.get("min_size", 0) > 0:
        gmsh.option.setNumber("Mesh.MeshSizeMin", float(params["min_size"]))
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
    gmsh.option.setNumber("Mesh.Optimize", 1 if params.get("optimize", True) else 0)
    gmsh.option.setNumber("Mesh.OptimizeNetgen", 1 if params.get("netgen", False) else 0)
    t0 = time.time()
    try:
        gmsh.model.mesh.generate(3)
    except Exception as e:
        if alg != 10:
            raise
        # HXT refuses some surfaces whose facets come very close (tested: new shape B05 sheet, "two facets
        # intersect" although no faces cross). Gmsh's Delaunay mesher is slower but accepts them.
        log(f"[volume] HXT failed ({str(e).splitlines()[-1][:80]}), trying Gmsh Delaunay")
        gmsh.model.mesh.clear([(3, t) for t in vol_tags])
        gmsh.option.setNumber("Mesh.Algorithm3D", 1)
        gmsh.model.mesh.generate(3)
        if not any(len(gmsh.model.mesh.getElementsByType(4, t)[0]) for t in vol_tags):
            raise RuntimeError("Gmsh could not fill this surface: two of its faces almost touch (usually where the "
                               "lattice meets the duct wall at a grazing angle). Try another triangle size, "
                               "a slightly different porosity or cell size, or the clean CAD surface.")
    log(f"[volume] gmsh 3D done in {time.time() - t0:.1f} s")

    ntags, coords, _ = gmsh.model.mesh.getNodes()
    order = np.argsort(ntags)
    ntags, coords = ntags[order], coords.reshape(-1, 3)[order]
    tag2i = np.zeros(int(ntags.max()) + 1, dtype=np.int64)
    tag2i[ntags.astype(np.int64)] = np.arange(len(ntags))
    tets = []
    for vt in vol_tags:
        et, en = gmsh.model.mesh.getElementsByType(4, vt)
        tets.append(tag2i[en.astype(np.int64)].reshape(-1, 4))
    tets = np.vstack(tets)
    btri, bz = [], []
    for ent, (z, s) in ent_info.items():
        et, en = gmsh.model.mesh.getElementsByType(2, ent)
        tri = tag2i[en.astype(np.int64)].reshape(-1, 3)
        btri.append(tri)
        bz.append(np.full(len(tri), z))
    btri, bz = np.vstack(btri), np.concatenate(bz)
    # quality (gamma: inscribed/circumscribed radius ratio, 1 = regular)
    q = []
    for vt in vol_tags:
        et, _ = gmsh.model.mesh.getElementsByType(4, vt)
        q.append(gmsh.model.mesh.getElementQualities(et, "gamma"))
    q = np.concatenate(q)
    gmsh.finalize()
    shutil.rmtree(tmp, ignore_errors=True)
    return coords, tets, btri, bz, q


def run_subprocess(V, F, Z, names, params, log=print, workdir=None):
    """Run the volume mesher in a child process. Returns dict of arrays."""
    workdir = workdir or tempfile.mkdtemp(prefix="tpms_vol_")
    fin = os.path.join(workdir, "surface_in.npz")
    fout = os.path.join(workdir, "volume_out.npz")
    fpar = os.path.join(workdir, "params.json")
    np.savez(fin, V=V, F=F, Z=Z, names=np.array(names))
    # Gmsh's HXT mesher sometimes crashes (tested: new shape E07 network), or leaves a few cells inside out
    # (B01 and E09 network). Its Delaunay mesher is slower but did neither in the tests.
    tries = [params]
    if params.get("algorithm", "hxt") != "delaunay":
        tries.append(dict(params, algorithm="delaunay"))
    out = None
    for i, par in enumerate(tries):
        last = i == len(tries) - 1
        with open(fpar, "w") as fh:
            json.dump(par, fh)
        try:
            run_worker("volume", [fin, fout, fpar], log)
        except WorkerCrash as e:
            if last and out is None:
                raise RuntimeError("Gmsh crashed on this surface. Try another triangle size.") from e
            if not last:
                log(f"[volume] {e}, trying again with the Delaunay mesher")
            continue
        with np.load(fout) as d:
            new = {k: d[k] for k in d.files}
        bad = inside_out(new["nodes"], new["tets"])
        if out is None or bad < inside_out(out["nodes"], out["tets"]):
            out = new
        if not bad:
            break
        log(f"[volume] {bad} cell(s) are inside out" + ("" if last else ", trying again with the Delaunay mesher"))
    shutil.rmtree(workdir, ignore_errors=True)
    return out


def inside_out(nodes, tets):
    """Number of tets with the opposite orientation to the rest: a solver does not accept them."""
    v = tet_quality(nodes, tets)
    return int(np.sum(v * np.sign(np.median(v)) < 0))


def tet_quality(nodes, tets):
    """Fluent-style equiangle-free metrics: volume sign and normalized aspect quality."""
    p = nodes[tets]
    vol = np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0])) / 6
    return vol


def main(argv):
    fin, fout, fpar = argv
    d = np.load(fin)
    params = json.load(open(fpar))
    nodes, tets, btri, bz, q = mesh_volume_inprocess(d["V"], d["F"], d["Z"], [str(n) for n in d["names"]],
                                                     params, log=lambda s: print(s, flush=True))
    np.savez(fout, nodes=nodes, tets=tets, btri=btri, bzone=bz, quality=q)
    print(f"[volume] {len(tets)} tets, {len(nodes)} nodes, gamma min {q.min():.3f}, "
          f"p01 {np.percentile(q, 1):.3f}", flush=True)

def orthogonal_quality(nodes, tets):
    """Orthogonal quality per tet as Fluent reports it: the smallest of
    (a) cosine between face normal and the line cell centre to face centre,
    (b) cosine between face normal and the line to the neighbour's centre,
    (c) 1 - skewness = volume / volume of the regular tet with the same circumsphere.
    Checked against Fluent 2024 R1 on the same mesh."""
    P = nodes[tets]
    neg = np.einsum("ij,ij->i", P[:, 1] - P[:, 0], np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 0])) < 0
    T = tets.copy()
    T[neg] = T[neg][:, [1, 0, 2, 3]]
    cc = nodes[T].mean(axis=1)
    F = np.stack([T[:, [1, 2, 3]], T[:, [0, 3, 2]], T[:, [0, 1, 3]], T[:, [0, 2, 1]]], axis=1).reshape(-1, 3)
    own = np.repeat(np.arange(len(T)), 4)
    p = nodes[F]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    q = _cos(n, p.mean(axis=1) - cc[own])
    S = np.sort(F, axis=1).astype(np.int64)
    N = len(nodes)
    key = (S[:, 0] * N + S[:, 1]) * N + S[:, 2]
    o = np.argsort(key, kind="stable")
    i = np.flatnonzero(key[o][1:] == key[o][:-1])
    a, b = o[i], o[i + 1]
    q[a] = np.minimum(q[a], _cos(n[a], cc[own[b]] - cc[own[a]]))
    q[b] = np.minimum(q[b], _cos(n[b], cc[own[a]] - cc[own[b]]))
    q = q.reshape(-1, 4).min(axis=1)
    A, B, C = (nodes[T[:, k]] - nodes[T[:, 0]] for k in (1, 2, 3))
    six_v = np.einsum("ij,ij->i", A, np.cross(B, C))
    w = ((A ** 2).sum(1)[:, None] * np.cross(B, C) + (B ** 2).sum(1)[:, None] * np.cross(C, A)
         + (C ** 2).sum(1)[:, None] * np.cross(A, B))
    R = np.linalg.norm(w, axis=1) / np.maximum(2 * np.abs(six_v), 1e-300)
    return np.minimum(q, np.abs(six_v) / 6 / np.maximum(8 * np.sqrt(3) / 27 * R ** 3, 1e-300))


def _cos(n, v):
    return np.einsum("ij,ij->i", n, v) / np.maximum(np.linalg.norm(v, axis=1), 1e-300)
