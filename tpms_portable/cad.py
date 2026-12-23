"""Clean CAD of a TPMS lattice and of the fluid around it: smooth B-spline faces, real solids, STEP.

1. cadpatch.py covers f = +t and f = -t (sheet) or f = c (network) with smooth patches.
2. Gmsh's CAD kernel (OpenCASCADE) cuts the lattice region with them: solid and fluid pieces.
3. Fluid = duct minus lattice. Both are checked by volume, then written as STEP (mm).
The fluid CAD can be surface-meshed with Gmsh (mesh_cad). Runs in a child process (worker.py).
"""
import json
import os
import sys
import time

import numpy as np

from . import cadpatch as cp
from .core import FILL_SHAPES, Project, get_region, level_at, sync_anchor, tpms_cell_coords, tpms_eval
from .newshapes import is_new
from .struts import is_strut


def say(*a):
    print(*a, flush=True)


def progress(f, msg):
    print(f"@progress {f:.3f} {msg}", flush=True)


def check_supported(p):
    if is_strut(p.tpms.kind):
        raise RuntimeError("Clean CAD is made for the TPMS lattices (gyroid, diamond, ...), not for strut "
                           "lattices. Use the STL or the surface mesh for those.")
    if p.shape.shape == "stl":
        raise RuntimeError("Clean CAD needs a basic lattice shape (tube, box, ring, sphere), not an STL.")


def level_functions(p, reg):
    """Functions G(P) whose zero sets bound the lattice."""
    tp = p.tpms

    def f_lev(P):
        x, y, z = P.T
        X, Y, Z, _ = tpms_cell_coords(tp, x, y, z)
        return tpms_eval(tp.kind, X, Y, Z, grad=False), level_at(tp, x, y, z, reg.L, reg.rad)
    if tp.form == "sheet":
        return [lambda P: np.subtract(*f_lev(P)), lambda P: np.add(*f_lev(P))]
    return [lambda P: np.subtract(*f_lev(P))]


def phase_value(p, reg, P):
    """Negative in the lattice solid, positive in the fluid (f units)."""
    G = level_functions(p, reg)
    return np.maximum(G[0](P), -G[1](P)) if len(G) == 2 else -G[0](P)


def outside_region(p, reg, inset, PC, step):
    """True for patches that lie completely outside the lattice region."""
    P = PC.reshape(len(PC), -1, 3)
    m = 0.1 * step
    out = np.zeros(len(PC), bool)
    s = p.shape.shape
    if s == "sphere":
        return np.all(np.linalg.norm(P - [0, 0, reg.L / 2], axis=2) > reg.hx - inset + m, axis=1)
    out |= np.all(P[:, :, 2] < -m, axis=1) | np.all(P[:, :, 2] > reg.L + m, axis=1)
    if s in ("cylinder", "annulus"):
        r = np.hypot(P[:, :, 0], P[:, :, 1])
        out |= np.all(r > reg.hx - inset + m, axis=1)
        if s == "annulus":
            out |= np.all(r < p.shape.inner_diameter / 2 + inset - m, axis=1)
    else:
        for a, h in ((0, reg.hx - inset), (1, reg.hy - inset)):
            out |= np.all(P[:, :, a] < -h - m, axis=1) | np.all(P[:, :, a] > h + m, axis=1)
    return out


def prism(o, p, reg, z0, z1, inset=0.0):
    """Solid with the cross-section of the lattice shape from z0 to z1."""
    s, L = p.shape.shape, z1 - z0
    if s in ("cylinder", "annulus"):
        c = o.addCylinder(0, 0, z0, 0, 0, L, reg.hx - inset)
        if s == "annulus":
            i = o.addCylinder(0, 0, z0, 0, 0, L, p.shape.inner_diameter / 2 + inset)
            return o.cut([(3, c)], [(3, i)])[0][0]
        return (3, c)
    hx, hy = reg.hx - inset, reg.hy - inset
    return (3, o.addBox(-hx, -hy, z0, 2 * hx, 2 * hy, L))


def region_solid(o, p, reg, inset, folder):
    if p.shape.shape == "sphere":
        # the kernel's own sphere has a pole and a seam, and the trim then gave a wrong piece:
        # use smooth patches for it too (within 1 um)
        r = reg.hx
        c = np.array([0, 0, reg.L / 2])
        G = lambda P: np.linalg.norm(P - c, axis=1) - r
        step = np.full(3, 2 * r / 6.3)
        res = cp.patches(G, c - 4.27 * step, c + 4.5 * step, step)
        f = os.path.join(folder, "_sphere.brep")
        cp.write_brep_body(f, [res], closed=True)
        v = [e for e in o.importShapes(f) if e[0] == 3]
        os.remove(f)
        if len(v) != 1 or abs(o.getMass(*v[0]) / reg.volume - 1) > 1e-4:
            raise TrimFailed("sphere body")
        return v[0]
    return prism(o, p, reg, 0.0, reg.L, inset)


def duct_solid(o, p, reg):
    d = p.domain
    if d.mode == "fill":
        return prism(o, p, reg, -d.inlet_ext, reg.L + d.outlet_ext), (-d.inlet_ext, reg.L + d.outlet_ext)
    z0, z1 = -d.upstream, reg.L + d.downstream
    if d.shape == "cylinder":
        return (3, o.addCylinder(0, 0, z0, 0, 0, z1 - z0, d.diameter / 2)), (z0, z1)
    return (3, o.addBox(-d.width / 2, -d.height / 2, z0, d.width, d.height, z1 - z0)), (z0, z1)


def classify(gm, p, reg, pieces):
    """Split trimmed pieces into lattice and fluid: step a little off one of the piece's own
    lattice faces, see which side is inside the piece, and evaluate the formula there."""
    solid, fluid = [], []
    t = (np.arange(6) + 0.5) / 6
    uv = np.stack(np.meshgrid(t, t, indexing="ij"), -1).reshape(-1, 2)
    d = 2e-3 * min(p.tpms.cell)

    def phase(v):
        faces = [f for f in gm.model.getBoundary([v], oriented=False) if gm.model.getType(*f) == "BSpline surface"]
        faces.sort(key=lambda f: -gm.model.occ.getMass(*f))
        for f in faces[:12]:
            for q in uv[np.argsort(np.abs(uv - 0.5).sum(axis=1))]:
                if not gm.model.isInside(2, f[1], q, parametric=True):
                    continue
                x = np.array(gm.model.getValue(2, f[1], q))
                n = np.array(gm.model.getNormal(f[1], q))
                for k in (d, -d):
                    if gm.model.isInside(3, v[1], x + k * n):
                        return float(phase_value(p, reg, (x + k * n)[None])[0])
                break
        return None
    for v in pieces:
        s = phase(v)
        if s is None:
            raise TrimFailed("a piece could not be sorted into lattice or fluid")
        (solid if s < 0 else fluid).append(v)
    return solid, fluid


def sampled_porosity(p, reg, inset, n=600000):
    """Porosity of the trimmed lattice region straight from the formula (random points, +/- 0.1 %)."""
    P = np.random.default_rng(3).random((n, 3)) * [2 * reg.hx, 2 * reg.hy, reg.L] - [reg.hx, reg.hy, 0]
    P = P[reg.field(P[:, 0], P[:, 1], P[:, 2], inset=inset) < 0]
    return float(np.mean(phase_value(p, reg, P) > 0))


def rotate_flow(o, tags, axis):
    """Internal flow axis z to x or y (cyclic, same as exporters.permute)."""
    if axis in ("x", "y") and tags:
        o.rotate(tags, 0, 0, 0, 1, 1, 1, 2 * np.pi / 3 * (1 if axis == "x" else -1))


def start_gmsh(threads):
    import gmsh
    gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", threads)
    gmsh.option.setNumber("Geometry.OCCParallel", 1)
    gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
    return gmsh


def build(p, folder, threads=4):
    """Write lattice.step / fluid.step (+ fluid.brep for meshing, edges.npz for display) and cad.json."""
    check_supported(p)
    sync_anchor(p)
    t0 = time.time()
    os.makedirs(folder, exist_ok=True)
    reg = get_region(p.shape)
    fill = p.domain.mode == "fill"
    if fill and p.shape.shape not in FILL_SHAPES:
        raise RuntimeError("A lattice that fills a duct needs a tube, ring or box shape.")
    inset = p.domain.gap if fill else 0.0
    cell = np.array(p.tpms.cell, float)
    if any(p.tpms.rotation):
        cell[:] = cell.min()
    lo, hi = np.array([-reg.hx, -reg.hy, 0.0]), np.array([reg.hx, reg.hy, reg.L])
    probes = []
    if is_new(p.tpms.kind):
        # the new shapes may change from cell to cell: test the layout all over the lattice
        span = np.maximum(hi - lo - 1.5 * cell, 0)
        probes = [lo + 0.1 * cell + span * np.array([a, b, c]) for a in (0, 1) for b in (0, 1) for c in (0, 0.5, 1)
                  if (a, b, c) != (0, 0, 0)]
    err = None
    for attempt in range(3):
        progress(0.03, "patch layout")
        shells, info = [], []
        for G in level_functions(p, reg):
            lay = cp.best_layout(G, lo + 0.1 * cell, cell, p.cad.tolerance, say, skip=attempt, probes=probes)
            step = cell / lay["n"]
            start = lo + 0.1 * cell + (np.array(lay["offset"]) - int(0.1 * lay["n"]) - 3) * step   # as tested
            r = cp.patches(G, start, hi + 2.5 * step, step)
            r = cp.subset(r, ~outside_region(p, reg, inset, r[6], float(step.min())))
            dev, rms = cp.deviation(G, r[6], 1e-4 * float(step.min()))
            jump, jmean = cp.normal_jump(r[1], r[3], r[4], r[6])
            if dev > 3 * p.cad.tolerance:
                say(f"[cad] layout {lay['n']} per cell is off by {dev:.3g} mm somewhere, trying another")
                err = f"patches deviate {dev:.3g} mm from the surface"
                break
            info.append(dict(patches=len(r[1]), per_cell=lay["n"], max_deviation_mm=dev, rms_deviation_mm=rms,
                             max_seam_angle_deg=jump, mean_seam_angle_deg=jmean))
            shells.append(r)
        else:
            n = sum(i["patches"] for i in info)
            say(f"[cad] {n} smooth patches, within {max(i['max_deviation_mm'] for i in info) * 1000:.2g} um of the "
                f"exact surface, seams up to {max(i['max_seam_angle_deg'] for i in info):.1f} deg")
            if n > p.cad.max_patches:
                raise RuntimeError(f"{n} patches is too many for a CAD file (limit {p.cad.max_patches}). Use larger "
                                   "cells or a shorter lattice.")
            if n > 9000:
                say("[cad] this many patches takes several minutes to trim")
            try:
                return _solids(p, reg, inset, shells, info, folder, threads, t0)
            except TrimFailed as e:
                err = str(e)
                say(f"[cad] trim {attempt + 1} failed ({err}), trying another layout")
    raise RuntimeError(f"Clean CAD failed: {err}. Change the porosity or cell size a little, or use the fast surface.")


class TrimFailed(RuntimeError):
    pass


def _duplicate_piece(o, pieces, mass, v_reg):
    """The kernel sometimes returns one solid too many: several of the true pieces put together.
    Return it, if without it the volumes add up and no face has more than two owners."""
    extra = sum(mass[e] for e in pieces) - v_reg
    if extra < 1e-4 * v_reg:
        return None
    faces = {e: [f for loop in o.getSurfaceLoops(e[1])[1] for f in set(np.abs(loop).tolist())] for e in pieces}
    for x in sorted(pieces, key=lambda e: abs(mass[e] - extra)):
        if abs(mass[x] - extra) > 1e-4 * v_reg:
            return None
        rest = [f for e in pieces if e != x for f in faces[e]]
        if set(faces[x]) <= set(rest) and np.unique(rest, return_counts=True)[1].max() <= 2:
            return x
    return None


def _solids(p, reg, inset, shells, info, folder, threads, t0):
    gm = start_gmsh(threads)
    try:
        o = gm.model.occ
        tool = os.path.join(folder, "_patches.brep")
        cp.write_brep_body(tool, shells)
        body = o.importShapes(tool)
        os.remove(tool)
        if len(body) != 1:
            raise TrimFailed("patches were not read as one body")
        box = region_solid(o, p, reg, inset, folder)
        v_reg = o.getMass(*box)
        progress(0.15, "trim the patches to the shape (longest step)")
        out, _ = o.fragment([box], body)
        pieces = [e for e in out if e[0] == 3]
        mass = {e: o.getMass(*e) for e in pieces}
        # the kernel can leave empty pieces (zero volume) behind: not bodies, ignore them
        empty = [e for e in pieces if abs(mass[e]) < 1e-8 * v_reg]
        pieces = [e for e in pieces if e not in empty]
        extra = _duplicate_piece(o, pieces, mass, v_reg)
        if extra:
            o.remove([extra])                          # only the solid, its faces belong to the true pieces
            pieces.remove(extra)
            del mass[extra]
        if not pieces or abs(sum(mass.values()) / v_reg - 1) > 1e-4 or min(mass[e] for e in pieces) <= 0:
            raise TrimFailed(f"pieces add up to {sum(mass.values()):.7g} of {v_reg:.7g} mm3, smallest {min(mass.values(), default=0):.3g}")
        o.synchronize()
        progress(0.6, "lattice solid")
        if len(pieces) < 2:
            raise TrimFailed("no lattice solid found")
        solid, _ = classify(gm, p, reg, pieces)
        want = sampled_porosity(p, reg, inset)
        got = 1 - sum(mass[s] for s in solid) / v_reg
        if abs(got - want) > 0.005:
            raise TrimFailed(f"porosity {got:.4f}, but the formula gives {want:.4f}")
        small = 1e-3 * float(np.prod(p.tpms.cell))
        drop = [s for s in solid if mass[s] < small]
        solid = [s for s in solid if mass[s] >= small]
        if not solid:
            raise TrimFailed("no lattice solid found")
        o.remove([e for e in pieces + empty if e not in solid], recursive=True)
        v_sol = sum(mass[s] for s in solid)
        duct, (z0, z1) = duct_solid(o, p, reg)
        v_duct = o.getMass(*duct)
        progress(0.65, "fluid = duct minus lattice")
        cut, _ = o.cut([duct], solid, removeTool=False)
        fl = {e: o.getMass(*e) for e in cut if e[0] == 3}
        if abs((sum(fl.values()) + v_sol) / v_duct - 1) > 1e-4:
            raise TrimFailed(f"fluid + lattice = {sum(fl.values()) + v_sol:.6g}, duct = {v_duct:.6g} mm3")
        o.synchronize()
        # fluid that reaches neither end is a closed pocket: not part of the flow
        keep = []
        for e in fl:
            b = gm.model.getBoundingBox(*e)
            if b[2] < z0 + 1e-3 or b[5] > z1 - 1e-3:
                keep.append(e)
        pockets = [e for e in fl if e not in keep]
        if pockets:
            o.remove(pockets, recursive=True)
        o.synchronize()
        say(f"[cad] lattice {v_sol:.2f} mm3 in {len(solid)} solid(s), fluid {sum(fl[e] for e in keep):.2f} mm3 in "
            f"{len(keep)}" + (f", {len(pockets)} closed pocket(s) of {sum(fl[e] for e in pockets):.3g} mm3 left out"
                              if pockets else "") + (f", {len(drop)} loose bit(s) left out" if drop else ""))
        if len(solid) > 1:
            say(f"[warn] this lattice is {len(solid)} separate solids (not connected to each other), see the Lattice "
                "view. A lower porosity joins them.")
        progress(0.8, "writing STEP")
        _save_edges(gm, solid, os.path.join(folder, "edges.npz"))
        types = {}
        for f in gm.model.getBoundary(solid, combined=False, oriented=False):
            t = gm.model.getType(*f)
            types[t] = types.get(t, 0) + 1
        axis = p.export_axis
        files = {}
        _write_only(gm, keep, os.path.join(folder, "fluid.brep"))
        rotate_flow(o, solid + keep, axis)
        o.synchronize()
        if p.cad.lattice:
            files["lattice"] = _write_only(gm, solid, os.path.join(folder, "lattice.step"))
        if p.cad.fluid:
            files["fluid"] = _write_only(gm, keep, os.path.join(folder, "fluid.step"))
        # read back what was written
        progress(0.92, "reading the STEP files back")
        check = {}
        for k, vol in (("lattice", v_sol), ("fluid", sum(fl[e] for e in keep))):
            if k in files:
                gm.clear()
                back = [e for e in gm.model.occ.importShapes(files[k]) if e[0] == 3]
                got = sum(gm.model.occ.getMass(*e) for e in back)
                check[k] = dict(solids=len(back), volume_mm3=got, ok=bool(abs(got / vol - 1) < 1e-4))
                if not check[k]["ok"]:
                    raise TrimFailed(f"{k}.step reads back with {got:.6g} instead of {vol:.6g} mm3")
        res = dict(files=files, patches=info, faces=types, region_volume_mm3=v_reg, lattice_volume_mm3=v_sol,
                   fluid_volume_mm3=sum(fl[e] for e in keep), porosity=1 - v_sol / v_reg, porosity_formula=want, lattice_solids=len(solid),
                   fluid_solids=len(keep), closed_pockets_left_out=len(pockets),
                   closed_pocket_volume_mm3=float(sum(fl[e] for e in pockets)), read_back=check,
                   time_s=time.time() - t0)
        with open(os.path.join(folder, "cad.json"), "w") as fh:
            json.dump(res, fh, indent=2)
        say(f"[cad] porosity {res['porosity']:.4f} (formula {want:.4f}), STEP files read back with the same volume, {res['time_s']:.0f} s")
        progress(1.0, "done")
        return res
    finally:
        gm.finalize()


def _write_only(gm, tags, path):
    """Write some solids of the model. Gmsh writes the whole model, so go through a copy."""
    o = gm.model.occ
    name = gm.model.getCurrent()
    tmp = path + ".tmp.brep"
    others = [e for e in o.getEntities(3) if e not in tags]
    if not others and path.endswith(".brep"):
        gm.write(path)
        return path
    gm.write(tmp)
    order = sorted(o.getEntities(3))
    gm.model.add("export")
    gm.model.setCurrent("export")
    new = sorted(e for e in o.importShapes(tmp) if e[0] == 3)
    if len(new) != len(order):
        raise TrimFailed("export copy lost a solid")
    kill = [n for n, e in zip(new, order) if e not in tags]
    if kill:
        o.remove(kill, recursive=True)
    o.synchronize()
    for i, e in enumerate(o.getEntities(3)):
        gm.model.setEntityName(3, e[1], os.path.splitext(os.path.basename(path))[0] + (f"_{i + 1}" if i else ""))
    gm.write(path)
    gm.model.remove()
    gm.model.setCurrent(name)
    os.remove(tmp)
    return path


def _save_edges(gm, solids, path, n=6):
    """Points along every CAD edge of the lattice, to draw the faces in the viewer."""
    faces = gm.model.getBoundary(solids, combined=False, oriented=False)
    curves = {abs(c[1]) for c in gm.model.getBoundary(faces, combined=False, oriented=False)}
    L = []
    for c in curves:
        a, b = gm.model.getParametrizationBounds(1, c)
        L.append(np.array(gm.model.getValue(1, c, np.linspace(a[0], b[0], n))).reshape(n, 3))
    np.savez(path, lines=np.array(L, dtype=np.float32))


def mesh_cad(p, folder, out, size, threads=4):
    """Surface mesh of fluid.brep with Gmsh, zoned like the fast surface."""
    gm = start_gmsh(threads)
    try:
        reg = get_region(p.shape)
        d = p.domain
        fill = d.mode == "fill"
        z0, z1 = (-d.inlet_ext, reg.L + d.outlet_ext) if fill else (-d.upstream, reg.L + d.downstream)
        progress(0.05, "reading the CAD")
        gm.model.occ.importShapes(os.path.join(folder, "fluid.brep"))
        gm.model.occ.synchronize()
        far = max(d.surface_size, size)
        F = gm.model.mesh.field
        b = F.add("Box")
        m = 2 * size
        for k, v in dict(VIn=size, VOut=far, Thickness=8 * far, XMin=-reg.hx - m, XMax=reg.hx + m, YMin=-reg.hy - m,
                         YMax=reg.hy + m, ZMin=-m, ZMax=reg.L + m).items():
            F.setNumber(b, k, v)
        F.setAsBackgroundMesh(b)
        for k in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature"):
            gm.option.setNumber("Mesh." + k, 0)
        gm.option.setNumber("Mesh.Algorithm", 6)
        progress(0.15, "surface mesh")
        gm.model.mesh.generate(2)
        progress(0.8, "zones")
        tags, xyz, _ = gm.model.mesh.getNodes()
        idx = np.zeros(int(tags.max()) + 1, dtype=np.int64)
        idx[tags.astype(np.int64)] = np.arange(len(tags))
        V = xyz.reshape(-1, 3)
        if fill:
            names = ["inlet", "outlet", "wall_domain", "wall_lattice"]
            side = lambda Q: [(np.abs(reg.lateral(Q[:, 0], Q[:, 1])) < 1e-4, 2)]
        elif d.shape == "cylinder":
            names = ["inlet", "outlet", "side", "wall_lattice"]
            side = lambda Q: [(np.abs(np.hypot(Q[:, 0], Q[:, 1]) - d.diameter / 2) < 1e-4, 2)]
        else:
            names = ["inlet", "outlet", "side_xmin", "side_xmax", "side_ymin", "side_ymax", "wall_lattice"]
            side = lambda Q: [(np.abs(Q[:, a] - s * w / 2) < 1e-4, 2 + 2 * a + (s > 0))
                              for a, w in ((0, d.width), (1, d.height)) for s in (-1, 1)]
        lat = len(names) - 1
        Fs, Zs = [], []
        for vol in gm.model.getEntities(3):
            for dim, t in gm.model.getBoundary([vol], oriented=True):
                _, en = gm.model.mesh.getElementsByType(2, abs(t))
                T = idx[en.astype(np.int64)].reshape(-1, 3)
                if not len(T):
                    continue
                if t < 0:
                    T = T[:, ::-1]
                Q = V[np.unique(T)]
                z = lat
                if gm.model.getType(2, abs(t)) not in ("BSpline surface", "Bezier surface"):
                    for ok, k in [(np.abs(Q[:, 2] - z0) < 1e-4, 0), (np.abs(Q[:, 2] - z1) < 1e-4, 1)] + side(Q):
                        if np.all(ok):
                            z = k
                            break
                Fs.append(T)
                Zs.append(np.full(len(T), z))
        np.savez(out, V=V, F=np.vstack(Fs), Z=np.concatenate(Zs), names=np.array(names))
        progress(1.0, "done")
    finally:
        gm.finalize()


def main(argv):
    """build <project.json> <folder>   |   mesh <project.json> <folder> <out.npz> <size>"""
    p = Project.load(argv[1])
    try:
        if argv[0] == "build":
            build(p, argv[2], p.volume.threads)
        else:
            mesh_cad(p, argv[2], argv[3], float(argv[4]), p.volume.threads)
    except Exception as e:
        if os.environ.get("TPMS_DEBUG"):
            raise
        say(f"Error: {e}")
        sys.exit(1)
