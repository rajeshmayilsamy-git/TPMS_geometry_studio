"""The steps of the program. Used by the window (app.py) and the command line (cli.py).

geometry -> (clean CAD) -> surface mesh (fast | cad | fluent) -> volume mesh (Gmsh | Fluent Meshing)
"""
import copy
import gc
import glob
import json
import os
import shutil
import tempfile
import time

import numpy as np

from . import exporters as ex
from . import fluent_io as fio
from .core import Project, build_geometry, get_region
from .edition import FOLDER, GEOMETRY_ONLY
from .meshtools import ZonedMesh, collapse_bad_triangles, find_self_intersections, funique, triangle_quality
from .volume import inside_out, orthogonal_quality, run_subprocess
from .worker import run_worker, stop_workers

SURFACE_METHODS = {"fast": "Fast (voxel surface, no extra software)",
                   "cad": "Gmsh on the clean CAD (exact shape)",
                   "fluent": "Fluent Meshing (uniform remesh)"}
MESH_TYPES = {"tet": "Gmsh: tetrahedra",
              "fm-poly": "Fluent: polyhedra + prism layers",
              "fm-polyhex": "Fluent: poly-hexcore + prism layers"}
# Fluent tets + prisms are left out on purpose: minimum orthogonal quality 0.001 in three tests, where the
# lattice meets the wall. Poly gave 0.03 to 0.11, so it is the better choice whenever Fluent is there.
FM_FILL = {"fm-poly": "poly", "fm-polyhex": "poly-hexcore"}
# Prism layers can be crushed flat in the thin wedge where the lattice meets the wall (quality 0), and Fluent's own
# repair does not help (tested). Then the mesh is made again: (triangle size factor, most prism layers), in this order.
# Tested on 42 network shapes at 0.3 mm and 3 layers: 30 work at once, 9 with finer triangles, 3 with fewer layers.
FM_RETRY = ((0.9, None), (1.0, 1), (0.9, 1), (0.8, 1), (0.9, 0))


def fm_good(check):
    """True when a Fluent mesh is fit to solve."""
    return not (check["failed"] or check["left_handed"] or (check["min_oq"] is not None and check["min_oq"] < 0.01))


def drop_old_reads():
    """Remove the copies that _load_case could not delete earlier because the file was still open."""
    for d in glob.glob(os.path.join(tempfile.gettempdir(), "tpms_cas_*")):
        try:
            if time.time() - os.path.getmtime(d) > 60:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


def default_folder():
    docs = os.path.join(os.path.expanduser("~"), "Documents")
    return os.path.join(docs if os.path.isdir(docs) else os.path.expanduser("~"), FOLDER)


def no_progress(f, m=""):
    pass


class Session:
    def __init__(self, project=None, folder=None, log=print):
        self.p = project or Project()
        self.folder = os.path.abspath(folder or default_folder())
        self.log = log
        self.clear()

    def clear(self):
        self.geo = self.cad = self.surface = self.vol = None
        self.surface_info, self.vol_stats = {}, {}
        self.fm_used = self._before = None

    def _undo_retry(self):
        """Back to the surface of the user's own settings, if a Fluent retry replaced it by a finer one."""
        if self._before:
            self.geo, self.surface, self.surface_info = self._before
        self.fm_used = self._before = None

    def sub(self, name):
        d = os.path.join(self.folder, name)
        os.makedirs(d, exist_ok=True)
        return d

    def stop(self):
        self.stopped = True
        return bool(fio.stop_active(self.log)) | stop_workers()

    def fluent(self):
        exe = fio.find_fluent(self.p.fluent.fluent_root)
        if not exe:
            raise RuntimeError("Ansys Fluent was not found on this computer. Use the Gmsh options, or set the "
                               "Ansys folder in the Settings.")
        return exe

    # ------------------------------------------------------------------ 1 geometry
    def generate(self, progress=no_progress):
        self.clear()
        self.geo = build_geometry(self.p, log=self.log, progress=progress)
        self.surface = self.geo.fluid
        self._surface_info("fast")
        return self.geo

    # ------------------------------------------------------------------ 2 clean CAD
    def make_cad(self, progress=no_progress):
        folder = self.sub("cad")
        for f in ("lattice.step", "fluid.step", "fluid.brep", "cad.json", "edges.npz"):
            if os.path.exists(os.path.join(folder, f)):
                os.remove(os.path.join(folder, f))
        pj = os.path.join(folder, "project.json")
        self.p.save(pj)
        run_worker("cad", ["build", pj, folder], self.log, progress)
        with open(os.path.join(folder, "cad.json")) as fh:
            self.cad = json.load(fh)
        with np.load(os.path.join(folder, "edges.npz")) as d:
            self.cad["edges"] = d["lines"]
        self.cad["folder"] = folder
        return self.cad

    # ------------------------------------------------------------------ 3 surface mesh
    def make_surface(self, progress=no_progress):
        if self.geo is None:
            raise RuntimeError("Build the geometry first.")
        sp = self.p.surface
        self.vol = None
        self._undo_retry()
        if sp.method == "fast":
            self.surface = self.geo.fluid
        elif sp.method == "cad":
            if self.cad is None:
                self.make_cad(lambda f, m="": progress(0.6 * f, "CAD: " + m))
            self.surface = self._cad_surface(progress)
        else:
            self.surface = self._fluent_surface(progress)
        return self._surface_info(sp.method)

    def _surface_info(self, method):
        m = self.surface
        chk = m.check()
        amin, ar, skew = triangle_quality(m)
        n_self = len(find_self_intersections(m))
        self.surface_info = dict(method=method, triangles=len(m.F), watertight=bool(chk["watertight"]),
                                 consistent=bool(chk["consistent"]), self_intersections=int(n_self),
                                 volume_mm3=chk["volume"], min_angle_deg=float(amin.min()),
                                 min_angle_p1=float(np.percentile(amin, 1)), max_skewness=float(skew.max()),
                                 zones={n: int(np.sum(m.Z == i)) for i, n in enumerate(m.names)})
        self.log(f"[surface] {len(m.F):,} triangles, watertight: {chk['watertight']}, crossing faces: {n_self}, "
                 f"smallest angle {amin.min():.1f} deg (99 % above {np.percentile(amin, 1):.0f} deg)")
        if not (chk["watertight"] and chk["consistent"]):
            raise RuntimeError("This surface is not closed, so it cannot be volume meshed. Try another triangle size "
                               "or the fast surface.")
        return self.surface_info

    def _cad_surface(self, progress):
        folder = self.cad["folder"]
        out = os.path.join(folder, "surface.npz")
        pj = os.path.join(folder, "project.json")
        self.p.save(pj)
        run_worker("cad", ["mesh", pj, folder, out, f"{self.p.surface.size:g}"], self.log,
                   lambda f, m="": progress(0.6 + 0.3 * f, m))
        with np.load(out) as d:
            m = ZonedMesh(d["V"], d["F"], d["Z"], [str(n) for n in d["names"]])
        os.remove(out)
        m.compact()
        m.orient(["inlet", "outlet"])
        progress(0.92, "sliver cleanup")
        # the wall cuts some CAD faces into slivers: collapse them, keep walls and sharp duct corners
        lat = m.zone_id("wall_lattice")
        wall = np.zeros(len(m.V), bool)
        wall[funique(m.F[m.Z != lat])] = True
        box = self.p.shape.shape in ("cube", "cuboid") if self.p.domain.mode == "fill" else self.p.domain.shape == "box"
        fixed = np.zeros(len(m.V), bool)
        if box:
            lo, hi = m.V.min(axis=0), m.V.max(axis=0)
            fixed = np.sum((np.abs(m.V - lo) < 1e-6) | (np.abs(m.V - hi) < 1e-6), axis=1) >= 2
        before = m.signed_volume()
        collapse_bad_triangles(m, fixed, wall=wall, passes=6, log=self.log)
        want = self.cad["fluid_volume_mm3"]
        self.log(f"[surface] volume {m.signed_volume():.2f} mm3, CAD {want:.2f} mm3 "
                 f"({100 * (m.signed_volume() / want - 1):+.3f} %, before cleanup {100 * (before / want - 1):+.3f} %)")
        return m

    def _fluent_surface(self, progress):
        exe = self.fluent()
        fp, sp = self.p.fluent, self.p.surface
        folder = self.sub("fluent_surface")
        k = 1e-3 if fp.units == "m" else 1.0
        src, dst = os.path.join(folder, "surface_in.msh"), os.path.join(folder, "surface_out.msh")
        if os.path.exists(dst):
            os.remove(dst)
        fio.write_fluent_surface(src, self.geo.fluid, bc=self.bc_map(), scale=k, log=self.log)
        jou = os.path.join(folder, "remesh.jou")
        with open(jou, "w") as fh:
            fh.write(fio.fluent_remesh_journal("surface_in.msh", "surface_out.msh", sp.size,
                                               fp.fm_feature_angle, fp.units))
        progress(0.2, "Fluent Meshing: remesh")
        _, lines = fio.run_fluent_batch(exe, jou, meshing=True, processes=fp.fm_processes, log=self.log, cwd=folder)
        if not os.path.exists(dst):
            raise RuntimeError("Fluent Meshing did not write the surface. See the log.")
        progress(0.9, "reading the surface back")
        m = fio.read_fluent_surface(dst, self.geo.fluid.names, 1 / k)
        return m.orient(["inlet", "outlet"])

    # ------------------------------------------------------------------ 4 volume mesh
    def volume_mesh(self, progress=no_progress):
        if self.surface is None:
            raise RuntimeError("Build the geometry first.")
        t0 = time.time()
        self._undo_retry()
        mt = self.p.volume.mesh_type
        if mt == "tet":
            progress(0.1, "Gmsh: tetrahedra")
            m, vp = self.surface, self.p.volume
            d = run_subprocess(m.V, m.F, m.Z, m.names,
                               dict(max_size=vp.max_size, min_size=vp.min_size, algorithm=vp.algorithm,
                                    optimize=vp.optimize, netgen=vp.netgen, threads=vp.threads), log=self.log)
            self.vol = dict(kind="tet", nodes=d["nodes"], cells=d["tets"], bfaces=d["btri"], bzone=d["bzone"],
                            names=np.array(m.names), quality=d["quality"])
        elif mt in FM_FILL:
            self._fluent_retry(FM_FILL[mt], progress)
        else:
            raise ValueError(f"unknown mesh type {mt}")
        self.vol_stats = self._stats(time.time() - t0)
        self.log(f"[volume] {self.vol_stats['summary']}")
        return self.vol

    def _fluent_retry(self, fill, progress):
        """Fluent mesh with the user's settings. If it is not fit to solve, try finer triangles and fewer prism layers.
        The settings themselves stay as they are; self.fm_used says what was used."""
        self.fluent()                                 # a missing Fluent is not a reason to retry
        h, layers = self.p.mesh.h, self.p.fluent.fm_layers
        tries = [(1.0, layers)]
        for f, most in FM_RETRY:
            t = (f, layers if most is None else min(layers, most))
            # finer triangles only for the fast surface: the other two have their own triangle size
            if t not in tries and (f == 1.0 or self.surface_info.get("method") == "fast"):
                tries.append(t)
        user = (self.geo, self.surface, self.surface_info)
        best, error, made = None, None, {1.0: user}
        for n, (f, nl) in enumerate(tries):
            what = f"triangles {h * f:.3g} mm, {nl} prism layer{'' if nl == 1 else 's'}"
            head = f"try {n + 1} of {len(tries)}: " if n else ""
            if n:
                self.log(f"[volume] The mesh was not fit to solve. Try {n + 1} of {len(tries)}: {what}")
            try:
                if f not in made:
                    p = copy.deepcopy(self.p)
                    p.mesh.h = h * f
                    geo = build_geometry(p, log=self.log)
                    self.geo, self.surface = geo, geo.fluid
                    self._surface_info("fast")
                    made[f] = (self.geo, self.surface, self.surface_info)
                self.geo, self.surface, self.surface_info = made[f]
                self.fm_used = dict(triangle_size_mm=h * f, prism_layers=nl, tries=n + 1, asked_size_mm=h,
                                    asked_layers=layers)
                if n and getattr(self, "stopped", False):     # Stop pressed while the surface was being built
                    raise RuntimeError("Stopped.")
                self._fluent_volume(fill, lambda x, m="", head=head: progress(x, head + m))
            except (RuntimeError, ValueError, MemoryError) as e:
                if getattr(self, "stopped", False) or str(e) == fio.LICENSE_HELP:
                    self.vol = None
                    self.geo, self.surface, self.surface_info = user
                    self.fm_used = None
                    raise
                self.log(f"[volume] {e}")
                error = error or e
                continue
            c = self.vol["check"]
            score = (fm_good(c), not c["failed"], c["min_oq"] or 0.0)
            if best is None or score > best[0]:
                keep = os.path.join(self.folder, "fluent_volume", "best.cas.h5")
                shutil.copy2(self.vol["case"], keep)
                best = (score, self.vol, made[f], self.fm_used, keep)
            if score[0]:
                break
        if best is None:
            self.vol = None
            self.geo, self.surface, self.surface_info = user
            self.fm_used = None
            raise error
        _, self.vol, (self.geo, self.surface, self.surface_info), self.fm_used, keep = best
        os.replace(keep, self.vol["case"])
        self._before = user if self.geo is not user[0] else None
        self.fm_used["good"] = best[0][0]
        self.fm_used["tries"] = n + 1

    def _fluent_volume(self, fill, progress):
        exe = self.fluent()
        fp = self.p.fluent
        fp.fm_fill = fill
        folder = self.sub("fluent_volume")
        files = self.write_fluent_meshing(folder)
        if os.path.exists(files["out"]):
            os.remove(files["out"])                  # else Fluent stops at an 'OK to overwrite?' prompt
        progress(0.1, "Fluent Meshing")
        _, lines = fio.run_fluent_batch(exe, files["journal"], meshing=True, processes=fp.fm_processes,
                                        log=self.log, cwd=folder)
        if not os.path.exists(files["out"]):
            raise RuntimeError("Fluent Meshing did not write a volume mesh. See the log. Fewer prism layers or a "
                               "finer surface often helps.")
        if any("scope for the scoped prism is empty" in l.lower() for l in lines):
            raise RuntimeError("Fluent Meshing made no prism layers on some walls. See the log.")
        progress(0.75, "mesh check in the Fluent solver")
        case = os.path.join(folder, "fluid_volume.cas.h5")
        if os.path.exists(case):
            os.remove(case)
        jou = os.path.join(folder, "check.jou")
        with open(jou, "w") as fh:
            fh.write(fio.fluent_solver_journal(os.path.basename(files["out"]), os.path.basename(case)))
        _, lines = fio.run_fluent_batch(exe, jou, meshing=False, processes=1, log=self.log, cwd=folder)
        if not os.path.exists(case):
            raise RuntimeError("The Fluent solver could not read the mesh. See the log.")
        progress(0.95, "loading the mesh")
        self._load_case(case, lines, fill)

    def _load_case(self, case, lines, fill):
        import pyvista as pv
        drop_old_reads()
        tmpd = tempfile.mkdtemp(prefix="tpms_cas_")
        tmp = os.path.join(tmpd, f"read_{int(time.time() * 1000)}.cas.h5")      # HDF5 caches by file name
        shutil.copy2(case, tmp)
        mb = pv.read(tmp)
        grid = mb.combine() if isinstance(mb, pv.MultiBlock) else mb
        if not isinstance(grid, pv.UnstructuredGrid):
            grid = pv.UnstructuredGrid(grid)
        del mb
        gc.collect()                                  # else the reader keeps the file open and it stays in the temp folder
        shutil.rmtree(tmpd, ignore_errors=True)
        if self.p.fluent.units == "m":
            grid.points = np.asarray(grid.points) * 1000.0
        self.vol = dict(kind="fluent", grid=grid, case=case, fill=fill, check=fio.read_check(lines))

    def _stats(self, dt):
        v = self.vol
        want = self.surface.signed_volume()
        if v["kind"] == "tet":
            q, P = v["quality"], v["nodes"][v["cells"]]
            got = float(np.abs(np.einsum("ij,ij->i", P[:, 1] - P[:, 0],
                                         np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 0]))).sum() / 6)
            oq = orthogonal_quality(v["nodes"], v["cells"])
            low = int(np.sum(oq < 0.01))
            st = dict(engine="Gmsh", cells=len(v["cells"]), nodes=len(v["nodes"]), gamma_min=float(q.min()),
                      min_orthogonal_quality=float(oq.min()), orthogonal_quality_p1=float(np.percentile(oq, 1)),
                      cells_below_0_01=low, volume_error_pct=100 * (got / want - 1))
            st["summary"] = (f"{len(v['cells']):,} tetrahedra, min orthogonal quality {oq.min():.4f} (Fluent's measure), "
                             f"99 % above {np.percentile(oq, 1):.2f}, volume {st['volume_error_pct']:+.3f} %")
            st["cells_inside_out"] = inside_out(v["nodes"], v["cells"])
            if st["cells_inside_out"]:
                st["warning"] = (f"{st['cells_inside_out']} cell(s) are inside out: this mesh is not fit to solve. "
                                 "Try another triangle size.")
            elif low:
                st["warning"] = (f"{low} flat cell(s) below 0.01 where the lattice meets the wall. In Fluent, convert "
                                 "the mesh to polyhedra first: /mesh/polyhedra/convert-domain")
        else:
            names = {10: "tetrahedra", 12: "hexahedra", 13: "prisms", 14: "pyramids", 42: "polyhedra"}
            ct = np.asarray(v["grid"].celltypes)
            by = {names.get(int(t), str(int(t))): int(np.sum(ct == t)) for t in np.unique(ct)}
            c = v["check"]
            k = 1e9 if self.p.fluent.units == "m" else 1.0
            err = 100 * (c["volume"] * k / want - 1) if c["volume"] else None
            st = dict(engine="Fluent", cells=int(v["grid"].n_cells), by_type=by, min_orthogonal_quality=c["min_oq"],
                      left_handed_faces=c["left_handed"], check_failed=c["failed"], volume_error_pct=err)
            st["summary"] = (f"{v['grid'].n_cells:,} cells ({', '.join(f'{n} {k}' for k, n in by.items())}), min "
                             f"orthogonal quality {c['min_oq']}" + (f", volume {err:+.3f} %" if err is not None else ""))
            u = self.fm_used
            if u:
                st["used"] = u
                if u["tries"] > 1 and u["good"]:
                    st["note"] = (f"your settings ({u['asked_size_mm']:.3g} mm triangles, {u['asked_layers']} prism layers) "
                                  f"gave a mesh that is not fit to solve. This mesh has {u['triangle_size_mm']:.3g} mm "
                                  f"triangles and {u['prism_layers']} prism layer(s) (try {u['tries']}).")
                    if u["prism_layers"] < u["asked_layers"]:
                        st["note"] += (" With fewer layers the flow near the walls is less exact: be careful with heat "
                                       "transfer or fast flow.")
                    self.log("[volume] Note: " + st["note"])
            if not fm_good(c):
                st["warning"] = ("This mesh is not fit to solve (failed check or orthogonal quality below 0.01). "
                                 "Use a finer surface or fewer prism layers.")
                if u and u["tries"] > 1:
                    st["warning"] = (f"None of {u['tries']} tries gave a mesh that is fit to solve; this is the best one. "
                                     "Use the Gmsh mesh, or another porosity or cell size.")
                self.log("[warn] " + st["warning"])
        st["time_s"] = float(dt)
        return st

    # ------------------------------------------------------------------ 5 export
    def bc_map(self):
        names = self.geo.fluid.names if self.geo else []
        return {n: self.p.fluent.bc.get(n, fio.default_bc(n)) for n in names}

    def _scale(self):
        return 1e-3 if self.p.fluent.units == "m" else 1.0

    def _turned(self, mesh):
        m = mesh.copy()
        m.V = ex.permute(m.V, self.p.export_axis)
        return m

    def write_fluent_meshing(self, folder):
        """Surface + journal so the same mesh can be made on a computer that has Fluent."""
        os.makedirs(folder, exist_ok=True)
        fp = copy.copy(self.p.fluent)
        if self.fm_used:
            fp.fm_layers = self.fm_used["prism_layers"]
        m = self._turned(self.surface)
        fio.write_fluent_surface(os.path.join(folder, "fluid_surface.msh"), m, bc=self.bc_map(),
                                 scale=self._scale(), log=self.log)
        out = os.path.join(folder, "fluid_volume.msh.h5")
        jou = os.path.join(folder, "fluent_meshing.jou")
        with open(jou, "w") as fh:
            fh.write(fio.fluent_meshing_journal("fluid_surface.msh", "fluid_volume.msh.h5", fp, m.used_zones(),
                                                fio.fluid_material_points(m), units=fp.units))
        return dict(journal=jou, out=out)

    EXPORTS = {"stl": "STL: fluid, lattice, print body",
               "zones": "Surface mesh, named zones (Fluent .msh, STL, NASTRAN)",
               "volume": "Volume mesh (Fluent .msh or .cas.h5, VTU)",
               "fluent_kit": "Fluent Meshing kit (surface + journal)",
               "report": "Report + project"}

    def export(self, items=None):
        if self.geo is None:
            raise RuntimeError("Build the geometry first.")
        items = list(items or (["stl", "report"] if GEOMETRY_ONLY else self.EXPORTS))
        ax, out = self.p.export_axis, []
        m = self.surface
        if "stl" in items:
            d = self.sub("stl")
            out.append(ex.export_stl(m, os.path.join(d, "fluid.stl"), ax))
            out.append(ex.export_stl(self.geo.lattice, os.path.join(d, "lattice.stl"), ax))
            for n, s in self.geo.solids.items():
                if n != "lattice":
                    out.append(ex.export_stl(s, os.path.join(d, f"print_{n}.stl"), ax))
        if "zones" in items:
            d = self.sub("surface_mesh")
            pth = os.path.join(d, "fluid_surface.msh")
            fio.write_fluent_surface(pth, self._turned(m), bc=self.bc_map(), scale=self._scale(), log=lambda s: None)
            out += [pth, ex.export_named_ascii_stl(m, os.path.join(d, "fluid_surface_named.stl"), ax),
                    ex.export_nastran(m, os.path.join(d, "fluid_surface.nas"), ax)]
        if "volume" in items and self.vol is not None:
            d = self.sub("volume_mesh")
            if self.vol["kind"] == "tet":
                pth = os.path.join(d, "fluid_volume.msh")
                v = self.vol
                fio.write_fluent_volume(pth, ex.permute(v["nodes"], ax), v["cells"], v["bfaces"], v["bzone"],
                                        [str(n) for n in v["names"]], bc=self.bc_map(), scale=self._scale(),
                                        log=lambda s: None)
                out += [pth, ex.export_vtu(v, os.path.join(d, "fluid_volume.vtu"), ax)]
            else:
                out.append(shutil.copy2(self.vol["case"], os.path.join(d, "fluid_volume.cas.h5")))
        if "fluent_kit" in items:
            d = self.sub("fluent_meshing_kit")
            self.write_fluent_meshing(d)
            with open(os.path.join(d, "HOW_TO.txt"), "w") as fh:
                fh.write("On a computer with Ansys Fluent, open a terminal in this folder and run:\n\n"
                         "  fluent 3ddp -meshing -g -t1 -i fluent_meshing.jou\n\n"
                         "It writes fluid_volume.msh.h5 (units: " + self.p.fluent.units + ").\n")
            out.append(d)
        if "report" in items:
            pth = os.path.join(self.sub("."), "report.json")
            ex.export_report(self.report(), pth)
            self.p.save(os.path.join(self.folder, "project.json"))
            out += [pth, os.path.join(self.folder, "project.json")]
        for o in out:
            self.log(f"[export] {os.path.normpath(o)}")
        return out

    def report(self):
        cad = {k: v for k, v in (self.cad or {}).items() if k not in ("edges", "folder")}
        return dict(geometry=self.geo.metrics if self.geo else {}, cad=cad, surface_mesh=self.surface_info,
                    volume_mesh=self.vol_stats, project=self.p.to_dict())
