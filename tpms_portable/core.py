"""Core geometry pipeline: TPMS field -> clean lattice -> watertight zoned fluid surface.

Internal frame: flow along +z. The lattice region starts at z = 0.
Lengths in mm.
"""
import json
import time
from dataclasses import dataclass, field, asdict

import numpy as np
from scipy import ndimage
from skimage import measure

from .meshtools import (ZonedMesh, layer_positions, extrude_loops, add_cap, taubin_smooth,
                        decimate_zones, triangle_quality, collapse_bad_triangles,
                        find_self_intersections, repair_intersections, funique)
from .struts import (STRUT_TYPES, STRUT_INFO, is_strut, strut_field, strut_porosity,
                     strut_radius_for_porosity)
from . import newshapes
from .newshapes import is_new

TPMS_TYPES = ["gyroid", "schwarz_p", "diamond", "neovius", "iwp", "lidinoid"]
LATTICE_TYPES = TPMS_TYPES + newshapes.KINDS + STRUT_TYPES   # new shapes: newshapes/, struts: struts.py
SHAPES = ["cylinder", "annulus", "cube", "cuboid", "sphere", "stl"]
FILL_SHAPES = ["cylinder", "annulus", "cube", "cuboid"]


# ========================================================================================
# Parameters
# ========================================================================================
@dataclass
class TPMSParams:
    kind: str = "gyroid"                # a TPMS type or a strut lattice (strut_kelvin, ...)
    form: str = "sheet"                 # sheet: solid |f| < level ; network: solid f > level (TPMS only)
    cell: list = field(default_factory=lambda: [8.0, 8.0, 8.0])
    level: float = 0.4                  # TPMS: t or c ; strut lattice: strut radius / smallest cell edge
    fillet: float = 0.5                 # strut lattice: junction fillet size / strut radius (0 = sharp)
    grading: str = "none"               # none | axial | radial
    level_end: float = 0.4
    phase: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    rotation: list = field(default_factory=lambda: [0.0, 0.0, 0.0])   # deg about x, y, z
    anchor: list = field(default_factory=lambda: [0.0, 0.0, 0.0])     # radians, set by sync_anchor (new shapes)


@dataclass
class ShapeParams:
    shape: str = "cylinder"
    diameter: float = 25.0
    inner_diameter: float = 10.0
    length: float = 40.0
    width: float = 20.0
    height: float = 20.0
    side: float = 20.0
    stl_path: str = ""
    stl_scale: float = 1.0
    stl_axis: str = "z"                 # STL axis that becomes the flow axis


@dataclass
class DomainParams:
    mode: str = "fill"                  # fill: lattice fills a duct ; embedded: lattice inside a domain
    gap: float = 0.0                    # fill: clearance lattice to duct wall (0 = fused)
    inlet_ext: float = 10.0
    outlet_ext: float = 20.0
    shape: str = "box"                  # embedded: box | cylinder
    width: float = 60.0
    height: float = 60.0
    diameter: float = 60.0
    upstream: float = 30.0
    downstream: float = 60.0
    surface_size: float = 1.5           # target triangle size on caps / extensions / outer domain


@dataclass
class MeshParams:
    h: float = 0.3                      # voxel size (mm)
    remove_fragments: bool = True
    keep_largest_only: bool = False
    fill_pockets: bool = True
    min_fragment_volume: float = 0.0    # mm^3
    smooth_iterations: int = 8
    decimate: float = 0.0               # 0..0.9 fraction of triangles removed on lattice zones
    print_wall: float = 2.0             # fill mode: tube/duct shell thickness for the print body
    max_points: float = 6.0e7


@dataclass
class CadParams:
    tolerance: float = 0.01             # largest distance patch to exact surface (mm)
    lattice: bool = True                # write lattice.step
    fluid: bool = True                  # write fluid.step
    max_patches: int = 40000


@dataclass
class SurfaceParams:
    method: str = "fast"                # fast (voxel surface) | cad (Gmsh on the CAD) | fluent (remesh)
    size: float = 0.5                   # cad / fluent: triangle size (mm)


@dataclass
class VolumeParams:
    mesh_type: str = "tet"              # tet (Gmsh) | fm-poly | fm-polyhex (Fluent Meshing)
    max_size: float = 1.0
    min_size: float = 0.0
    algorithm: str = "hxt"              # hxt | delaunay
    optimize: bool = True
    netgen: bool = False
    threads: int = 4


@dataclass
class FluentParams:
    units: str = "m"                    # coordinates written to Fluent files (m or mm)
    bc: dict = field(default_factory=dict)       # zone name -> fluent bc type
    fm_fill: str = "poly"               # poly | poly-hexcore
    fm_layers: int = 3
    fm_layer_method: str = "aspect-ratio"   # aspect-ratio (robust) | uniform
    fm_first_aspect: float = 10.0       # aspect-ratio method: base length / first height
    fm_first_height: float = 0.02       # uniform method: first layer height (mm)
    fm_layer_growth: float = 1.2
    fm_feature_angle: float = 40.0      # surface remesh: edges sharper than this are kept (deg)
    fm_processes: int = 1
    fluent_root: str = ""               # Ansys folder or fluent.exe; empty = search


@dataclass
class Project:
    tpms: TPMSParams = field(default_factory=TPMSParams)
    shape: ShapeParams = field(default_factory=ShapeParams)
    domain: DomainParams = field(default_factory=DomainParams)
    mesh: MeshParams = field(default_factory=MeshParams)
    cad: CadParams = field(default_factory=CadParams)
    surface: SurfaceParams = field(default_factory=SurfaceParams)
    volume: VolumeParams = field(default_factory=VolumeParams)
    fluent: FluentParams = field(default_factory=FluentParams)
    export_axis: str = "z"              # flow axis in exported files
    mri_voxel: float = 0.8

    def to_dict(self):
        return asdict(self)

    def save(self, path):
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @staticmethod
    def from_dict(d):
        p = Project()
        for key, cls in [("tpms", TPMSParams), ("shape", ShapeParams), ("domain", DomainParams),
                         ("mesh", MeshParams), ("cad", CadParams), ("surface", SurfaceParams),
                         ("volume", VolumeParams), ("fluent", FluentParams)]:
            if key in d:
                valid = {k: v for k, v in d[key].items() if k in cls.__dataclass_fields__}
                setattr(p, key, cls(**valid))
        for k in ("export_axis", "mri_voxel"):
            if k in d:
                setattr(p, k, d[k])
        if p.tpms.kind not in LATTICE_TYPES:
            raise ValueError(f"this project uses the lattice {p.tpms.kind}, which this version does not have")
        return p

    @staticmethod
    def load(path):
        with open(path) as fh:
            return Project.from_dict(json.load(fh))


# Levels where the surface f = c pinches (its channels touch or break), from grad f = 0.
PINCH = dict(gyroid=(-1.5, -1.414, 1.414, 1.5), schwarz_p=(-3, -1, 1, 3), diamond=(-1.414, -1, 1, 1.414),
             neovius=(-13, -1, -0.75, 0.75, 1, 13), iwp=(-5, -3, 3),
             lidinoid=(-1.35, -0.174, 0.15, 0.9, 0.937, 1.15))


def pinch_warning(tp, margin=0.06):
    """Text when a surface of this lattice is close to or past a pinch level, else ''."""
    if is_strut(tp.kind):
        return ""
    if is_new(tp.kind):
        return newshapes.warning(tp.kind, tp.form)
    levels = [tp.level] + ([tp.level_end] if tp.grading != "none" else [])
    levels += [-t for t in levels] if tp.form == "sheet" else []
    span = max(PINCH[tp.kind]) - min(PINCH[tp.kind])
    near = sorted({c for c in PINCH[tp.kind] for t in levels if abs(t - c) < margin * span / 3})
    if near:
        return f"Level close to a pinch of this surface (at {', '.join(f'{c:g}' for c in near)}): very thin necks."
    return ""


# ========================================================================================
# TPMS functions with analytic derivatives w.r.t. the cell coordinates X, Y, Z
# ========================================================================================
FSCALE = dict(gyroid=1.0, schwarz_p=1.0, diamond=1.0, neovius=4.0, iwp=2.0, lidinoid=0.5)


def fscale(kind):
    return newshapes.fscale(kind) if is_new(kind) else FSCALE[kind]


def sync_anchor(p):
    """New shapes that change with position: put their design block on the duct axis and in the middle
    of the lattice length. No effect on the other lattices."""
    tp = p.tpms
    tp.anchor = (newshapes.anchor(tp.kind, tp.cell, get_region(p.shape).L) if is_new(tp.kind)
                 else [0.0, 0.0, 0.0])
    return p


def tpms_eval(kind, X, Y, Z, grad=True):
    if is_new(kind):
        return newshapes.evaluate(kind, X, Y, Z, grad)
    sX, cX, sY, cY, sZ, cZ = np.sin(X), np.cos(X), np.sin(Y), np.cos(Y), np.sin(Z), np.cos(Z)
    if kind == "gyroid":
        f = sX * cY + sY * cZ + sZ * cX
        if not grad:
            return f
        g = (cX * cY - sZ * sX, -sX * sY + cY * cZ, -sY * sZ + cZ * cX)
    elif kind == "schwarz_p":
        f = cX + cY + cZ
        if not grad:
            return f
        g = (-sX, -sY, -sZ)
    elif kind == "diamond":
        f = sX * sY * sZ + sX * cY * cZ + cX * sY * cZ + cX * cY * sZ
        if not grad:
            return f
        g = (cX * sY * sZ + cX * cY * cZ - sX * sY * cZ - sX * cY * sZ,
             sX * cY * sZ - sX * sY * cZ + cX * cY * cZ - cX * sY * sZ,
             sX * sY * cZ - sX * cY * sZ - cX * sY * sZ + cX * cY * cZ)
    elif kind == "neovius":
        f = 3 * (cX + cY + cZ) + 4 * cX * cY * cZ
        if not grad:
            return f
        g = (-3 * sX - 4 * sX * cY * cZ, -3 * sY - 4 * cX * sY * cZ, -3 * sZ - 4 * cX * cY * sZ)
    elif kind == "iwp":
        c2X, c2Y, c2Z = np.cos(2 * X), np.cos(2 * Y), np.cos(2 * Z)
        f = 2 * (cX * cY + cY * cZ + cZ * cX) - (c2X + c2Y + c2Z)
        if not grad:
            return f
        g = (-2 * sX * (cY + cZ) + 2 * np.sin(2 * X),
             -2 * sY * (cX + cZ) + 2 * np.sin(2 * Y),
             -2 * sZ * (cX + cY) + 2 * np.sin(2 * Z))
    elif kind == "lidinoid":
        s2X, s2Y, s2Z = np.sin(2 * X), np.sin(2 * Y), np.sin(2 * Z)
        c2X, c2Y, c2Z = np.cos(2 * X), np.cos(2 * Y), np.cos(2 * Z)
        T = s2X * cY * sZ + s2Y * cZ * sX + s2Z * cX * sY
        Q = c2X * c2Y + c2Y * c2Z + c2Z * c2X
        f = 0.5 * T - 0.5 * Q + 0.15
        if not grad:
            return f
        g = (0.5 * (2 * c2X * cY * sZ + s2Y * cZ * cX - s2Z * sX * sY) + s2X * (c2Y + c2Z),
             0.5 * (-s2X * sY * sZ + 2 * c2Y * cZ * sX + s2Z * cX * cY) + s2Y * (c2X + c2Z),
             0.5 * (s2X * cY * cZ - s2Y * sZ * sX + 2 * c2Z * cX * sY) + s2Z * (c2X + c2Y))
    else:
        raise ValueError(f"unknown TPMS type {kind}")
    return f, g


def rotation_matrix(deg):
    ax, ay, az = np.radians(deg)
    Rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    Ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def tpms_cell_coords(tp, x, y, z):
    """Cell-phase coordinates X, Y, Z (radians) and the Jacobian factors for the gradient."""
    R = rotation_matrix(tp.rotation)
    RT = R.T
    c = np.asarray(tp.cell, dtype=float)
    k = 2 * np.pi / c
    xr = RT[0, 0] * x + RT[0, 1] * y + RT[0, 2] * z
    yr = RT[1, 0] * x + RT[1, 1] * y + RT[1, 2] * z
    zr = RT[2, 0] * x + RT[2, 1] * y + RT[2, 2] * z
    a = getattr(tp, "anchor", None) or (0.0, 0.0, 0.0)
    X = k[0] * xr + 2 * np.pi * tp.phase[0] + a[0]
    Y = k[1] * yr + 2 * np.pi * tp.phase[1] + a[1]
    Z = k[2] * zr + 2 * np.pi * tp.phase[2] + a[2]
    J = [k[i] * R[:, i] for i in range(3)]          # d(X_i)/dp as a vector
    return X, Y, Z, J


def level_at(tp, x, y, z, region_len, region_rad):
    if tp.grading == "axial":
        s = np.clip(z / max(region_len, 1e-9), 0, 1)
    elif tp.grading == "radial":
        s = np.clip(np.sqrt(x * x + y * y) / max(region_rad, 1e-9), 0, 1)
    else:
        return tp.level
    return tp.level + (tp.level_end - tp.level) * s


def wall_gap_lateral(p, reg, x, y):
    """Duct cross-section field (negative inside) for the strut wall-gap fill, or None.
    Only for strut lattices with a fillet that touch the duct wall (fill mode, gap 0)."""
    tp, d = p.tpms, p.domain
    if (not is_strut(tp.kind) or tp.fillet <= 0 or d.mode != "fill" or d.gap > 0
            or p.shape.shape not in FILL_SHAPES):
        return None
    return reg.lateral(x, y)


def tpms_solid_field(tp, x, y, z, region_len, region_rad, lateral=None):
    """Approximate signed distance (mm) to the TPMS solid (negative inside the solid).
    Strut lattices: exact distance to the struts minus their radius (struts.py).
    lateral (strut lattices only, from wall_gap_lateral): fill every strut-to-wall gap thinner
    than the fillet size k = fillet * r. A straight strut in a round duct can run almost tangent
    to the wall (Kelvin in a 20 mm tube: 0.07 mm slit); Fluent Meshing then stair-steps the
    prism layers there and leaves left-handed faces (tested 2026-12-14). The fill is a 45 deg
    chamfer at a strut foot and a face about normal to wall and strut at the end of a slit."""
    if is_strut(tp.kind):
        X, Y, Z, _ = tpms_cell_coords(tp, x, y, z)
        cmin = float(min(tp.cell))
        lev = level_at(tp, x, y, z, region_len, region_rad)
        rmax = max(tp.level, tp.level_end if tp.grading != "none" else tp.level) * cmin
        g = strut_field(tp.kind, X, Y, Z, tp.cell, np.asarray(lev) * cmin, tp.fillet, rmax)
        if lateral is not None and tp.fillet > 0:
            k = np.float32(tp.fillet * cmin) * np.asarray(lev, dtype=np.float32)
            w = np.maximum(-np.asarray(lateral, dtype=np.float32), 0)   # distance to the wall, 0 outside
            g = np.minimum(g, (g + w - k) * np.float32(np.sqrt(0.5)))
        return g
    X, Y, Z, J = tpms_cell_coords(tp, x, y, z)
    f, (fX, fY, fZ) = tpms_eval(tp.kind, X, Y, Z)
    gx = fX * J[0][0] + fY * J[1][0] + fZ * J[2][0]
    gy = fX * J[0][1] + fY * J[1][1] + fZ * J[2][1]
    gz = fX * J[0][2] + fY * J[1][2] + fZ * J[2][2]
    gn = np.sqrt(gx * gx + gy * gy + gz * gz)
    kmin = 2 * np.pi / max(tp.cell)
    gn = np.maximum(gn, 0.3 * kmin * fscale(tp.kind))
    lev = level_at(tp, x, y, z, region_len, region_rad)
    if tp.form == "sheet":
        g = np.abs(f) - lev
    else:
        g = lev - f
    return (g / gn).astype(np.float32)


def _cell_sample(kind, n):
    """One cell; for new shapes their whole design block (some change from cell to cell)."""
    if is_new(kind):
        return newshapes.sample(kind, max(12, n // 2))
    s = (np.arange(n) + 0.5) / n * 2 * np.pi
    return np.meshgrid(s, s, s, indexing="ij")


def porosity_of_level(kind, form, level, n=48, fillet=0.5):
    """Porosity of an unclipped unit cell for a uniform level (fast estimate)."""
    if is_strut(kind):
        return strut_porosity(kind, level, fillet)
    X, Y, Z = _cell_sample(kind, n)
    f = tpms_eval(kind, X, Y, Z, grad=False)
    if form == "sheet":
        return float(np.mean(np.abs(f) >= level))
    return float(np.mean(f <= level))


def solve_level_for_porosity(kind, form, target, n=48, fillet=0.5):
    if is_strut(kind):
        return strut_radius_for_porosity(kind, target, fillet)
    X, Y, Z = _cell_sample(kind, n)
    f = tpms_eval(kind, X, Y, Z, grad=False).ravel()
    if form == "sheet":
        # porosity = P(|f| >= t)  -> t = quantile of |f| at (1 - target)
        return float(np.quantile(np.abs(f), 1 - target))
    return float(np.quantile(f, target))       # porosity = P(f <= c)


# ========================================================================================
# Shapes (negative inside)
# ========================================================================================
def box2d(x, y, hx, hy):
    dx, dy = np.abs(x) - hx, np.abs(y) - hy
    out = np.sqrt(np.maximum(dx, 0) ** 2 + np.maximum(dy, 0) ** 2)
    inside = np.minimum(np.maximum(dx, dy), 0)
    return out + inside


def slab(z, z0, z1):
    return np.maximum(z0 - z, z - z1)


def load_and_repair_stl(path):
    """Read a user STL and repair it so it can bound a region: merge duplicate points,
    drop degenerate/duplicate faces, make the winding consistent and outward, fill holes.
    Returns (pyvista PolyData, list of repair notes). Raises if it is still open."""
    import trimesh
    import pyvista as pv
    tm = trimesh.load(path, force="mesh", process=True)
    notes = []
    n0 = len(tm.faces)
    tm.update_faces(tm.nondegenerate_faces())
    tm.update_faces(tm.unique_faces())
    tm.remove_unreferenced_vertices()
    if len(tm.faces) != n0:
        notes.append(f"removed {n0 - len(tm.faces)} degenerate/duplicate faces")
    if not tm.is_winding_consistent:
        trimesh.repair.fix_winding(tm)
        notes.append("fixed face winding")
    if not tm.is_watertight:
        trimesh.repair.fill_holes(tm)
        notes.append("filled holes")
    if not tm.is_watertight:
        pd = pv.PolyData(np.asarray(tm.vertices), np.hstack([np.full((len(tm.faces), 1), 3), tm.faces]).ravel())
        pd = pd.fill_holes(1e9).triangulate().clean()
        tm = trimesh.Trimesh(np.asarray(pd.points), pd.faces.reshape(-1, 4)[:, 1:], process=True)
        trimesh.repair.fix_winding(tm)
        notes.append("filled large holes")
    if not tm.is_watertight:
        raise ValueError("The STL is not closed and could not be repaired automatically. "
                         "Close it in your CAD/ANSA first.")
    trimesh.repair.fix_normals(tm)
    if tm.volume < 0:
        tm.invert()
        notes.append("flipped inward normals")
    pd = pv.PolyData(np.asarray(tm.vertices, dtype=float),
                     np.hstack([np.full((len(tm.faces), 1), 3), tm.faces]).ravel())
    return pd, notes


_REGION_CACHE = {}
_PREVIEW_CACHE = {}


def get_region(sp):
    """Region with caching (an STL is read and repaired only once per file/scale/axis)."""
    import os as _os
    if sp.shape == "stl":
        key = (sp.stl_path, sp.stl_scale, sp.stl_axis,
               _os.path.getmtime(sp.stl_path) if _os.path.exists(sp.stl_path) else 0)
        if key not in _REGION_CACHE:
            _REGION_CACHE.clear()
            _REGION_CACHE[key] = Region(sp)
        return _REGION_CACHE[key]
    return Region(sp)


def _region_values(p, n=400_000):
    """Lattice field at random points inside the real lattice region (same points every time)."""
    sync_anchor(p)
    reg = get_region(p.shape)
    inset = p.domain.gap if p.domain.mode == "fill" else 0.0
    P = np.random.default_rng(3).random((n, 3)) * [2 * reg.hx, 2 * reg.hy, reg.L] - [reg.hx, reg.hy, 0]
    P = P[reg.field(P[:, 0], P[:, 1], P[:, 2], inset=inset) < 0]
    X, Y, Z, _ = tpms_cell_coords(p.tpms, P[:, 0], P[:, 1], P[:, 2])
    f = tpms_eval(p.tpms.kind, X, Y, Z, grad=False)
    return np.abs(f) if p.tpms.form == "sheet" else f


def level_in_region(p, target):
    """Level that gives this porosity in the real tube or duct. A whole cell (solve_level_for_porosity) can be
    several points off, because the wall cuts the cells. Struts and STL regions still use the whole cell."""
    t = p.tpms
    if is_strut(t.kind) or p.shape.shape == "stl":
        return solve_level_for_porosity(t.kind, t.form, target, fillet=t.fillet)
    return float(np.quantile(_region_values(p), 1 - target if t.form == "sheet" else target))


def porosity_in_region(p):
    """Porosity of the real tube or duct for the project's level (the opposite of level_in_region)."""
    t = p.tpms
    if is_strut(t.kind) or p.shape.shape == "stl":
        return porosity_of_level(t.kind, t.form, t.level, fillet=t.fillet)
    v = _region_values(p)
    return float(np.mean(v >= t.level if t.form == "sheet" else v <= t.level))


def preview_lattice(p, target_points=160_000):
    """Fast coarse lattice surface for live preview (no cleaning, no smoothing).
    Returns (V, F, h) with outward normals; about 0.05 to 0.3 s."""
    sync_anchor(p)
    from dataclasses import replace
    reg = get_region(p.shape)
    tp = p.tpms
    fill = p.domain.mode == "fill"
    vol = (2 * reg.hx) * (2 * reg.hy) * max(reg.L, 1e-9)
    h = (vol / target_points) ** (1 / 3)
    if p.shape.shape != "stl":
        h = max(h, min(tp.cell) / 50.0)
    xs = np.arange(-reg.hx - 2 * h + 0.3712 * h, reg.hx + 2 * h, h)
    ys = np.arange(-reg.hy - 2 * h + 0.3712 * h, reg.hy + 2 * h, h)
    zs = np.arange(-2 * h + 0.3712 * h, reg.L + 2 * h, h)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    g = tpms_solid_field(tp, X, Y, Z, reg.L, reg.rad, wall_gap_lateral(p, reg, X, Y))
    inset = p.domain.gap if fill else 0.0
    if p.shape.shape == "stl":
        # the STL distance is slow (vtk): cache it, it does not change with lattice settings
        ck = ("rf", id(reg), round(h, 9), X.shape)
        if ck not in _PREVIEW_CACHE:
            _PREVIEW_CACHE.clear()
            _PREVIEW_CACHE[ck] = reg.field(X, Y, Z, inset=0.0).astype(np.float32)
        rf = _PREVIEW_CACHE[ck] + np.float32(inset)
    else:
        rf = reg.field(X, Y, Z, inset=inset).astype(np.float32)
    phi = np.pad(np.maximum(g, rf), 1, constant_values=h)
    if not np.any(phi < 0):
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), h
    v, f = _mc(phi, (xs[0] - h, ys[0] - h, zs[0] - h), (h, h, h), snap=0.0)
    return v, f, h


class Region:
    """Lattice region geometry in the internal frame (flow +z, starts at z = 0)."""

    def __init__(self, sp):
        self.sp = sp
        s = sp.shape
        self.stl = None
        if s == "cylinder":
            self.hx = self.hy = sp.diameter / 2
            self.L = sp.length
            self.volume = np.pi * self.hx ** 2 * self.L
        elif s == "annulus":
            if sp.inner_diameter >= sp.diameter:
                raise ValueError("Annulus: inner diameter must be smaller than outer diameter")
            self.hx = self.hy = sp.diameter / 2
            self.L = sp.length
            self.volume = np.pi * (self.hx ** 2 - (sp.inner_diameter / 2) ** 2) * self.L
        elif s == "cube":
            self.hx = self.hy = sp.side / 2
            self.L = sp.side
            self.volume = sp.side ** 3
        elif s == "cuboid":
            self.hx, self.hy, self.L = sp.width / 2, sp.height / 2, sp.length
            self.volume = sp.width * sp.height * sp.length
        elif s == "sphere":
            self.hx = self.hy = sp.diameter / 2
            self.L = sp.diameter
            self.volume = 4 / 3 * np.pi * self.hx ** 3
        elif s == "stl":
            m, self.stl_repair = load_and_repair_stl(sp.stl_path)
            P = np.asarray(m.points) * sp.stl_scale
            perm = {"x": [1, 2, 0], "y": [2, 0, 1], "z": [0, 1, 2]}[sp.stl_axis]
            P = P[:, perm]
            lo, hi = P.min(axis=0), P.max(axis=0)
            P = P - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
            m.points = P
            self.stl = m
            self.hx, self.hy = (hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2
            self.L = hi[2] - lo[2]
            self.volume = abs(m.volume)
        else:
            raise ValueError(f"unknown shape {s}")
        self.rad = max(self.hx, self.hy)

    def lateral(self, x, y, inset=0.0):
        """Cross-section field (prismatic shapes)."""
        sp = self.sp
        if sp.shape == "cylinder":
            return np.sqrt(x * x + y * y) - (self.hx - inset)
        if sp.shape == "annulus":
            r = np.sqrt(x * x + y * y)
            return np.maximum(r - (self.hx - inset), (sp.inner_diameter / 2 + inset) - r)
        if sp.shape in ("cube", "cuboid"):
            return box2d(x, y, self.hx - inset, self.hy - inset)
        raise ValueError("lateral() only for prismatic shapes")

    def field(self, x, y, z, inset=0.0, z_ext=(0.0, 0.0)):
        """Full 3D region field. z_ext extends the z range below 0 / above L (fill mode)."""
        sp = self.sp
        if sp.shape in FILL_SHAPES:
            return np.maximum(self.lateral(x, y, inset), slab(z, 0 - z_ext[0], self.L + z_ext[1]))
        if sp.shape == "sphere":
            return np.sqrt(x * x + y * y + (z - self.L / 2) ** 2) - (self.hx - inset)
        if sp.shape == "stl":
            import pyvista as pv
            pts = np.column_stack([np.ravel(x), np.ravel(y), np.ravel(z)])
            pc = pv.PolyData(pts)
            d = pc.compute_implicit_distance(self.stl)["implicit_distance"]
            return np.asarray(d, dtype=np.float32).reshape(np.shape(x)) + inset
        raise ValueError(sp.shape)


# ========================================================================================
# Result container
# ========================================================================================
class GeometryResult:
    def __init__(self):
        self.fluid = None          # ZonedMesh (normals out of the fluid)
        self.lattice = None        # ZonedMesh closed lattice solid (normals out of the solid)
        self.solids = {}           # name -> ZonedMesh printable bodies
        self.metrics = {}
        self.log = []
        self.preview = {}          # 2D slices for plots


# ========================================================================================
# Pipeline
# ========================================================================================
def _mc(phi, origin, spacing, snap=0.1):
    """Marching cubes on phi = 0 with outward normals (out of the phi < 0 region).
    Values closer than snap*h to zero are pushed away from zero first: iso-crossings
    that land almost on a grid node create sliver triangles; this moves the surface by
    at most snap*h and removes most of them."""
    if snap > 0:
        eps = snap * min(spacing)
        small = np.abs(phi) < eps
        if np.any(small):
            phi = phi.copy()
            phi[small] = np.where(phi[small] < 0, -eps, eps).astype(phi.dtype)
    verts, faces, _, _ = measure.marching_cubes(phi, level=0.0, spacing=spacing,
                                                gradient_direction="ascent",
                                                allow_degenerate=False)
    # skimage "ascent" winds faces with normals into the phi < 0 region: reverse them
    return verts + np.asarray(origin)[None, :], faces[:, ::-1]


def _keep_components(mask, keep_fn):
    lab, n = ndimage.label(mask)
    if n == 0:
        return np.zeros_like(mask), 0, 0
    keep = keep_fn(lab, n)
    lut = np.zeros(n + 1, dtype=bool)
    lut[list(keep)] = True
    removed = mask & ~lut[lab]
    return removed, n, n - len(keep)


def ridge_values(edt, mask):
    mx = ndimage.maximum_filter(edt, size=3)
    r = mask & (edt >= mx - 1e-9) & (edt > 0)
    return edt[r]


def estimate_grid(p):
    """Grid size estimate (points) without building anything."""
    reg = get_region(p.shape) if p.shape.shape != "stl" or p.shape.stl_path else None
    if reg is None:
        return 0, 0, 0, 0
    h = p.mesh.h
    d = p.domain
    if d.mode == "fill":
        mx = reg.hx + max(p.mesh.print_wall, 0) + 4 * h
        my = reg.hy + max(p.mesh.print_wall, 0) + 4 * h
        zin = d.inlet_ext if d.inlet_ext <= 4 * h else 2 * h
        zout = d.outlet_ext if d.outlet_ext <= 4 * h else 2 * h
        lz = reg.L + zin + zout
    else:
        mx, my, lz = reg.hx + 4 * h, reg.hy + 4 * h, reg.L + 8 * h
    nx, ny, nz = int(2 * mx / h) + 1, int(2 * my / h) + 1, int(lz / h) + 1
    return nx, ny, nz, nx * ny * nz


def build_geometry(p, log=print, progress=lambda f, msg="": None):
    """Run the full geometry + surface pipeline. Returns GeometryResult."""
    sync_anchor(p)
    t0 = time.time()
    R = GeometryResult()
    tp, sp, d, mp = p.tpms, p.shape, p.domain, p.mesh
    h = float(mp.h)
    if h <= 0:
        raise ValueError("voxel size must be > 0")
    reg = get_region(sp)
    if getattr(reg, "stl_repair", None):
        log("[stl] repaired: " + ", ".join(reg.stl_repair))
    fill = d.mode == "fill"
    if fill and sp.shape not in FILL_SHAPES:
        raise ValueError("Fill mode needs a prismatic shape (cylinder, annulus, cube, cuboid). "
                         "Use embedded mode for sphere or STL.")
    if fill and d.gap < 0:
        raise ValueError("gap must be >= 0")
    wall = max(mp.print_wall, 0.0) if fill else 0.0

    # ------------------------------------------------------------------ grid
    progress(0.02, "grid")
    if fill:
        ext_in = d.inlet_ext if d.inlet_ext <= 4 * h else 2 * h
        ext_out = d.outlet_ext if d.outlet_ext <= 4 * h else 2 * h
        zA, zB = -ext_in, reg.L + ext_out
        nz = max(int(round((zB - zA) / h)) + 1, 3)
        zs = np.linspace(zA, zB, nz)
        hz = zs[1] - zs[0]
        mx, my = reg.hx + wall + 3 * h, reg.hy + wall + 3 * h
    else:
        mx, my = reg.hx + 3 * h, reg.hy + 3 * h
        zs = np.arange(-3 * h + 0.3712 * h, reg.L + 3 * h, h)
        hz = h
        zA, zB = zs[0], zs[-1]
    shift = 0.3712 * h
    xs = np.arange(-mx + shift, mx, h)
    ys = np.arange(-my + shift, my, h)
    npts = len(xs) * len(ys) * len(zs)
    log(f"[grid] voxel {h:.4g} mm, {len(xs)} x {len(ys)} x {len(zs)} = {npts / 1e6:.2f} M points "
        f"(about {npts * 26 / 1e9:.2f} GB peak)")
    if npts > mp.max_points:
        raise MemoryError(f"Grid has {npts / 1e6:.1f} M points, above the limit "
                          f"{mp.max_points / 1e6:.0f} M. Increase the voxel size.")
    spacing = (h, h, hz)
    origin = (xs[0], ys[0], zs[0])
    shape3 = (len(xs), len(ys), len(zs))

    # ------------------------------------------------------------------ fields (z-chunks)
    progress(0.05, "TPMS field")
    phi_S = np.empty(shape3, dtype=np.float32)
    reg_f = np.empty(shape3, dtype=np.float32)
    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    z_ext = (0.0, 0.0)
    if fill:
        # if the lattice touches an open grid end, let it run through that plane
        z_ext = (10 * h if d.inlet_ext <= 0 else 0.0, 10 * h if d.outlet_ext <= 0 else 0.0)
    ck = max(1, int(4e6 // (len(xs) * len(ys))))
    for k0 in range(0, len(zs), ck):
        k1 = min(k0 + ck, len(zs))
        Zc = np.broadcast_to(zs[None, None, k0:k1], (len(xs), len(ys), k1 - k0))
        Xc = np.broadcast_to(XX[:, :, None], Zc.shape)
        Yc = np.broadcast_to(YY[:, :, None], Zc.shape)
        g = tpms_solid_field(tp, Xc, Yc, Zc, reg.L, reg.rad, wall_gap_lateral(p, reg, Xc, Yc))
        rf = reg.field(Xc, Yc, Zc, inset=d.gap if fill else 0.0, z_ext=z_ext).astype(np.float32)
        reg_f[:, :, k0:k1] = rf
        phi_S[:, :, k0:k1] = np.maximum(g, rf)
        progress(0.05 + 0.25 * k1 / len(zs), "TPMS field")
    del XX, YY

    if fill:
        lat = reg.lateral(xs[:, None, None], ys[None, :, None]).astype(np.float32)
        lat = np.broadcast_to(lat, shape3)
    # ------------------------------------------------------------------ clean solid
    progress(0.32, "cleanup")
    cleanup = {}
    if mp.remove_fragments or mp.keep_largest_only:
        solid = phi_S < 0
        vmin = max(mp.min_fragment_volume, 27 * h * h * hz)
        if fill and d.gap <= 0:
            near_wall = lat > -1.5 * h
        def keep_fn(lab, n):
            sizes = np.bincount(lab.ravel(), minlength=n + 1).astype(float) * h * h * hz
            sizes[0] = 0
            keep = {int(np.argmax(sizes))}
            if not mp.keep_largest_only:
                if fill and d.gap <= 0:
                    keep |= set(int(i) for i in funique(lab[near_wall & (lab > 0)]))
                keep |= set(int(i) for i in np.where(sizes >= vmin)[0] if i > 0)
            return keep
        removed, ncomp, nrem = _keep_components(solid, keep_fn)
        phi_S[removed] = h
        cleanup.update(solid_components=int(ncomp), solid_fragments_removed=int(nrem),
                       solid_fragment_volume=float(removed.sum() * h * h * hz))
        del solid, removed

    # ------------------------------------------------------------------ fluid + pockets
    progress(0.38, "fluid")
    if fill:
        phi_F = np.maximum(lat, -phi_S)
    else:
        phi_F = -phi_S
    if mp.fill_pockets:
        fluid = phi_F < 0
        if fill:
            def keep_f(lab, n):
                ends = np.concatenate([lab[:, :, 0].ravel(), lab[:, :, -1].ravel()])
                return set(int(i) for i in funique(ends) if i > 0)
        else:
            def keep_f(lab, n):
                b = np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(),
                                    lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()])
                return set(int(i) for i in funique(b) if i > 0)
        pockets, nfc, npk = _keep_components(fluid, keep_f)
        phi_F[pockets] = h
        phi_S[pockets] = -h
        cleanup.update(trapped_pockets_filled=int(npk), trapped_pocket_volume=float(pockets.sum() * h * h * hz))
        del fluid, pockets

    # ------------------------------------------------------------------ metrics from voxels
    progress(0.45, "metrics")
    in_reg = reg_f < 0
    fluid_reg = (phi_F < 0) & in_reg
    nreg = int(in_reg.sum())
    porosity_vox = float(fluid_reg.sum() / max(nreg, 1))
    _, n_networks = ndimage.label(fluid_reg)
    edt = ndimage.distance_transform_edt(fluid_reg, sampling=spacing)
    rv = ridge_values(edt, fluid_reg)
    chan = 2 * rv if rv.size else np.array([np.nan])
    del edt
    if tp.form == "sheet" and not is_strut(tp.kind):
        # exact local thickness 2 t / |grad f| on the mid-surface
        sub = (slice(None, None, 2), slice(None, None, 2), slice(None, None, 2))
        Xs, Ys, Zs = np.meshgrid(xs[sub[0]], ys[sub[1]], zs[sub[2]], indexing="ij")
        X, Y, Z, J = tpms_cell_coords(tp, Xs, Ys, Zs)
        f, (fX, fY, fZ) = tpms_eval(tp.kind, X, Y, Z)
        gn = np.sqrt(sum((fX * J[0][i] + fY * J[1][i] + fZ * J[2][i]) ** 2 for i in range(3)))
        lev = level_at(tp, Xs, Ys, Zs, reg.L, reg.rad)
        fs = np.abs(f).max() if f.size else 1
        mid = (np.abs(f) < 0.03 * fs) & in_reg[sub]
        thk = 2 * np.broadcast_to(lev, f.shape)[mid] / np.maximum(gn[mid], 1e-9)
        thk_method = "exact 2t/|grad f| on the mid-surface"
        del Xs, Ys, Zs, X, Y, Z, f, fX, fY, fZ, gn
    elif is_strut(tp.kind):
        # exact strut diameter 2 r (the voxel ridge estimate reads low at junctions and cut struts)
        r0 = 2 * tp.level * min(tp.cell)
        r1 = 2 * (tp.level_end if tp.grading != "none" else tp.level) * min(tp.cell)
        thk = np.linspace(r0, r1, 11)
        thk_method = "exact strut diameter 2 r (junctions are thicker)"
    else:
        sm = (phi_S < 0) & in_reg
        es = ndimage.distance_transform_edt(sm, sampling=spacing)
        thk = 2 * ridge_values(es, sm)
        thk_method = "voxel distance transform (+/- one voxel)"
        del es, sm
    if thk.size == 0:
        thk = np.array([np.nan])
    R.preview["xs"], R.preview["ys"], R.preview["zs"] = xs, ys, zs
    kz = int(np.argmin(np.abs(zs - reg.L / 2)))
    jy = int(np.argmin(np.abs(ys)))
    R.preview["xy"] = (phi_F[:, :, kz] < 0)
    R.preview["xz"] = (phi_F[:, jy, :] < 0)
    del fluid_reg, in_reg

    # ------------------------------------------------------------------ lattice solid surface
    progress(0.5, "lattice surface")
    pad = np.pad(phi_S, 1, mode="constant", constant_values=h)
    v, f = _mc(pad, (origin[0] - h, origin[1] - h, origin[2] - hz), spacing)
    lattice = ZonedMesh(v, f, np.zeros(len(f)), ["wall_lattice"]).merge_duplicate_vertices()
    del pad
    R.lattice = lattice

    # ------------------------------------------------------------------ fluid surface
    progress(0.6, "fluid surface")
    if fill:
        names = ["inlet", "outlet", "wall_domain", "wall_lattice"]
        v, f = _mc(phi_F, origin, spacing)
        v = v.astype(np.float64)
        # skimage returns float32 vertices: snap the open-end vertices exactly onto the planes
        for zp in (zA, zB):
            v[np.abs(v[:, 2] - zp) < 1e-3 * hz, 2] = zp
        fm = ZonedMesh(v, f, np.zeros(len(f)), names).merge_duplicate_vertices()
        # duct wall = faces with ALL vertices on the wall and the normal along the wall
        # normal (a centroid test also catches lattice faces at the junction, whose
        # vertices would then be projected onto the wall and fold the surface)
        lv = np.abs(reg.lateral(fm.V[:, 0], fm.V[:, 1]))
        allon = np.all(lv[fm.F] < 0.1 * h, axis=1)
        c = fm.centroids()
        e = 1e-4
        gx = (reg.lateral(c[:, 0] + e, c[:, 1]) - reg.lateral(c[:, 0] - e, c[:, 1])) / (2 * e)
        gy = (reg.lateral(c[:, 0], c[:, 1] + e) - reg.lateral(c[:, 0], c[:, 1] - e)) / (2 * e)
        nrm = fm.face_normals()
        along = (nrm[:, 0] * gx + nrm[:, 1] * gy) / np.maximum(np.hypot(gx, gy), 1e-12) > 0.7
        fm.Z = np.where(allon & along, 2, 3).astype(np.int32)
        def masks():
            # every vertex may move; constraints after each smoothing step:
            #   end-plane vertices keep their z (they slide in the plane, which evens out
            #   the end loops that the extensions are extruded from),
            #   duct-wall vertices are projected back onto the exact wall,
            #   box-corner vertices stay fixed so the duct edges stay sharp.
            free = np.ones(len(fm.V), dtype=bool)
            plane = (np.abs(fm.V[:, 2] - zA) < 1e-9) | (np.abs(fm.V[:, 2] - zB) < 1e-9)
            onwall = np.zeros(len(fm.V), dtype=bool)
            onwall[funique(fm.F[fm.Z == 2])] = True
            free[plane & ~onwall] = False          # lattice outlines on an open end stay put
            # a plane the lattice touches (no extension) is capped with holes: keep it fixed,
            # sliding loops could cross a hole and give gmsh an invalid polygon
            if d.inlet_ext <= 0:
                free[np.abs(fm.V[:, 2] - zA) < 1e-9] = False
            if d.outlet_ext <= 0:
                free[np.abs(fm.V[:, 2] - zB) < 1e-9] = False
            if sp.shape in ("cube", "cuboid"):
                corner = ((np.abs(np.abs(fm.V[:, 0]) - reg.hx) < 1.5 * h) &
                          (np.abs(np.abs(fm.V[:, 1]) - reg.hy) < 1.5 * h))
                free[corner & onwall] = False
            return free, plane, onwall

        progress(0.66, "sliver cleanup")
        free, plane, onwall = masks()
        collapse_bad_triangles(fm, fixed=plane | ~free, wall=onwall, log=log)
        free, plane, onwall = masks()
        wmask = onwall & free
        V_ref = fm.V.copy()                       # intersection-free reference

        def constrain(Vn, Vo):
            Vn[plane, 2] = Vo[plane, 2]
            Vn[wmask] = project_to_wall(reg, Vn[wmask])
            return Vn
        progress(0.68, "smoothing")
        taubin_smooth(fm, free, mp.smooth_iterations, constrain=constrain)
        near = np.where(np.abs(reg.lateral(*fm.centroids()[:, :2].T)) < 2.5 * h)[0]
        progress(0.71, "self-intersection check")
        repair_intersections(fm, V_ref, near, log=log)
        if mp.decimate > 0:
            progress(0.72, "decimation")
            # the ends are still open here; their vertices are boundary vertices and stay fixed
            dec = decimate_zones(fm, ["wall_lattice", "wall_domain"], mp.decimate, log,
                                 require_closed=False)
            if dec is not fm:
                nd = np.where(np.abs(reg.lateral(*dec.centroids()[:, :2].T)) < 2.5 * h)[0]
                if len(find_self_intersections(dec, nd)):
                    log("[warn] decimation created self-intersections; decimation skipped")
                else:
                    fm = dec
        # ends: extrude + cap
        progress(0.78, "extensions and caps")
        loops = fm.boundary_loops()
        zl = np.array([fm.V[l[0], 2] for l in loops])
        lo_loops = [l for l, z in zip(loops, zl) if abs(z - zA) < 1e-6]
        hi_loops = [l for l, z in zip(loops, zl) if abs(z - zB) < 1e-6]
        if len(lo_loops) + len(hi_loops) != len(loops):
            raise RuntimeError("Unexpected open boundary inside the domain (non-planar loop).")
        s_far = max(d.surface_size, h)
        if d.inlet_ext > -zA + 1e-9:
            zpos = layer_positions(zA, -d.inlet_ext, hz, s_far)
            lo_loops = extrude_loops(fm, lo_loops, zpos, 2)
            z_in = -d.inlet_ext
        else:
            z_in = zA
        if d.outlet_ext > zB - reg.L + 1e-9:
            zpos = layer_positions(zB, reg.L + d.outlet_ext, hz, s_far)
            hi_loops = extrude_loops(fm, hi_loops, zpos, 2)
            z_out = reg.L + d.outlet_ext
        else:
            z_out = zB
        add_cap(fm, lo_loops, z_in, 0, s_far)
        add_cap(fm, hi_loops, z_out, 1, s_far)
        fm.remove_degenerate()
    else:
        # lattice smoothing / decimation on the closed solid surface, then reverse into fluid
        progress(0.68, "smoothing")
        lat2 = lattice.copy()
        collapse_bad_triangles(lat2, fixed=np.zeros(len(lat2.V), dtype=bool), log=log)
        V_ref = lat2.V.copy()
        taubin_smooth(lat2, np.ones(len(lat2.V), dtype=bool), mp.smooth_iterations)
        progress(0.71, "self-intersection check")
        repair_intersections(lat2, V_ref, None, log=log)
        if mp.decimate > 0:
            progress(0.72, "decimation")
            dec = decimate_zones(lat2, ["wall_lattice"], mp.decimate, log)
            if dec is not lat2 and len(find_self_intersections(dec)):
                log("[warn] decimation created self-intersections; decimation skipped")
            else:
                lat2 = dec
        bmin = np.array([xs[0], ys[0], zs[0]]) + 2 * h
        dom, dnames = build_domain_shell(p, reg)
        dlo, dhi = dom.V.min(axis=0), dom.V.max(axis=0)
        llo, lhi = lat2.V.min(axis=0), lat2.V.max(axis=0)
        if np.any(llo <= dlo + h) or np.any(lhi >= dhi - h):
            raise ValueError("The lattice touches or crosses the domain boundary. Enlarge the domain "
                             "(width/height/diameter, upstream, downstream).")
        names = dnames + ["wall_lattice"]
        lat2.Z[:] = len(dnames)
        lat2.names = names
        lat2.flip()
        dom.names = names
        fm = ZonedMesh.concatenate([dom, lat2], names)
        z_in, z_out = dom.V[:, 2].min(), dom.V[:, 2].max()

    # ------------------------------------------------------------------ checks + metrics
    progress(0.88, "checks")
    fm.compact()
    chk = fm.check()
    if not chk["watertight"]:
        log(f"[warn] fluid surface not watertight: {chk['boundary_edges']} boundary edges, "
            f"{chk['nonmanifold_edges']} non-manifold edges")
    if not chk["consistent"]:
        log(f"[warn] fluid surface orientation conflicts: {chk['orientation_conflicts']}")
    if chk["volume"] < 0:
        log("[warn] fluid volume negative; flipping")
        fm.flip()
        chk = fm.check()
    R.fluid = fm

    # print bodies
    progress(0.92, "print bodies")
    R.solids = build_print_bodies(p, reg, phi_S, xs, ys, zs, spacing, origin, fill, wall, h)
    del phi_S, phi_F, reg_f

    amin, ar, skew = triangle_quality(fm)
    progress(0.95, "final self-intersection check")
    n_self = int(len(find_self_intersections(fm))) if len(fm.F) < 3_000_000 else -1
    if n_self > 0:
        log(f"[warn] {n_self} self-intersecting faces in the fluid surface: the in-app volume "
            f"mesher may fail (Fluent Meshing usually copes). Try a slightly different voxel size.")
    areas = fm.face_areas()
    c = fm.centroids()
    zl = fm.zone_id("wall_lattice")
    in_sec = (c[:, 2] > 0) & (c[:, 2] < reg.L)
    a_lat = float(areas[(fm.Z == zl)].sum())
    a_wet = a_lat + (float(areas[(fm.Z == fm.zone_id("wall_domain")) & in_sec].sum()) if fill else 0.0)
    v_solid = abs(lattice.signed_volume())
    porosity_mesh = 1 - v_solid / reg.volume
    dh = 4 * porosity_mesh * reg.volume / max(a_wet, 1e-12)
    m = dict(
        mode=d.mode, shape=sp.shape, tpms=tp.kind, form="strut" if is_strut(tp.kind) else tp.form,
        **(dict(strut_diameter_mm=float(2 * tp.level * min(tp.cell)), strut_fillet=float(tp.fillet))
           if is_strut(tp.kind) else {}),
        region_volume_mm3=float(reg.volume), region_length_mm=float(reg.L),
        porosity_mesh=float(porosity_mesh), porosity_voxel=porosity_vox,
        specific_surface_m2_per_m3=float(a_lat / reg.volume * 1000.0),
        hydraulic_diameter_mm=float(dh),
        wall_thickness_mm=dict(median=float(np.nanmedian(thk)), p05=float(np.nanpercentile(thk, 5)),
                               max=float(np.nanmax(thk)), method=thk_method),
        channel_diameter_mm=dict(max=float(np.nanmax(chan)), p90=float(np.nanpercentile(chan, 90)),
                                 method="largest inscribed sphere, voxel EDT (+/- one voxel)"),
        mri=dict(voxel_mm=p.mri_voxel,
                 voxels_per_wall=float(np.nanmedian(thk) / p.mri_voxel),
                 voxels_per_channel=float(np.nanmax(chan) / p.mri_voxel)),
        fluid_networks_in_region=int(n_networks),
        cleanup=cleanup,
        fluid_surface=chk,
        zones={n: int(np.sum(fm.Z == i)) for i, n in enumerate(fm.names)},
        surface_quality=dict(min_angle_deg=float(amin.min()), min_angle_p01=float(np.percentile(amin, 1)),
                             max_aspect=float(ar.max()), max_skewness=float(skew.max()),
                             faces_skew_above_0_9=int(np.sum(skew > 0.9)),
                             self_intersecting_faces=n_self),
        solids={k: dict(faces=int(len(s.F)), volume_mm3=float(s.signed_volume()),
                        shells=s.check()["shells"], watertight=s.check()["watertight"])
                for k, s in R.solids.items()},
        domain_z=[float(z_in), float(z_out)],
        grid=dict(h=h, hz=float(hz), points=int(npts)),
        time_s=float(time.time() - t0),
    )
    # two things that look fine in the picture but are not
    lost = cleanup.get("trapped_pocket_volume", 0.0)
    m["closed_space_fraction"] = float(lost / max(lost + porosity_vox * nreg * h * h * hz, 1e-12))
    m["warnings"] = []
    if m["closed_space_fraction"] > 0.01:
        m["warnings"].append(
            f"{100 * m['closed_space_fraction']:.0f} % of the open space is closed off, no flow reaches it. The STL and "
            "the meshes count it as solid, lattice.step leaves it hollow.")
    thin = float(np.nanpercentile(thk, 5))
    if tp.form == "sheet" and not is_strut(tp.kind) and thin < 1.02 * h:
        m["warnings"].append(
            f"the thinnest walls ({thin:.2f} mm) are not thicker than the triangle size ({h:g} mm), so the fast surface "
            f"can have holes in them. Use a triangle size of {np.floor(100 * thin / 1.3) / 100:.2f} mm or less.")
    R.metrics = m
    progress(1.0, "done")
    for w in m["warnings"]:
        log("[warn] " + w)
    log(f"[done] porosity {porosity_mesh:.4f} (voxel {porosity_vox:.4f}), fluid surface "
        f"{len(fm.F)} triangles, watertight={chk['watertight']}, {m['time_s']:.1f} s")
    return R


def project_to_wall(reg, P, iters=3):
    """Move points onto the zero set of the region's lateral field (Newton steps)."""
    P = P.copy()
    e = 1e-4
    for _ in range(iters):
        x, y = P[:, 0], P[:, 1]
        f = reg.lateral(x, y)
        gx = (reg.lateral(x + e, y) - reg.lateral(x - e, y)) / (2 * e)
        gy = (reg.lateral(x, y + e) - reg.lateral(x, y - e)) / (2 * e)
        g2 = np.maximum(gx * gx + gy * gy, 1e-12)
        P[:, 0] -= f * gx / g2
        P[:, 1] -= f * gy / g2
    return P


def build_domain_shell(p, reg):
    """Closed outer domain surface for embedded mode (normals outward)."""
    d = p.domain
    s = max(d.surface_size, 1e-3)
    z0, z1 = -d.upstream, reg.L + d.downstream
    if d.shape == "cylinder":
        n = max(12, int(np.ceil(np.pi * d.diameter / s)))
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        xy = np.column_stack([d.diameter / 2 * np.cos(t), d.diameter / 2 * np.sin(t)])
        names = ["inlet", "outlet", "side"]
    else:
        W, H = d.width, d.height
        nx, ny = max(2, int(np.ceil(W / s))), max(2, int(np.ceil(H / s)))
        xs = np.linspace(-W / 2, W / 2, nx + 1)
        ys = np.linspace(-H / 2, H / 2, ny + 1)
        pts = ([(x, -H / 2) for x in xs[:-1]] + [(W / 2, y) for y in ys[:-1]] +
               [(x, H / 2) for x in xs[::-1][:-1]] + [(-W / 2, y) for y in ys[::-1][:-1]])
        xy = np.array(pts, dtype=float)
        names = ["inlet", "outlet", "side_xmin", "side_xmax", "side_ymin", "side_ymax"]
    m = ZonedMesh(np.column_stack([xy, np.full(len(xy), z0)]), np.zeros((0, 3)), np.zeros(0), names)
    loop = list(range(len(xy)))
    nz = max(2, int(np.ceil((z1 - z0) / s)))
    zpos = np.linspace(z0, z1, nz + 1)[1:]
    side_id = 2
    end = extrude_loops(m, [loop], zpos, side_id)
    add_cap(m, [loop[::-1]], z0, 0, s)
    add_cap(m, end, z1, 1, s)
    if m.signed_volume() < 0:
        m.flip()
    if d.shape == "box":
        nrm = m.face_normals()
        sides = m.Z == side_id
        m.Z[sides & (nrm[:, 0] < -0.7)] = 2
        m.Z[sides & (nrm[:, 0] > 0.7)] = 3
        m.Z[sides & (nrm[:, 1] < -0.7)] = 4
        m.Z[sides & (nrm[:, 1] > 0.7)] = 5
    return m, names


def build_print_bodies(p, reg, phi_S, xs, ys, zs, spacing, origin, fill, wall, h):
    """Printable solid bodies (closed). Fill mode: lattice fused into a tube/duct shell."""
    out = {}
    hz = spacing[2]
    if fill and wall > 0:
        X = xs[:, None, None]
        Y = ys[None, :, None]
        Z = zs[None, None, :]
        lat_in = reg.lateral(X, Y)                       # domain wall (inner shell surface)
        outer = reg.lateral(X, Y, inset=-wall)
        sl = slab(Z, 0.0, reg.L)
        shell = np.maximum(np.maximum(outer, -lat_in), sl).astype(np.float32)
        if p.domain.gap <= 0:
            body = np.minimum(np.maximum(phi_S, sl), shell)
            body = np.pad(body, 1, constant_values=h)
            v, f = _mc(body, (origin[0] - h, origin[1] - h, origin[2] - hz), spacing)
            out["lattice_with_shell"] = ZonedMesh(v, f, np.zeros(len(f)), ["solid"]).merge_duplicate_vertices()
        else:
            for name, fld in (("lattice_insert", np.maximum(phi_S, sl)), ("shell", shell)):
                fld = np.pad(fld.astype(np.float32), 1, constant_values=h)
                v, f = _mc(fld, (origin[0] - h, origin[1] - h, origin[2] - hz), spacing)
                out[name] = ZonedMesh(v, f, np.zeros(len(f)), ["solid"]).merge_duplicate_vertices()
    else:
        sl = slab(zs[None, None, :], 0.0, reg.L) if fill else -1.0
        fld = np.maximum(phi_S, sl).astype(np.float32) if fill else phi_S
        fld = np.pad(fld, 1, constant_values=h)
        v, f = _mc(fld, (origin[0] - h, origin[1] - h, origin[2] - hz), spacing)
        out["lattice"] = ZonedMesh(v, f, np.zeros(len(f)), ["solid"]).merge_duplicate_vertices()
    return out
