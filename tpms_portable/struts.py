"""Strut (beam) lattices as a signed distance field, so they run through the same pipeline
as the TPMS lattices (voxel field -> marching cubes -> cleanup -> parts -> Fluent).

A strut lattice is a periodic set of struts between the nodes of a cubic unit cell: the
union of capsules (cylinders with spherical ends). The field is the distance to the nearest
strut axis minus the strut radius, in mm, negative inside the solid: the same sign as the
TPMS field. An optional fillet rounds the junctions, because sharp concave junctions are
where prism layers fail (as at the gyroid-wall wedge). The fillet is a smooth minimum of
the two nearest struts at each point, so it does not depend on the order of the struts and
the field is continuous across cell faces.

Cells (bonds = all node pairs at the nearest-neighbour distance of the node set):
  strut_kelvin   edges of the Kelvin cell (truncated octahedra on a BCC lattice), 4 per node:
                 the classic idealised open-cell foam
  strut_octet    all nearest neighbours of FCC: face diagonals + inner octahedron, 12 per node
  strut_bcc      body diagonals (centre to corners), 8 per node
  strut_fcc      face diagonals (corner to face centre)
  strut_cubic    simple cubic, 6 per node
  strut_diamond  diamond cubic bonds, 4 per node

Level for a strut lattice = strut radius / smallest cell edge.
"""
import itertools
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree

STRUT_TYPES = ["strut_kelvin", "strut_octet", "strut_bcc", "strut_fcc", "strut_cubic", "strut_diamond"]
STRUT_INFO = {
    "strut_kelvin": "Kelvin cell: idealised open-cell foam, 4 struts per node",
    "strut_octet": "octet truss: 12 struts per node, many small pores",
    "strut_bcc": "body-centred cubic: body diagonals, 8 struts per node",
    "strut_fcc": "face-centred cubic: face diagonals",
    "strut_cubic": "simple cubic: struts along x, y, z, straight open channels",
    "strut_diamond": "diamond: 4 struts per node",
}
NSUB = 3                      # sub-boxes per cell edge (each gets only the struts near it)


def is_strut(kind):
    return str(kind).startswith("strut_")


def _cell_nodes(kind):
    """Node fractional coordinates in the unit cube, node type, bond length (fractional)."""
    if kind == "strut_cubic":
        return np.zeros((1, 3)), np.zeros(1, int), 1.0
    if kind == "strut_bcc":
        return np.array([[0, 0, 0], [.5, .5, .5]], float), np.array([0, 1]), np.sqrt(3) / 2
    fcc = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]], float)
    if kind in ("strut_fcc", "strut_octet"):
        return fcc, np.array([0, 1, 1, 1]), np.sqrt(2) / 2
    if kind == "strut_diamond":
        n = np.vstack([fcc, fcc + 0.25])
        return n, np.zeros(len(n), int), np.sqrt(3) / 4
    if kind == "strut_kelvin":
        # vertices of the truncated octahedra (Voronoi cells of BCC): permutations of (0, q, 1/2)
        pts = {tuple(np.round(np.array(pm) % 1.0, 6))
               for q in (0.25, 0.75) for pm in itertools.permutations((0.0, q, 0.5))}
        n = np.array(sorted(pts))
        return n, np.zeros(len(n), int), np.sqrt(2) / 4
    raise ValueError(f"unknown strut lattice {kind}")


@lru_cache(maxsize=64)
def _all_segments(kind, reach):
    nodes, types, L = _cell_nodes(kind)
    offs = np.array(list(itertools.product(range(-reach, reach + 1), repeat=3)), float)
    P = (nodes[None, :, :] + offs[:, None, :]).reshape(-1, 3)
    T = np.tile(types, len(offs))
    pairs = np.array(sorted(cKDTree(P).query_pairs(L * (1 + 1e-6))), dtype=np.int64).reshape(-1, 2)
    d = np.linalg.norm(P[pairs[:, 0]] - P[pairs[:, 1]], axis=1)
    pairs = pairs[np.abs(d - L) < 1e-6]
    if kind == "strut_fcc":
        pairs = pairs[(T[pairs[:, 0]] == 0) != (T[pairs[:, 1]] == 0)]
    return P[pairs[:, 0]], P[pairs[:, 1]]


def unit_segments(kind, margin, box=((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))):
    """Struts (A, B) in fractional coordinates whose bounding box comes within `margin`
    (fractional) of `box`: this includes every strut closer than `margin` to a point of the box."""
    A, B = _all_segments(kind, int(np.ceil(margin + 1.0)))
    lo_b, hi_b = np.asarray(box[0]), np.asarray(box[1])
    lo, hi = np.minimum(A, B), np.maximum(A, B)
    keep = np.all((hi >= lo_b - margin) & (lo <= hi_b + margin), axis=1)
    return A[keep], B[keep]


@lru_cache(maxsize=64)
def _sub_segments(kind, mf, nsub):
    out = []
    for i, j, k in itertools.product(range(nsub), repeat=3):
        lo = np.array([i, j, k], float) / nsub
        out.append(unit_segments(kind, mf, (lo, lo + 1.0 / nsub)))
    return out


def coordination(kind):
    """Struts per node (self-check of the cell definitions)."""
    nodes, _, _ = _cell_nodes(kind)
    A, B = unit_segments(kind, 0.0)
    E = np.vstack([A, B])
    return [int(np.sum(np.all(np.abs(E - n) < 1e-6, axis=1))) for n in nodes]


def _smin(a, b, k):
    """Polynomial smooth minimum (fillet of size about k where a and b are close)."""
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def _two_nearest(ux, uy, uz, A, D, L2, cap2):
    """Squared distances to the nearest and second-nearest strut axis, capped at cap2."""
    d1 = np.full(ux.shape, cap2, np.float32)
    d2 = np.full(ux.shape, cap2, np.float32)
    for a, d, l2 in zip(A, D, L2):
        px, py, pz = ux - a[0], uy - a[1], uz - a[2]
        t = np.clip((px * d[0] + py * d[1] + pz * d[2]) * np.float32(1.0 / l2), 0.0, 1.0)
        px -= t * d[0]
        py -= t * d[1]
        pz -= t * d[2]
        s2 = px * px + py * py + pz * pz
        np.minimum(d2, np.maximum(d1, s2), out=d2)
        np.minimum(d1, s2, out=d1)
    return d1, d2


def strut_field(kind, X, Y, Z, cell, radius, fillet=0.5, rmax=None, nsub=NSUB):
    """Signed distance (mm) to the strut solid, negative inside.
    X, Y, Z: cell-phase coordinates in radians (core.tpms_cell_coords: rotation and phase
    already applied); cell: edge lengths (mm); radius: strut radius in mm, scalar or an
    array like X (grading); rmax: its largest value; fillet: fillet size / strut radius."""
    c = np.asarray(cell, dtype=float)
    shape = np.shape(X)
    radius = np.asarray(radius, dtype=np.float32)
    rmax = float(np.max(radius)) if rmax is None else float(rmax)
    fillet = max(float(fillet), 0.0)
    # beyond `cap` the field is only clipped; 2 fillets of headroom keep the sign right there
    cap = rmax + 2 * fillet * rmax + 0.02 * c.min()
    mf = float(np.ceil(cap / c.min() / 0.05 + 1e-9) * 0.05)
    subs = _sub_segments(kind, mf, nsub)
    two_pi = 2 * np.pi
    fr = [np.mod(np.asarray(W, dtype=float).ravel() / two_pi, 1.0) for W in (X, Y, Z)]
    ib = [np.minimum((f * nsub).astype(np.int64), nsub - 1) for f in fr]
    box = (ib[0] * nsub + ib[1]) * nsub + ib[2]
    order = np.argsort(box, kind="stable")
    starts = np.searchsorted(box[order], np.arange(nsub ** 3 + 1))
    u = [(fr[i] * c[i]).astype(np.float32) for i in range(3)]
    rad = np.broadcast_to(radius, shape).ravel() if radius.ndim else radius
    out = np.empty(len(order), np.float32)
    cap2 = np.float32(cap * cap)
    for b, (A, B) in enumerate(subs):
        idx = order[starts[b]:starts[b + 1]]
        if idx.size == 0:
            continue
        if len(A) == 0:
            out[idx] = cap
            continue
        Ac = (A * c).astype(np.float32)
        Dc = (B * c - A * c).astype(np.float32)
        L2 = np.einsum("ij,ij->i", Dc, Dc)
        d1, d2 = _two_nearest(u[0][idx], u[1][idx], u[2][idx], Ac, Dc, L2, cap2)
        d1 = np.sqrt(d1)
        r = rad[idx] if radius.ndim else radius
        if fillet > 0:
            k = np.maximum(np.float32(fillet) * r, np.float32(1e-6))
            d1 = _smin(d1, np.sqrt(d2), k)
        out[idx] = d1 - r
    return out.reshape(shape)


# ---------------------------------------------------------------------- porosity (unit cell)
_UNIT_MARGIN = 0.6           # struts up to this far from the cell; enough for radius <= 0.4


@lru_cache(maxsize=16)
def _unit_two_nearest(kind, m):
    """Distances to the two nearest struts at 2^m scrambled Sobol points of the unit cube
    (quasi-random: a regular grid miscounts struts that lie along the grid axes)."""
    from scipy.stats import qmc
    P = qmc.Sobol(3, scramble=True, seed=12345).random_base2(m).astype(np.float32)
    A, B = unit_segments(kind, _UNIT_MARGIN)
    A32 = A.astype(np.float32)
    D = (B - A).astype(np.float32)
    L2 = np.einsum("ij,ij->i", D, D)
    d1, d2 = _two_nearest(P[:, 0].copy(), P[:, 1].copy(), P[:, 2].copy(), A32, D, L2,
                          np.float32(_UNIT_MARGIN ** 2))
    return np.sqrt(d1), np.sqrt(d2)


def _unit_porosity(d1, d2, rel, fillet):
    if fillet <= 0:
        return float(np.mean(d1 >= rel))
    k = np.float32(max(fillet * rel, 1e-6))
    return float(np.mean(_smin(d1, d2, k) >= rel))


def strut_porosity(kind, rel_radius, fillet=0.5, m=15):
    """Porosity of a cubic unit cell for strut radius = rel_radius * cell."""
    d1, d2 = _unit_two_nearest(kind, m)
    return _unit_porosity(d1, d2, float(rel_radius), float(fillet))


def strut_radius_for_porosity(kind, target, fillet=0.5, m=17):
    """Strut radius / cell that gives the target porosity (bisection; porosity falls with r)."""
    d1, d2 = _unit_two_nearest(kind, m)
    lo, hi = 0.0, 0.4
    if _unit_porosity(d1, d2, hi, fillet) > target:
        return hi
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if _unit_porosity(d1, d2, mid, fillet) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
