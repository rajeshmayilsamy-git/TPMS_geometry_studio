"""Smooth CAD patches on a level surface G(p) = 0.

1. surface nets on a coarse grid (n per unit cell) give a quad layout with regular corners,
2. corners are relaxed on the surface, edges and interiors are projected onto G = 0,
3. each quad becomes one Bezier patch (degree 3 to 6) through the projected points.
Neighbours share the same edge curve, so the shell is closed without gluing.
"""
import numpy as np


def gradient(G, P, e):
    g = np.empty_like(P)
    for a in range(3):
        d = np.zeros(3)
        d[a] = e
        g[:, a] = (G(P + d) - G(P - d)) / (2 * e)
    return g


def project(G, P, e, iters=8, limit=None):
    """Newton projection along the gradient onto G = 0."""
    P = np.array(P, dtype=float)
    for _ in range(iters):
        v = G(P)
        g = gradient(G, P, e)
        s = (v / np.maximum(np.einsum("ij,ij->i", g, g), 1e-30))[:, None] * g
        if limit is not None:
            n = np.linalg.norm(s, axis=1)
            s *= np.minimum(1.0, limit / np.maximum(n, 1e-30))[:, None]
        P -= s
        if np.abs(s).max() < 1e-12:
            break
    return P


class NotManifold(RuntimeError):
    pass


class NoSurface(RuntimeError):
    """The block holds no part of the surface (possible where a new shape changes with position)."""


def surface_nets(G, lo, hi, step):
    """Quads (corner ids) and corners near G = 0; normals point to G > 0.
    A grid box crossed by several separate pieces of surface gets one corner per piece
    (pieces are found by walking over the box faces; a face with four crossings is
    decided by the sign at its centre, the same for both boxes that share it)."""
    ax = [np.arange(lo[a], hi[a] + step[a], step[a]) for a in range(3)]
    X = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
    n = X.shape[:3]
    v = G(X.reshape(-1, 3)).reshape(n)
    s = v > 0
    box = tuple(k - 1 for k in n)
    cr = []                                   # crossed edges: node index, point, direction
    for a in range(3):
        lo_s, hi_s = [slice(None)] * 3, [slice(None)] * 3
        lo_s[a], hi_s[a] = slice(0, -1), slice(1, None)
        s0, s1, v0, v1 = s[tuple(lo_s)], s[tuple(hi_s)], v[tuple(lo_s)], v[tuple(hi_s)]
        I = np.argwhere(s0 != s1)
        t = v0[tuple(I.T)] / (v0[tuple(I.T)] - v1[tuple(I.T)])
        P = X[tuple(I.T)].copy()
        P[:, a] += t * step[a]
        cr.append((I, P, s1[tuple(I.T)]))
    # active boxes: which of the 12 edges are crossed (edge = 4 * axis + 2 * db + dc)
    cell_id, edge_no, pts = [], [], []
    quads = []
    start = 0
    for a, (I, P, up) in enumerate(cr):
        b, c = (a + 1) % 3, (a + 2) % 3
        ok = ((I[:, b] >= 1) & (I[:, c] >= 1) & (I[:, b] < n[b] - 1) & (I[:, c] < n[c] - 1))
        ring = np.full((len(I), 4), -1)
        for k, (db, dc) in enumerate(((1, 1), (0, 1), (0, 0), (1, 0))):   # counter-clockwise about +a
            J = I.copy()
            J[:, b] -= db
            J[:, c] -= dc
            m = np.all((J >= 0) & (J < np.array(box)), axis=1)
            cell_id.append(np.ravel_multi_index(tuple(J[m].T), box))
            edge_no.append(np.full(int(m.sum()), a * 4 + db * 2 + dc))
            pts.append(P[m])
            ring[m, k] = np.arange(start, start + int(m.sum()))
            start += int(m.sum())
        q = ring[ok]
        q[~up[ok]] = q[~up[ok]][:, ::-1]
        quads.append(q)
    cell_id, edge_no, pts = np.concatenate(cell_id), np.concatenate(edge_no), np.vstack(pts)
    cells, ci = np.unique(cell_id, return_inverse=True)
    crossed = np.zeros((len(cells), 12), bool)
    crossed[ci, edge_no] = True
    base = np.column_stack(np.unravel_index(cells, box))
    links = []
    for m in range(3):
        u, w = (m + 1) % 3, (m + 2) % 3
        for o in (0, 1):
            U0, U1, W0, W1 = u * 4 + o, u * 4 + 2 + o, w * 4 + o * 2, w * 4 + o * 2 + 1
            four = crossed[:, [U0, U1, W0, W1]].sum(axis=1) == 4
            corner = base.copy()
            corner[:, m] += o
            mid = X[tuple(corner.T)].copy()
            mid[:, u] += 0.5 * step[u]
            mid[:, w] += 0.5 * step[w]
            same = np.zeros(len(cells), bool)
            if four.any():
                same[four] = (G(mid[four]) > 0) == s[tuple(corner[four].T)]
            E = [U0, U1, W0, W1]
            for i in range(4):
                for j in range(i + 1, 4):
                    on = crossed[:, E[i]] & crossed[:, E[j]] & ~four
                    pair = {E[i], E[j]}
                    if pair in ({U0, W1}, {U1, W0}):
                        on |= four & same
                    elif pair in ({U0, W0}, {U1, W1}):
                        on |= four & ~same
                    links.append((E[i], E[j], on))
    lab = np.tile(np.arange(12), (len(cells), 1))
    while True:
        old = lab.copy()
        for i, j, on in links:
            mn = np.minimum(lab[:, i], lab[:, j])
            lab[:, i] = np.where(on, mn, lab[:, i])
            lab[:, j] = np.where(on, mn, lab[:, j])
        if np.array_equal(old, lab):
            break
    corner_key = ci * 12 + lab[ci, edge_no]
    Q = corner_key[np.vstack(quads)]
    used, inv = np.unique(corner_key, return_inverse=True)
    acc = np.zeros((len(used), 3))
    np.add.at(acc, inv, pts)
    C = acc / np.bincount(inv)[:, None]
    Q = np.searchsorted(used, Q)
    keep = np.unique(Q)                       # corners used by a patch
    return C[keep], np.searchsorted(keep, Q)


def edge_table(Q):
    E = np.stack([Q, np.roll(Q, -1, axis=1)], -1).reshape(-1, 2)
    key = np.sort(E, axis=1)
    U, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return U, inv.reshape(-1, 4), (E[:, 0] < E[:, 1]).reshape(-1, 4), cnt


def relax(G, C, Q, e, iters, limit):
    U, _, _, cnt = edge_table(Q)
    fixed = np.zeros(len(C), bool)
    fixed[U[cnt == 1].ravel()] = True
    deg = np.bincount(U.ravel(), minlength=len(C))[:, None]
    for _ in range(iters):
        S = np.zeros_like(C)
        np.add.at(S, U[:, 0], C[U[:, 1]])
        np.add.at(S, U[:, 1], C[U[:, 0]])
        N = C + 0.5 * (S / deg - C)
        N[fixed] = C[fixed]
        C = project(G, N, e, 4, limit)
    return C


def bezier_interp(p):
    """Matrix taking samples at i/p to Bezier control points of degree p."""
    from math import comb
    t = np.arange(p + 1) / p
    B = np.array([[comb(p, j) * x ** j * (1 - x) ** (p - j) for j in range(p + 1)] for x in t])
    return np.linalg.inv(B)


def bernstein(p, t):
    from math import comb
    t = np.asarray(t, float)
    return np.stack([comb(p, j) * t ** j * (1 - t) ** (p - j) for j in range(p + 1)], -1)


def patches(G, lo, hi, step, degree=4, keep=None, relax_iters=12):
    """Returns corners C, quads Q, edges U, edge ids per quad, orientation flags,
    edge control points (E, p+1, 3), patch control points (Q, p+1, p+1, 3)."""
    e = 1e-4 * float(min(step))
    lim = 0.35 * float(min(step))
    C, Q = surface_nets(G, np.asarray(lo, float), np.asarray(hi, float), np.asarray(step, float))
    if len(Q) == 0:
        raise NoSurface("no surface in this block")
    U, eid, fwd, cnt = edge_table(Q)
    if np.any(cnt > 2):
        raise NotManifold(f"{int(np.sum(cnt > 2))} edges shared by more than two patches")
    C = project(G, C, e, 12, lim)
    C = relax(G, C, Q, e, relax_iters, lim)
    if keep is not None:
        k = keep(C[Q])
        Q = Q[k]
        used, Q = np.unique(Q, return_inverse=True)
        Q = Q.reshape(-1, 4)
        C = C[used]
        U, eid, fwd, cnt = edge_table(Q)
    p = degree
    t = np.arange(p + 1) / p
    ES = C[U[:, 0]][:, None] * (1 - t)[None, :, None] + C[U[:, 1]][:, None] * t[None, :, None]
    ES[:, 1:-1] = project(G, ES[:, 1:-1].reshape(-1, 3), e, 12, lim).reshape(len(U), p - 1, 3)
    M = bezier_interp(p)
    EC = np.einsum("ij,ejk->eik", M, ES)
    EC[:, 0], EC[:, -1] = C[U[:, 0]], C[U[:, 1]]

    def side(i):
        s = ES[eid[:, i]]
        return np.where(fwd[:, i][:, None, None], s, s[:, ::-1])
    s0, s1, s2, s3 = side(0), side(1), side(2)[:, ::-1], side(3)[:, ::-1]
    u, w = t[None, :, None, None], t[None, None, :, None]
    S = ((1 - w) * s0[:, :, None] + w * s2[:, :, None] + (1 - u) * s3[:, None, :] + u * s1[:, None, :]
         - ((1 - u) * (1 - w) * C[Q[:, 0]][:, None, None] + u * (1 - w) * C[Q[:, 1]][:, None, None]
            + u * w * C[Q[:, 2]][:, None, None] + (1 - u) * w * C[Q[:, 3]][:, None, None]))
    inner = S[:, 1:-1, 1:-1]
    S[:, 1:-1, 1:-1] = project(G, inner.reshape(-1, 3), e, 12, lim).reshape(inner.shape)
    PC = np.einsum("ai,bj,qijk->qabk", M, M, S)

    def eside(i):
        s = EC[eid[:, i]]
        return np.where(fwd[:, i][:, None, None], s, s[:, ::-1])
    PC[:, :, 0], PC[:, -1, :], PC[:, :, -1], PC[:, 0, :] = eside(0), eside(1), eside(2)[:, ::-1], eside(3)[:, ::-1]
    return C, Q, U, eid, fwd, EC, PC


def evaluate(PC, u, w):
    p = PC.shape[1] - 1
    return np.einsum("ia,jb,qabk->qijk", bernstein(p, u), bernstein(p, w), PC)


def deviation(G, PC, e, n=7):
    """Distance from the patches to the exact surface (mm): max and rms."""
    t = (np.arange(n) + 0.5) / n
    P = evaluate(PC, t, t).reshape(-1, 3)
    d = np.abs(G(P)) / np.maximum(np.linalg.norm(gradient(G, P, e), axis=1), 1e-12)
    return float(d.max()), float(np.sqrt(np.mean(d ** 2)))


def normal_jump(Q, eid, fwd, PC, n=5):
    """Largest angle (deg) between the normals of two patches along their shared edges."""
    p = PC.shape[1] - 1
    t = (np.arange(n) + 0.5) / n
    B = bernstein(p, t)
    D = p * (bernstein(p - 1, t))
    dB = np.concatenate([np.zeros((n, 1)), D], 1) - np.concatenate([D, np.zeros((n, 1))], 1)
    zero, one = np.array([0.0]), np.array([1.0])

    def nrm(Bu, dBu, Bw, dBw):
        du = np.einsum("ia,jb,qabk->qijk", dBu, Bw, PC)
        dw = np.einsum("ia,jb,qabk->qijk", Bu, dBw, PC)
        c = np.cross(du, dw)
        return (c / np.linalg.norm(c, axis=-1, keepdims=True)).reshape(len(PC), n, 3)

    def d1(x):
        d = p * bernstein(p - 1, x)
        return np.concatenate([np.zeros((1, 1)), d], 1) - np.concatenate([d, np.zeros((1, 1))], 1)
    N = [nrm(B, dB, bernstein(p, zero), d1(zero)), nrm(bernstein(p, one), d1(one), B, dB),
         nrm(B, dB, bernstein(p, one), d1(one))[:, ::-1], nrm(bernstein(p, zero), d1(zero), B, dB)[:, ::-1]]
    NE = np.full((int(eid.max()) + 1, 2, n, 3), np.nan)
    for i in range(4):
        v = np.where(fwd[:, i][:, None, None], N[i], N[i][:, ::-1])
        NE[eid[:, i], np.where(fwd[:, i], 0, 1)] = v
    c = np.einsum("eik,eik->ei", NE[:, 0], NE[:, 1])
    a = np.degrees(np.arccos(np.clip(c, -1, 1)))
    return float(np.nanmax(a)), float(np.nanmean(a))


def write_brep_body(path, shells, closed=False):
    """Write all patches as ONE body in the CAD kernel's own text format (OpenCASCADE BREP, mm).

    shells: list of patches() results. The body is open, so it is only a cutting tool for the
    trim in cad.py. One body matters: the kernel does not intersect the faces of one body with
    each other, which makes the trim many times faster than with separate faces."""
    g = lambda P: " ".join(f"{x:.16g}" for x in np.ravel(P))
    curves, pcurves, surfs, shapes = [], [], [], []
    # shapes refer to each other counted from the end of the list, so collect (text, children) first
    Ve, Ed, Wi, Fa, Sh, So = "Ve", "Ed", "Wi", "Fa", "Sh", "So"
    side = [("0 0", "1 0"), ("1 0", "0 1"), ("1 1", "-1 0"), ("0 1", "0 -1")]      # start, direction
    side_rev = [("1 0", "-1 0"), ("1 1", "0 -1"), ("0 1", "1 0"), ("0 0", "0 1")]
    pcurves = [f"1 {a} {b}" for a, b in side + side_rev]        # only 8 different straight lines
    face_ids = []
    for C, Q, U, eid, fwd, EC, PC in shells:
        p = PC.shape[1] - 1
        knots = f"0 {p + 1} 1 {p + 1}"
        v0, e0, c0, s0 = len(shapes), len(shapes) + len(C), len(curves), len(surfs)
        for c in C:
            shapes.append((Ve, f"1e-07\n{g(c)}\n0 0\n\n0101101", ()))
        uses = [[] for _ in U]
        for q in range(len(Q)):
            for k in range(4):
                uses[eid[q, k]].append(f"2  {k + (1 if fwd[q, k] else 5)} {s0 + q + 1} 0 0 1\n")
        for i, ((a, b), K) in enumerate(zip(U, EC)):
            curves.append(f"7 0 0 {p} {p + 1} 2 {g(K)} {knots}")
            shapes.append((Ed, f" 1e-07 1 1 0\n1  {c0 + i + 1} 0 0 1\n{''.join(uses[i])}0\n\n0101000",
                           (("+", v0 + a), ("-", v0 + b))))
        for q, K in enumerate(PC):
            surfs.append(f"9 0 0 0 0 {p} {p} {p + 1} {p + 1} 2 2 {g(K)}\n0 {p + 1}\n1 {p + 1}\n\n0 {p + 1}\n1 {p + 1}\n")
            shapes.append((Wi, "\n0101100", tuple(("+" if fwd[q, k] else "-", e0 + eid[q, k]) for k in range(4))))
            shapes.append((Fa, f"0  1e-07 {s0 + q + 1} 0\n\n0101000", (("+", len(shapes) - 1),)))
            face_ids.append(len(shapes) - 1)
    shapes.append((Sh, "\n0101100" if closed else "\n0101000", tuple(("+", i) for i in face_ids)))
    shapes.append((So, "\n1100000", (("+", len(shapes) - 1),)))
    n = len(shapes)
    with open(path, "w", newline="\n") as fh:
        fh.write("DBRep_DrawableShape\n\nCASCADE Topology V1, (c) Matra-Datavision\nLocations 0\n")
        fh.write(f"Curve2ds {len(pcurves)}\n" + "\n".join(pcurves) + "\n")
        fh.write(f"Curves {len(curves)}\n" + "\n".join(curves) + "\n")
        fh.write("Polygon3D 0\nPolygonOnTriangulations 0\n")
        fh.write(f"Surfaces {len(surfs)}\n" + "\n".join(surfs) + "\n")
        fh.write(f"Triangulations 0\n\nTShapes {n}\n")
        for kind, text, kids in shapes:
            fh.write(f"{kind}\n{text}\n" + " ".join(f"{o}{n - i} 0" for o, i in kids) + (" *\n" if kids else "*\n"))
        fh.write("\n+1 0 \n")


def subset(res, mask):
    """Keep only some patches of a patches() result."""
    C, Q, U, eid, fwd, EC, PC = res
    Q, PC, eid, fwd = Q[mask], PC[mask], eid[mask], fwd[mask]
    eu, einv = np.unique(eid, return_inverse=True)
    U, EC = U[eu], EC[eu]
    vu, vinv = np.unique(Q, return_inverse=True)
    return C[vu], vinv.reshape(-1, 4), np.searchsorted(vu, U), einv.reshape(-1, 4), fwd, EC, PC


OFFSETS = [(-.37, -.41, -.43), (-.5, -.5, -.5), (-.25, -.25, -.25), (-.12, -.31, -.77), (-.02, -.03, -.04)]


def best_layout(G, lo, cell, tol, log=print, skip=0, probes=()):
    """Coarsest patch grid (per unit cell) that follows G = 0 within tol and has smooth seams.
    Tested on a block of 1.5 cells, which shows every local shape of a periodic surface.
    probes: more corners of test blocks, for surfaces that change from cell to cell (the same patch grid
    is tested there, so the layout must work in every block).
    skip: ignore that many good layouts (used when a trim failed and another one is tried)."""
    cell = np.asarray(cell, float)
    best = None
    for n in (5, 6, 7, 8, 10, 12, 14, 16):
        step = cell / n
        shifts = [np.zeros(3)] + [np.round((np.asarray(q) - lo) / step) * step for q in probes]
        for o in OFFSETS:
            dev = jump = 0.0
            for sh in shifts:
                start = np.asarray(lo) + np.array(o) * step + sh
                try:
                    r = patches(G, start, start + 1.5 * cell, step)
                except NoSurface:
                    continue                     # nothing to check in this block
                except NotManifold:
                    dev = np.inf
                    break
                d1, _ = deviation(G, r[6], 1e-4 * float(step.min()))
                j1, _ = normal_jump(r[1], r[3], r[4], r[6])
                dev, jump = max(dev, d1), max(jump, j1)
                if not np.isfinite(dev + jump) or dev >= tol or jump >= 30:
                    break
            if not np.isfinite(dev + jump):
                continue
            if dev < tol and jump < 15:
                if skip:
                    skip -= 1
                    break                        # next grid size, not just the next offset
                return dict(n=n, offset=o, deviation=dev, jump=jump)
            if dev < tol and jump < 30 and (best is None or jump < best["jump"]):
                best = dict(n=n, offset=o, deviation=dev, jump=jump)
    if best:
        log(f"[cad] patch seams show up to {best['jump']:.0f} deg here (thin necks in this lattice)")
        return best
    raise RuntimeError("No clean patch layout for this lattice: the level is too close to a pinch, where the "
                       "surface has very thin necks. Change the porosity a little, or use the fast surface.")
