"""Surface mesh utilities: zoned triangle meshes, boundary loops, planar caps (gmsh),
extrusion, Taubin smoothing, zone-preserving decimation and quality metrics.

All meshes are triangle meshes with one zone id per face. Orientation convention for
fluid domains: normals point OUT of the fluid.
"""
import numpy as np
from scipy import sparse


def funique(a):
    """Sorted unique values via sort + mask. numpy 2.5's default (hash-based) np.unique
    was up to 50x slower on the large integer arrays used here."""
    a = np.sort(np.ravel(a))
    if a.size == 0:
        return a
    return a[np.r_[True, a[1:] != a[:-1]]]


# ----------------------------------------------------------------------------------------
class ZonedMesh:
    """Triangle mesh with a zone id per face and a list of zone names."""

    def __init__(self, V, F, Z, names):
        self.V = np.asarray(V, dtype=np.float64)
        self.F = np.asarray(F, dtype=np.int64).reshape(-1, 3)
        self.Z = np.asarray(Z, dtype=np.int32).reshape(-1)
        self.names = list(names)

    # -- basic ---------------------------------------------------------------------------
    def copy(self):
        return ZonedMesh(self.V.copy(), self.F.copy(), self.Z.copy(), list(self.names))

    def zone_id(self, name):
        return self.names.index(name)

    def zone_faces(self, name):
        return np.where(self.Z == self.zone_id(name))[0]

    def used_zones(self):
        return [n for i, n in enumerate(self.names) if np.any(self.Z == i)]

    def face_areas(self):
        t = self.V[self.F]
        return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)

    def face_normals(self):
        t = self.V[self.F]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)

    def centroids(self):
        return self.V[self.F].mean(axis=1)

    def signed_volume(self, faces=None):
        F = self.F if faces is None else self.F[faces]
        t = self.V[F]
        return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)

    def compact(self):
        used = funique(self.F)
        remap = -np.ones(len(self.V), dtype=np.int64)
        remap[used] = np.arange(len(used))
        self.V = self.V[used]
        self.F = remap[self.F]
        return self

    def merge_duplicate_vertices(self, tol=1e-9):
        key = np.round(self.V / tol).astype(np.int64)
        _, idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        self.V = self.V[idx]
        self.F = inv.reshape(-1)[self.F]
        self.remove_degenerate()
        return self

    def remove_degenerate(self):
        F = self.F
        ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
        ok &= self.face_areas() > 1e-14
        self.F, self.Z = F[ok], self.Z[ok]
        # duplicate faces (same vertex set)
        s = np.sort(self.F, axis=1)
        _, keep = np.unique(s, axis=0, return_index=True)
        keep.sort()
        self.F, self.Z = self.F[keep], self.Z[keep]
        return self

    def flip(self, faces=None):
        if faces is None:
            self.F = self.F[:, ::-1].copy()
        else:
            self.F[faces] = self.F[faces][:, ::-1]
        return self

    # -- topology -------------------------------------------------------------------------
    def edge_info(self):
        """Return directed edges (E,2), undirected key, counts per undirected edge."""
        F = self.F
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        n = len(self.V)
        lo, hi = np.minimum(e[:, 0], e[:, 1]), np.maximum(e[:, 0], e[:, 1])
        key = lo * n + hi
        uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        return e, key, uk, inv, cnt

    def check(self):
        """Watertight / manifold / orientation checks."""
        e, key, uk, inv, cnt = self.edge_info()
        boundary = int(np.sum(cnt == 1))
        nonmanifold = int(np.sum(cnt > 2))
        # orientation: in a consistent closed mesh each undirected edge appears once per direction
        n = len(self.V)
        dkey = e[:, 0] * n + e[:, 1]
        _, dcnt = np.unique(dkey, return_counts=True)
        bad_orient = int(np.sum(dcnt > 1))
        shells = self.shells()
        vols = [self.signed_volume(s) for s in shells]
        return dict(vertices=int(len(self.V)), faces=int(len(self.F)),
                    boundary_edges=boundary, nonmanifold_edges=nonmanifold,
                    orientation_conflicts=bad_orient,
                    watertight=(boundary == 0 and nonmanifold == 0),
                    consistent=(bad_orient == 0),
                    shells=len(shells), shell_volumes=[float(v) for v in vols],
                    volume=float(sum(vols)))

    def shells(self):
        """Face index arrays of edge-connected components."""
        from scipy.sparse.csgraph import connected_components
        F = self.F
        nf = len(F)
        e, key, uk, inv, cnt = self.edge_info()
        face_of_edge = np.tile(np.arange(nf), 3)
        order = np.argsort(inv, kind="stable")
        inv_s, f_s = inv[order], face_of_edge[order]
        same = inv_s[1:] == inv_s[:-1]
        a, b = f_s[:-1][same], f_s[1:][same]
        g = sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(nf, nf))
        ncomp, lab = connected_components(g, directed=False)
        return [np.where(lab == i)[0] for i in range(ncomp)]

    def orient(self, outer_zones):
        """Give all faces of each shell the same winding, then normals out of the fluid: a shell
        with a face in outer_zones encloses the fluid, any other shell is a hole in it."""
        from scipy.sparse.csgraph import breadth_first_order
        e, key, uk, inv, cnt = self.edge_info()
        nf = len(self.F)
        order = np.argsort(inv, kind="stable")
        starts = np.r_[0, np.cumsum(cnt)[:-1]][cnt == 2]
        i, j = order[starts], order[starts + 1]
        a, b = i % nf, j % nf
        rel = np.where(e[i, 0] == e[j, 0], -1.0, 1.0)            # same direction: one of them is flipped
        g = sparse.coo_matrix((np.r_[rel, rel], (np.r_[a, b], np.r_[b, a])), shape=(nf, nf)).tocsr()
        outer = np.isin(self.Z, [self.names.index(n) for n in outer_zones if n in self.names])
        for s in self.shells():
            seq, pred = breadth_first_order(g, s[0], directed=False)
            r = np.asarray(g[pred[seq[1:]], seq[1:]]).ravel()
            sign = {int(s[0]): 1.0}
            for f, p, k in zip(seq[1:].tolist(), pred[seq[1:]].tolist(), r.tolist()):
                sign[f] = sign[p] * k
            sg = np.array([sign[f] for f in s.tolist()])
            self.flip(s[sg < 0])
            if (self.signed_volume(s) > 0) != bool(outer[s].any()):
                self.flip(s)
        return self

    def boundary_loops(self):
        """Closed loops of boundary edges, each a list of vertex ids in the direction the
        edge appears in its (single) face."""
        e, key, uk, inv, cnt = self.edge_info()
        bmask = cnt[inv] == 1
        be = e[bmask]
        nxt = {}
        for a, b in be:
            if a in nxt:
                raise RuntimeError("Pinched boundary (vertex with two outgoing boundary edges). "
                                   "Change the voxel size slightly and regenerate.")
            nxt[int(a)] = int(b)
        loops, seen = [], set()
        for start in list(nxt.keys()):
            if start in seen:
                continue
            loop, v = [], start
            while v not in seen:
                seen.add(v)
                loop.append(v)
                v = nxt[v]
            loops.append(loop)
        return loops

    # -- conversion -----------------------------------------------------------------------
    def to_pyvista(self):
        import pyvista as pv
        faces = np.hstack([np.full((len(self.F), 1), 3), self.F]).ravel()
        pd = pv.PolyData(self.V, faces)
        pd.cell_data["zone"] = self.Z
        return pd

    def submesh(self, zone_names):
        ids = [self.zone_id(n) for n in zone_names]
        m = np.isin(self.Z, ids)
        out = ZonedMesh(self.V, self.F[m], self.Z[m], self.names)
        return out.compact()

    @staticmethod
    def concatenate(meshes, names):
        """Concatenate meshes whose zone ids already refer to `names`."""
        V, F, Z, off = [], [], [], 0
        for m in meshes:
            V.append(m.V)
            F.append(m.F + off)
            Z.append(m.Z)
            off += len(m.V)
        return ZonedMesh(np.vstack(V), np.vstack(F), np.concatenate(Z), names)


# ----------------------------------------------------------------------------------------
def polygon_signed_area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def point_in_polygon(pt, P):
    x, y = pt
    xi, yi = P[:, 0], P[:, 1]
    xj, yj = np.roll(xi, 1), np.roll(yi, 1)
    cond = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-300) + xi)
    return bool(np.sum(cond) % 2)


def triangulate_planar_loops(V, loops, z, max_size, log=None):
    """Triangulate the planar region bounded by `loops` (vertex ids into V, all at height z).
    Loops follow the mesh orientation, so outer loops and holes have opposite signed areas.
    Boundary vertices are kept exactly (each segment meshed with 2 nodes).
    Returns (new_vertices (k,3), triangles (m,3)) where triangle indices < len(V) refer to V
    and indices >= len(V) refer to new vertices."""
    import gmsh
    P2 = [V[l][:, :2] for l in loops]
    areas = np.array([polygon_signed_area(p) for p in P2])
    outer_sign = np.sign(areas[np.argmax(np.abs(areas))])
    outers = [i for i in range(len(loops)) if np.sign(areas[i]) == outer_sign]
    holes = [i for i in range(len(loops)) if np.sign(areas[i]) != outer_sign]
    owner = {}
    for hi in holes:
        best, best_a = None, np.inf
        for oi in outers:
            if abs(areas[oi]) < best_a and point_in_polygon(P2[hi][0], P2[oi]):
                best, best_a = oi, abs(areas[oi])
        if best is None:
            raise RuntimeError("Cap triangulation: a hole loop is not inside any outer loop.")
        owner.setdefault(best, []).append(hi)

    if not gmsh.isInitialized():
        gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("cap")
    geo = gmsh.model.geo
    pt_of_vertex = {}

    def make_loop(li):
        ids = loops[li]
        n = len(ids)
        pts = V[ids]
        seg = np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1)
        lc = np.maximum(0.5 * (seg + np.roll(seg, 1)), 1e-6)
        ptags = []
        for k, vid in enumerate(ids):
            if vid not in pt_of_vertex:
                pt_of_vertex[vid] = geo.addPoint(pts[k, 0], pts[k, 1], z, float(lc[k]))
            ptags.append(pt_of_vertex[vid])
        lines = [geo.addLine(ptags[k], ptags[(k + 1) % n]) for k in range(n)]
        return geo.addCurveLoop(lines), lines

    all_lines = []
    for oi in outers:
        cl, lines = make_loop(oi)
        all_lines += lines
        hl = []
        for hi in owner.get(oi, []):
            c, l2 = make_loop(hi)
            hl.append(c)
            all_lines += l2
        geo.addPlaneSurface([cl] + hl)
    geo.synchronize()
    for l in all_lines:
        gmsh.model.mesh.setTransfiniteCurve(l, 2)
    gmsh.option.setNumber("Mesh.MeshSizeMax", float(max_size))
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.model.mesh.generate(2)

    tags, coords, _ = gmsh.model.mesh.getNodes()
    coords = coords.reshape(-1, 3)
    tag2idx = {}
    for vid, ptag in pt_of_vertex.items():
        nt, _, _ = gmsh.model.mesh.getNodes(0, ptag)
        tag2idx[int(nt[0])] = vid
    new_xyz = []
    nV = len(V)
    for t, c in zip(tags, coords):
        t = int(t)
        if t not in tag2idx:
            tag2idx[t] = nV + len(new_xyz)
            new_xyz.append([c[0], c[1], z])
    etags, enodes = gmsh.model.mesh.getElementsByType(2)
    tris = np.array([tag2idx[int(t)] for t in enodes], dtype=np.int64).reshape(-1, 3)
    gmsh.model.remove()
    return np.array(new_xyz, dtype=np.float64).reshape(-1, 3), tris


def layer_positions(z_start, z_end, d0, dmax, ratio=1.15):
    """Planes from z_start (excluded) to z_end (included), first step d0 growing to dmax."""
    L = abs(z_end - z_start)
    sgn = np.sign(z_end - z_start)
    steps, s = [], d0
    while sum(steps) < L:
        steps.append(s)
        s = min(s * ratio, dmax)
    steps = np.array(steps) * (L / sum(steps))
    return z_start + sgn * np.cumsum(steps)


def extrude_loops(mesh, loops, z_positions, zone, coarsen_ratio=1.6, min_ring=24):
    """Extrude boundary loops of `mesh` (vertices on a common plane) through z_positions.
    New faces get zone id `zone` and are oriented consistently with the existing faces
    (an existing edge a->b is used as b->a by the new faces).
    When the axial step grows above coarsen_ratio x the mean ring edge, the ring is halved
    with a 2:1 transition row, so triangles stay well shaped far from the lattice.
    Returns the new loops (vertex ids) at the last plane."""
    V = list(mesh.V)
    newF = []
    out_loops = []
    zprev0 = None
    for loop in loops:
        ring = list(loop)
        zprev = float(mesh.V[ring[0], 2])
        for zk in z_positions:
            n = len(ring)
            P = np.array([V[i] for i in ring])
            edge = float(np.mean(np.linalg.norm(P - np.roll(P, -1, axis=0), axis=1)))
            step = abs(zk - zprev)
            nb = len(V)
            if step > coarsen_ratio * edge and n >= min_ring:
                # 2:1 transition: keep even vertices; an odd ring keeps one regular quad
                keep = list(range(0, n - (n % 2), 2))
                V.extend(np.column_stack([P[keep, :2], np.full(len(keep), zk)]))
                coarse = list(range(nb, nb + len(keep)))
                m = len(keep)
                for j in range(m):
                    i0 = keep[j]
                    a, b = ring[i0], ring[(i0 + 1) % n]
                    A = coarse[j]
                    if j < m - 1 or n % 2 == 0:
                        c = ring[(i0 + 2) % n]
                        C = coarse[(j + 1) % m]
                        newF += [[b, a, A], [c, b, A], [c, A, C]]
                    else:
                        # odd ring: last span covers 3 fine edges -> transition + one quad
                        c = ring[(i0 + 2) % n]
                        d_ = ring[(i0 + 3) % n]
                        C = coarse[0]
                        newF += [[b, a, A], [c, b, A], [d_, c, A], [d_, A, C]]
                ring = coarse
            else:
                V.extend(np.column_stack([P[:, :2], np.full(n, zk)]))
                nring = list(range(nb, nb + n))
                for k in range(n):
                    a, b = ring[k], ring[(k + 1) % n]          # edge a->b exists in old faces
                    a2, b2 = nring[k], nring[(k + 1) % n]
                    newF.append([b, a, a2])
                    newF.append([b, a2, b2])
                ring = nring
            zprev = zk
        out_loops.append(ring)
    mesh.V = np.array(V)
    if newF:
        mesh.F = np.vstack([mesh.F, np.array(newF, dtype=np.int64)])
        mesh.Z = np.concatenate([mesh.Z, np.full(len(newF), zone, dtype=np.int32)])
    return out_loops


def add_cap(mesh, loops, z, zone, max_size):
    """Close the planar loops with a triangulated cap, oriented consistently."""
    newV, tris = triangulate_planar_loops(mesh.V, loops, z, max_size)
    base = len(mesh.V)
    mesh.V = np.vstack([mesh.V, newV]) if len(newV) else mesh.V
    # orientation: boundary edge a->b in existing faces must appear as b->a in the cap
    a, b = loops[0][0], loops[0][1]
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    same = np.any((e[:, 0] == a) & (e[:, 1] == b))
    oppo = np.any((e[:, 0] == b) & (e[:, 1] == a))
    if not (same or oppo):
        raise RuntimeError("Cap triangulation lost a boundary edge.")
    if same:
        tris = tris[:, ::-1]
    mesh.F = np.vstack([mesh.F, tris])
    mesh.Z = np.concatenate([mesh.Z, np.full(len(tris), zone, dtype=np.int32)])
    return len(tris)


# ----------------------------------------------------------------------------------------
def taubin_smooth(mesh, free_mask, iterations=10, lam=0.5, mu=-0.53, constrain=None):
    """Taubin (lambda/mu) smoothing of the vertices flagged in free_mask. Others fixed.
    constrain(V_new, V_old) -> V maps vertices back onto constraint surfaces after every
    step (duct wall, end planes). Steps that would flip a triangle are undone locally."""
    if iterations <= 0 or not np.any(free_mask):
        return
    F = mesh.F
    n = len(mesh.V)
    i = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    j = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    A = sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(axis=1)).ravel()
    Dinv = sparse.diags(1.0 / np.maximum(deg, 1))
    W = Dinv @ A
    V = mesh.V.copy()
    fm = free_mask[:, None]

    def normals(P):
        t = P[F]
        return np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])

    for _ in range(iterations):
        for f in (lam, mu):
            n0 = normals(V)
            Lv = W @ V - V
            Vn = np.where(fm, V + f * Lv, V)
            if constrain is not None:
                Vn = constrain(Vn, V)
            # undo the move for vertices of faces that would flip or collapse
            for _guard in range(5):
                n1 = normals(Vn)
                dot = np.einsum("ij,ij->i", n0, n1)
                badf = dot <= 0.05 * np.einsum("ij,ij->i", n0, n0)
                if not np.any(badf):
                    break
                bv = funique(F[badf])
                Vn[bv] = V[bv]
            V = Vn
    mesh.V = V


def _tri_pairs_intersect(A, B):
    """Separating-axis test for triangle pairs A[i] vs B[i] (k,3,3). True = intersect.
    Axes are tested one after another on the still-undecided pairs only: most pairs are
    separated by one of the two face normals, so the 9 edge-edge axes run on few pairs."""
    k = len(A)
    alive = np.ones(k, dtype=bool)
    scale = np.abs(A).max() + np.abs(B).max() + 1.0
    eA = [A[:, 1] - A[:, 0], A[:, 2] - A[:, 1], A[:, 0] - A[:, 2]]
    eB = [B[:, 1] - B[:, 0], B[:, 2] - B[:, 1], B[:, 0] - B[:, 2]]
    axes = [lambda i: np.cross(eA[0][i], eA[1][i]), lambda i: np.cross(eB[0][i], eB[1][i])]
    for a_ in range(3):
        for b_ in range(3):
            axes.append(lambda i, a_=a_, b_=b_: np.cross(eA[a_][i], eB[b_][i]))
    for axf in axes:
        idx = np.flatnonzero(alive)
        if len(idx) == 0:
            break
        ax = axf(idx)
        n = np.sqrt(np.einsum("ij,ij->i", ax, ax))
        ok = n > 1e-12 * scale * scale
        pa = np.einsum("kij,kj->ki", A[idx], ax)
        pb = np.einsum("kij,kj->ki", B[idx], ax)
        tol = 1e-9 * n * scale
        sep = (pa.max(axis=1) < pb.min(axis=1) + tol) | (pb.max(axis=1) < pa.min(axis=1) + tol)
        alive[idx[sep & ok]] = False
    return alive


def find_self_intersections(mesh, faces=None, cell=None):
    """Indices of faces (within `faces`) that intersect another non-adjacent face of the
    subset. Uniform-grid hashing + exact separating-axis triangle test (vectorized)."""
    V, F = mesh.V, mesh.F
    idx = np.arange(len(F)) if faces is None else np.asarray(faces)
    if len(idx) < 2:
        return np.zeros(0, dtype=np.int64)
    T = V[F[idx]]
    lo, hi = T.min(axis=1), T.max(axis=1)
    if cell is None:
        cell = 2.0 * float(np.median(np.linalg.norm(T[:, 1] - T[:, 0], axis=1)))
    g0 = np.floor(lo / cell).astype(np.int64)
    g1 = np.floor(hi / cell).astype(np.int64)
    cells, owners = [], []
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                c = g0 + np.array([dx, dy, dz])
                ok = np.all(c <= g1, axis=1)
                cells.append(c[ok]); owners.append(np.flatnonzero(ok))
    cells = np.vstack(cells); owners = np.concatenate(owners)
    key = (cells[:, 0] * 73856093) ^ (cells[:, 1] * 19349663) ^ (cells[:, 2] * 83492791)
    order = np.argsort(key, kind="stable")
    key, owners = key[order], owners[order]
    # all pairs inside each hash bucket, vectorized by offset d
    pa, pb = [], []
    d = 1
    while d < len(key):
        same = key[:-d] == key[d:]
        if not np.any(same):
            break
        pa.append(owners[:-d][same]); pb.append(owners[d:][same])
        d += 1
    if not pa:
        return np.zeros(0, dtype=np.int64)
    pa, pb = np.concatenate(pa), np.concatenate(pb)
    n_ = len(idx)
    lo_, hi_ = np.minimum(pa, pb), np.maximum(pa, pb)
    # sort + mask instead of np.unique: numpy 2.5's hash-based unique was 50x slower here
    pk = np.sort(lo_ * n_ + hi_)
    pk = pk[np.r_[True, pk[1:] != pk[:-1]]]
    pa, pb = pk // n_, pk % n_
    keep = pa != pb
    pa, pb = pa[keep], pb[keep]
    box = np.all(lo[pa] <= hi[pb], axis=1) & np.all(lo[pb] <= hi[pa], axis=1)
    pa, pb = pa[box], pb[box]
    Fa, Fb = F[idx[pa]], F[idx[pb]]
    share = np.zeros(len(pa), dtype=bool)
    for i in range(3):
        for j in range(3):
            share |= Fa[:, i] == Fb[:, j]
    pa, pb = pa[~share], pb[~share]
    hit = np.zeros(len(pa), dtype=bool)
    step = 400000
    for k in range(0, len(pa), step):
        hit[k:k + step] = _tri_pairs_intersect(T[pa[k:k + step]], T[pb[k:k + step]])
    return funique(idx[np.concatenate([pa[hit], pb[hit]])])


def repair_intersections(mesh, V_ref, faces, log=None, max_rounds=8):
    """Move vertices of self-intersecting faces (and their 1-ring) back to V_ref positions
    (an intersection-free reference, e.g. the raw marching-cubes surface)."""
    total = 0
    for r in range(max_rounds):
        bad = find_self_intersections(mesh, faces)
        if len(bad) == 0:
            if log and total:
                log(f"[mesh] fixed self-intersections ({total} faces reverted)")
            return 0
        total += len(bad)
        vb = funique(mesh.F[bad])
        ring = np.isin(mesh.F, vb).any(axis=1)
        vb = funique(mesh.F[ring])
        mesh.V[vb] = V_ref[vb]
    left = len(find_self_intersections(mesh, faces))
    if log:
        log(f"[warn] {left} self-intersecting faces remain after repair")
    return left


def collapse_bad_triangles(mesh, fixed, wall=None, skew_limit=0.85, passes=3, log=None):
    """Remove sliver triangles by collapsing their shortest edge.
    A collapse b -> a is done only if
      - b is not fixed (open-boundary vertices, box corners, ...),
      - if b is on a wall (constraint surface), a is too,
      - zone borders survive (b on a zone border -> the edge lies on that border),
      - the link condition holds (mesh stays manifold),
      - no surrounding face flips and the worst skewness around b improves.
    Pure-Python geometry on small lists (numpy per-call overhead dominated before).
    Returns the number of collapses."""
    import math
    nV = len(mesh.V)
    Fl = mesh.F.tolist()
    Zl = mesh.Z.tolist()
    Vl = mesh.V.tolist()
    alive = [True] * len(Fl)
    flat = mesh.F.ravel()
    order = np.argsort(flat, kind="stable")
    indptr = np.searchsorted(flat[order], np.arange(nV + 1)).tolist()
    face_of = (order // 3).tolist()
    extra = {}
    fixed_l = fixed.tolist()
    wall_l = (np.zeros(nV, dtype=bool) if wall is None else wall).tolist()

    def vfaces(v):
        out = [f for f in face_of[indptr[v]:indptr[v + 1]] if alive[f] and v in Fl[f]]
        for f in extra.get(v, ()):
            if alive[f] and v in Fl[f] and f not in out:
                out.append(f)
        return out

    def skew_t(p0, p1, p2):
        a2 = (p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2 + (p1[2] - p2[2]) ** 2
        b2 = (p0[0] - p2[0]) ** 2 + (p0[1] - p2[1]) ** 2 + (p0[2] - p2[2]) ** 2
        c2 = (p0[0] - p1[0]) ** 2 + (p0[1] - p1[1]) ** 2 + (p0[2] - p1[2]) ** 2
        a_, b_, c_ = math.sqrt(a2), math.sqrt(b2), math.sqrt(c2)
        if min(a_, b_, c_) < 1e-14:
            return 1.0

        def ang(x2, y, z):
            v = (y * y + z * z - x2) / (2 * y * z)
            return math.degrees(math.acos(max(-1.0, min(1.0, v))))
        A0, A1 = ang(a2, b_, c_), ang(b2, a_, c_)
        A2 = 180.0 - A0 - A1
        mx, mn = max(A0, A1, A2), min(A0, A1, A2)
        return max((mx - 60) / 120, (60 - mn) / 60)

    def normal(p0, p1, p2):
        ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        return (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)

    def try_collapse(b, a):
        if fixed_l[b] or (wall_l[b] and not wall_l[a]):
            return False
        fb = vfaces(b)
        shared = [f for f in fb if a in Fl[f]]
        if len(shared) != 2:
            return False
        zb = set(Zl[f] for f in fb)
        if len(zb) > 1 and Zl[shared[0]] == Zl[shared[1]]:
            return False
        fa = vfaces(a)
        nb_b = set(v for f in fb for v in Fl[f]) - {b}
        nb_a = set(v for f in fa for v in Fl[f]) - {a}
        opp = set(v for f in shared for v in Fl[f]) - {a, b}
        if (nb_a & nb_b) != opp:
            return False
        rest = [f for f in fb if f not in shared]
        old_worst = max(skew_t(*(Vl[v] for v in Fl[f])) for f in fb)
        new_worst = 0.0
        newtris = []
        for f in rest:
            tri = Fl[f]
            n0 = normal(*(Vl[v] for v in tri))
            nt = [a if v == b else v for v in tri]
            P = [Vl[v] for v in nt]
            n1 = normal(*P)
            dd = n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2]
            l0 = math.sqrt(n0[0] ** 2 + n0[1] ** 2 + n0[2] ** 2)
            l1 = math.sqrt(n1[0] ** 2 + n1[1] ** 2 + n1[2] ** 2)
            if dd <= 0.2 * l0 * l1:
                return False
            new_worst = max(new_worst, skew_t(*P))
            newtris.append((f, nt))
        if new_worst >= old_worst:
            return False
        for f in shared:
            alive[f] = False
        for f, nt in newtris:
            Fl[f] = nt
            extra.setdefault(a, []).append(f)
        return True

    total = 0
    for _ in range(passes):
        Fa = np.array(Fl, dtype=np.int64)
        al = np.array(alive)
        amin, ar, sk = triangle_quality(ZonedMesh(mesh.V, Fa, mesh.Z, mesh.names))
        cand = np.flatnonzero(al & (sk > skew_limit))
        cand = cand[np.argsort(-sk[cand])].tolist()
        done = 0
        for fi in cand:
            if not alive[fi]:
                continue
            tri = Fl[fi]
            P = [Vl[v] for v in tri]
            el = [sum((P[(k + 1) % 3][i] - P[k][i]) ** 2 for i in range(3)) for k in range(3)]
            k = el.index(min(el))
            p_, q_ = tri[k], tri[(k + 1) % 3]
            if try_collapse(q_, p_) or try_collapse(p_, q_):
                done += 1
        total += done
        if done == 0:
            break
    keep = np.array(alive)
    mesh.F = np.array(Fl, dtype=np.int64)[keep]
    mesh.Z = mesh.Z[keep]
    mesh.compact()
    if log:
        log(f"[mesh] sliver cleanup: {total} edge collapses")
    return total


def decimate_zones(mesh, zones, reduction, log=print, require_closed=True):
    """Decimate the given zones separately with their boundary vertices locked, so zone
    borders stay conformal. Returns a new ZonedMesh (or the input if it fails).
    require_closed=False allows open boundaries (only manifold/orientation are checked)."""
    import pyvista as pv
    if reduction <= 0:
        return mesh
    parts = []
    for zi, name in enumerate(mesh.names):
        fz = np.where(mesh.Z == zi)[0]
        if len(fz) == 0:
            continue
        sub = ZonedMesh(mesh.V, mesh.F[fz], mesh.Z[fz], mesh.names).compact()
        if name in zones and len(sub.F) > 200:
            pd = sub.to_pyvista()
            dec = pd.decimate_pro(reduction, feature_angle=60.0, splitting=False,
                                  preserve_topology=True, boundary_vertex_deletion=False)
            Fd = dec.faces.reshape(-1, 4)[:, 1:]
            sub = ZonedMesh(np.asarray(dec.points, dtype=np.float64), Fd,
                            np.full(len(Fd), zi), mesh.names)
        parts.append(sub)
    out = ZonedMesh.concatenate(parts, mesh.names)
    out.merge_duplicate_vertices(tol=1e-7)
    ck = out.check()
    before = mesh.check()
    closed_ok = ck["watertight"] if require_closed else ck["boundary_edges"] == before["boundary_edges"] or ck["boundary_edges"] <= before["boundary_edges"]
    if not (closed_ok and ck["consistent"] and ck["nonmanifold_edges"] == 0):
        log(f"[warn] decimation broke the surface (boundary edges {ck['boundary_edges']}, "
            f"conflicts {ck['orientation_conflicts']}); decimation skipped")
        return mesh
    return out


def triangle_quality(mesh):
    """Return per-face (min angle deg, aspect ratio = longest edge / shortest altitude * sqrt3/2,
    equiangle skewness)."""
    t = mesh.V[mesh.F]
    a = np.linalg.norm(t[:, 1] - t[:, 2], axis=1)
    b = np.linalg.norm(t[:, 0] - t[:, 2], axis=1)
    c = np.linalg.norm(t[:, 0] - t[:, 1], axis=1)
    def ang(x, y, z):  # angle opposite side x
        return np.degrees(np.arccos(np.clip((y * y + z * z - x * x) / np.maximum(2 * y * z, 1e-300), -1, 1)))
    A = np.column_stack([ang(a, b, c), ang(b, a, c), ang(c, a, b)])
    amin, amax = A.min(axis=1), A.max(axis=1)
    skew = np.maximum((amax - 60.0) / 120.0, (60.0 - amin) / 60.0)
    area = mesh.face_areas()
    lmax = np.maximum(np.maximum(a, b), c)
    hmin = 2 * area / np.maximum(lmax, 1e-300)
    ar = lmax / np.maximum(hmin, 1e-300) * (np.sqrt(3) / 2)
    return amin, ar, skew
