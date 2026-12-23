"""Ansys Fluent I/O: native ASCII .msh writer (volume or surface-only), Fluent Meshing
journal generator and batch launcher.

Fluent mesh file (ASCII): indices are hexadecimal, coordinates decimal.
Face orientation (verified against Fluent 2024 R1 with /mesh/check, see tests/):
the right-hand normal of the face node order points TOWARD c0. With the opposite
order Fluent reports every face left-handed and every cell with negative volume.
"""
import glob
import os
import re
import shutil
import signal
import subprocess

import numpy as np

FACE_NORMAL_TO_C1 = False   # False = verified Fluent convention (normal toward c0)

BC_CODES = {"interior": 2, "wall": 3, "pressure-inlet": 4, "pressure-outlet": 5, "symmetry": 7,
            "pressure-far-field": 9, "velocity-inlet": 10, "mass-flow-inlet": 20, "outflow": 36}


def default_bc(name):
    n = name.lower()
    if n.startswith("inlet"):
        return "velocity-inlet"
    if n.startswith("outlet"):
        return "pressure-outlet"
    return "wall"


def _tet_faces(tets):
    """Faces of positively oriented tets with outward normals (right-hand rule)."""
    a, b, c, d = tets.T
    return np.stack([np.column_stack([b, c, d]), np.column_stack([a, d, c]),
                     np.column_stack([a, b, d]), np.column_stack([a, c, b])], axis=1)  # (T,4,3)


HEX_FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def _group_rows(S):
    """Group identical rows of an int array S (m,k). Returns (order, first_flags)."""
    order = np.lexsort(S.T[::-1])
    Ss = S[order]
    first = np.ones(len(S), dtype=bool)
    first[1:] = np.any(Ss[1:] != Ss[:-1], axis=1)
    return order, first


def build_faces(nodes, cells, bfaces, bzone):
    """Unique faces of a tet (4-node) or hex (8-node, VTK order) mesh.
    Returns (cells, interior (face nodes oriented out of c0, c0, c1), boundary dict
    zone -> (face nodes oriented out of the domain, c0)). Cells numbered from 1."""
    nodes = np.asarray(nodes, dtype=np.float64)
    cells = np.asarray(cells, dtype=np.int64).copy()
    nC, k = cells.shape
    if k == 4:
        p = nodes[cells]
        vol = np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]))
        neg = vol < 0
        cells[neg] = cells[neg][:, [1, 0, 2, 3]]
        fac = _tet_faces(cells).reshape(-1, 3)
        nf = 4
    elif k == 8:
        fac = np.stack([cells[:, list(f)] for f in HEX_FACES], axis=1).reshape(-1, 4)
        nf = 6
    else:
        raise ValueError("cells must be tets (4 nodes) or hexes (8 nodes)")
    owner = np.repeat(np.arange(nC), nf)
    S = np.sort(fac, axis=1)
    order, first = _group_rows(S)
    grp = np.cumsum(first) - 1
    cnt = np.bincount(grp)
    if np.any(cnt > 2):
        raise RuntimeError("non-manifold volume mesh (a face shared by more than two cells)")
    starts = np.flatnonzero(first)
    pair = cnt[grp[starts]] == 2
    i0 = order[starts[pair]]
    i1 = order[starts[pair] + 1]
    int_nodes, int_c0, int_c1 = fac[i0], owner[i0] + 1, owner[i1] + 1
    single = order[starts[~pair]]
    b_nodes, b_c0 = fac[single], owner[single] + 1
    # zone of each boundary face: match its sorted node row against the given boundary faces
    B = np.sort(np.asarray(bfaces, dtype=np.int64), axis=1)
    allrows = np.vstack([S[single], B])
    isb_all = np.r_[np.zeros(len(single), dtype=bool), np.ones(len(B), dtype=bool)]
    src = np.r_[np.arange(len(single)), np.arange(len(B))]
    o2, f2 = _group_rows(allrows)
    g2 = np.cumsum(f2) - 1
    zone_of_group = np.full(g2.max() + 1, -1, dtype=np.int64)
    isb = isb_all[o2]
    zone_of_group[g2[isb]] = np.asarray(bzone)[src[o2][isb]]
    fz = np.empty(len(single), dtype=np.int64)
    fz[src[o2][~isb]] = zone_of_group[g2[~isb]]
    if np.any(fz < 0):
        raise RuntimeError(f"{np.sum(fz < 0)} boundary faces of the volume mesh have no zone")
    bound = {}
    for z in np.unique(fz):
        m = fz == z
        bound[int(z)] = (b_nodes[m], b_c0[m])
    return cells, (int_nodes, int_c0, int_c1), bound


def _w_faces(fh, zone_id, first, bc_code, nodes_, c0, c1):
    last = first + len(nodes_) - 1
    ftype = {3: 3, 4: 4}[nodes_.shape[1]]          # Fluent face type: 3 = triangle, 4 = quad
    fh.write(f"(13 ({zone_id:x} {first:x} {last:x} {bc_code:x} {ftype})(\n")
    if FACE_NORMAL_TO_C1:
        data = np.column_stack([nodes_ + 1, c0, c1])
    else:
        data = np.column_stack([nodes_[:, ::-1] + 1, c0, c1])
    np.savetxt(fh, data, fmt="%x")
    fh.write("))\n")
    return last + 1


def write_fluent_volume(path, nodes, cells, bfaces, bzone, zone_names, bc=None, scale=1e-3, log=print):
    """Solver-ready Fluent mesh (.msh, ASCII) from a tet or hex mesh.
    zone_names[i] is the name of boundary zone id i; bc maps name -> Fluent bc type."""
    bc = bc or {}
    cells, (inn, ic0, ic1), bound = build_faces(nodes, cells, bfaces, bzone)
    nN, nC = len(nodes), len(cells)
    etype = {4: 2, 8: 4}[cells.shape[1]]           # Fluent element type: 2 = tet, 4 = hex
    nF = len(inn) + sum(len(v[0]) for v in bound.values())
    with open(path, "w") as fh:
        fh.write('(0 "TPMS Studio fluent mesh")\n(2 3)\n')
        fh.write(f"(10 (0 1 {nN:x} 0 3))\n(12 (0 1 {nC:x} 0))\n(13 (0 1 {nF:x} 0))\n")
        fh.write(f"(10 (1 1 {nN:x} 1 3)(\n")
        np.savetxt(fh, np.asarray(nodes) * scale, fmt="%.10e")
        fh.write("))\n")
        fh.write(f"(12 (2 1 {nC:x} 1 {etype}))\n")
        first = 1
        first = _w_faces(fh, 3, first, BC_CODES["interior"], inn, ic0, ic1)
        names45 = [(2, "fluid", "fluid"), (3, "interior", "interior-fluid")]
        zid = 4
        for z, (bn, bc0) in sorted(bound.items()):
            name = zone_names[z]
            t = bc.get(name, default_bc(name))
            first = _w_faces(fh, zid, first, BC_CODES[t], bn, bc0, np.zeros(len(bn), dtype=np.int64))
            names45.append((zid, t, name))
            zid += 1
        for zi, t, name in names45:
            fh.write(f"(45 ({zi} {t} {name})())\n")
    log(f"[fluent] wrote {path}: {nC} cells, {nF} faces, {nN} nodes, "
        f"zones: {', '.join(n for _, _, n in names45[2:])}")


def write_fluent_surface(path, mesh, bc=None, scale=1e-3, log=print):
    """Boundary-only Fluent mesh (.msh) for Fluent Meshing: one face zone per surface zone.
    Normals point out of the fluid."""
    bc = bc or {}
    V, F, Z = mesh.V, mesh.F, mesh.Z
    used = [i for i in range(len(mesh.names)) if np.any(Z == i)]
    nF = len(F)
    with open(path, "w") as fh:
        fh.write('(0 "TPMS Studio fluent surface mesh")\n(2 3)\n')
        fh.write(f"(10 (0 1 {len(V):x} 0 3))\n(13 (0 1 {nF:x} 0))\n")
        fh.write(f"(10 (1 1 {len(V):x} 1 3)(\n")
        np.savetxt(fh, V * scale, fmt="%.10e")
        fh.write("))\n")
        first, zid, names45 = 1, 3, []
        for z in used:
            fz = F[Z == z]
            name = mesh.names[z]
            t = bc.get(name, default_bc(name))
            zero = np.zeros(len(fz), dtype=np.int64)
            first = _w_faces(fh, zid, first, BC_CODES[t], fz, zero, zero)
            names45.append((zid, t, name))
            zid += 1
        for zi, t, name in names45:
            fh.write(f"(45 ({zi} {t} {name})())\n")
    log(f"[fluent] wrote surface mesh {path}: {nF} faces, zones {[n for _, _, n in names45]}")


def read_fluent_surface(path, names, scale=1.0):
    """Read a triangle surface written by Fluent Meshing (.msh, ASCII or binary sections).
    names: expected zone names; a zone '<name>:<id>' or '<name>-<id>' goes to <name>."""
    from .meshtools import ZonedMesh
    with open(path, "rb") as fh:
        raw = fh.read()
    nodes, faces, zname = [], [], {}
    for m in re.finditer(rb"^\((39|45) \((\d+) (\S+) ([^\s)]+)", raw, re.M):
        zname[int(m.group(2))] = m.group(4).decode()
    for m in re.finditer(rb"^\((2010|3010|10|2013|3013|13) \(([0-9a-fA-F ]+)\)\s*\(", raw, re.M):
        kind, h = int(m.group(1)), [int(x, 16) for x in m.group(2).split()]
        if h[0] == 0:
            continue
        n, pos = h[2] - h[1] + 1, m.end()
        if kind in (10, 2010, 3010):
            if kind == 10:
                a = np.array(raw[pos:raw.index(b")", pos)].split(), dtype=float)
            else:
                a = np.frombuffer(raw, "<f8" if kind == 3010 else "<f4", 3 * n, pos).astype(float)
            nodes.append((h[1], a.reshape(-1, 3)))
        else:
            if kind == 13:
                a = np.array([int(x, 16) for x in raw[pos:raw.index(b")", pos)].split()], dtype=np.int64)
            else:
                width = {2: 4, 3: 5, 4: 6}.get(h[4] if len(h) > 4 else 3, 5)
                a = np.frombuffer(raw, "<i4", width * n, pos).astype(np.int64)
            a = a.reshape(n, -1)
            if a.shape[1] == 6 and np.all(a[:, 0] == 3):           # mixed section: leading node count
                a = a[:, 1:]
            if a.shape[1] != 5:
                raise RuntimeError("The surface from Fluent is not all triangles.")
            faces.append((h[0], a[:, :3] - 1))
    V = np.zeros((max(s + len(a) - 1 for s, a in nodes), 3))
    for s0, a in nodes:
        V[s0 - 1:s0 - 1 + len(a)] = a
    F, Z = [], []
    for z, f in faces:
        nm = zname.get(z, "")
        hit = [i for i, k in enumerate(names) if nm == k or re.fullmatch(re.escape(k) + r"[:-]\S*", nm)]
        if not hit:
            raise RuntimeError(f"Unknown zone '{nm}' in the surface from Fluent.")
        F.append(f[:, ::-1])                                       # same convention as the writer
        Z.append(np.full(len(f), hit[0]))
    return ZonedMesh(V * scale, np.vstack(F), np.concatenate(Z), names).compact()


def read_check(lines):
    """Numbers from a Fluent solver transcript: quality, left-handed faces, volume, failed check.
    The last mesh check counts (the journal repairs once and checks again)."""
    out = dict(min_oq=None, left_handed=0, volume=None, failed=False)
    last = max([i for i, l in enumerate(lines) if "domain extents" in l.lower()] or [0])
    for l in lines[last:]:
        low = l.lower()
        try:
            if "minimum orthogonal quality" in low and "=" in l:
                out["min_oq"] = float(l.split("=")[1].split()[0])
            elif "total volume" in low:
                out["volume"] = float(re.split(r"[:=]", l)[1].split()[0])
        except (IndexError, ValueError):
            pass
        m = re.search(r"(\d+) (?:faces|cells).*left-handed", low)
        if m:
            out["left_handed"] = int(m.group(1))
        out["failed"] |= "mesh check failed" in low
    return out


# ----------------------------------------------------------------------------------------
def find_fluent(root_hint=""):
    """Newest Fluent on this computer (Windows or Linux), or None.
    Looks at: the path given by the user, AWP_ROOTxxx variables (set by every Ansys install),
    'ANSYS Inc' folders on all drives, the PATH."""
    win = os.name == "nt"
    tail = (["fluent", "ntbin", "win64", "fluent.exe"],) if win else (["fluent", "bin", "fluent"],)
    if root_hint and os.path.isfile(root_hint):
        return root_hint
    found = []
    if root_hint:
        for t in tail:
            found += glob.glob(os.path.join(glob.escape(root_hint), *t))
            found += sorted(glob.glob(os.path.join(glob.escape(root_hint), "v[0-9]*", *t)), reverse=True)
    roots = [v for k, v in sorted(os.environ.items(), reverse=True) if re.fullmatch(r"AWP_ROOT\d+", k)]
    if win:
        for drive in "CDEFGH":
            for pf in ("Program Files\\ANSYS Inc", "ANSYS Inc", "Program Files\\ANSYS Inc\\ANSYS Student"):
                roots += sorted(glob.glob(f"{drive}:\\{pf}\\v[0-9]*"), reverse=True)
    else:
        for base in ("/usr/ansys_inc", "/ansys_inc", "/opt/ansys_inc", os.path.expanduser("~/ansys_inc")):
            roots += sorted(glob.glob(base + "/v[0-9]*"), reverse=True)
    found += [os.path.join(r, *t) for r in roots for t in tail]
    for c in found:
        if os.path.isfile(c):
            return c
    return shutil.which("fluent")


def fluent_version(exe):
    m = re.search(r"v(\d{2})(\d)\b", exe or "")
    return f"20{m.group(1)} R{m.group(2)}" if m else "version unknown"


def fluid_material_points(mesh, inward=0.05):
    """One point inside each separate fluid region (outer shell): the centroid of a
    non-lattice face of that shell, moved slightly against its outward normal."""
    pts = []
    nrm = mesh.face_normals()
    c = mesh.centroids()
    lat = mesh.names.index("wall_lattice") if "wall_lattice" in mesh.names else -1
    areas = mesh.face_areas()
    for s in mesh.shells():
        if mesh.signed_volume(s) <= 0:
            continue                                   # cavity, not a fluid region
        cand = s[mesh.Z[s] != lat] if np.any(mesh.Z[s] != lat) else s
        f = cand[np.argmax(areas[cand])]
        L = np.sqrt(areas[f])
        pts.append(c[f] - nrm[f] * inward * L)
    return pts


def fluent_meshing_journal(surface_msh, out_msh, fp, zone_names, material_points, units="m"):
    """TUI journal for Fluent Meshing (syntax verified on Fluent 2024 R1 in batch):
    read the boundary mesh, define one material point per fluid region, build a mesh
    object, mark every other region (e.g. the lattice interior) solid and do not keep it, grow uniform prism
    layers on all wall zones and fill with tet / poly / hexcore / poly-hexcore.
    Run with stdin closed so an error ends the session instead of waiting at a prompt."""
    fill = {"poly": "poly", "tet": "tet", "hexcore": "hexcore", "poly-hexcore": "poly-hexcore"}[fp.fm_fill]
    k = 1e-3 if units == "m" else 1.0
    first_h = fp.fm_first_height * k
    zl = " ".join(zone_names)
    jl = [f'/file/read-mesh "{surface_msh}"']
    mps = []
    for i, p in enumerate(material_points):
        name = f"mp-fluid-{i + 1}"
        mps.append(name)
        x, y, z = (np.asarray(p) * k)
        jl.append(f"/material-point/create-material-point {name} {x:.9g} {y:.9g} {z:.9g}")
    jl.append(f"/objects/create fluid-obj fluid 3 ({zl}) () mesh yes")
    jl += [
           f"/objects/volumetric-regions/compute fluid-obj yes ({' '.join(mps)})",
           # every region solid, then the fluid ones back to fluid; auto-mesh is told not to
           # keep solid zones. ("dead" is skipped by poly fill but meshed by tet fill, and the
           # solver cannot read a dead zone; solid + not kept works for all fills, tested.)
           "/objects/volumetric-regions/change-type fluid-obj (*) solid",
           f"/objects/volumetric-regions/change-type fluid-obj ({' '.join(mps)}) fluid",
           "/objects/volumetric-regions/list fluid-obj (*)"]
    if fp.fm_layers > 0:
        if fp.fm_layer_method == "uniform":
            off = f"uniform {first_h:.6g}"
        else:
            # first height = local surface size / aspect: far fewer prism collisions at the
            # sharp lattice-wall junctions than a fixed height (tested: no left-handed faces)
            off = f"aspect-ratio {fp.fm_first_aspect:g}"
        jl.append(f"/mesh/scoped-prisms/create bl {off} {int(fp.fm_layers)} "
                  f"{fp.fm_layer_growth:g} fluid-obj fluid-regions only-walls")
        jl.append(f"/mesh/auto-mesh fluid-obj no scoped pyramids {fill} yes")
    else:
        jl.append(f"/mesh/auto-mesh fluid-obj no pyramids {fill} yes")
    jl += ["/mesh/check-mesh",
           "/mesh/check-quality",
           f'/file/write-mesh "{out_msh}"',
           "/exit yes"]
    return "\n".join(jl) + "\n"


def fluent_remesh_journal(surface_msh, out_msh, size, angle, units="m"):
    """Fluent Meshing: remesh all zones to one uniform triangle size and write the surface only.
    Edges sharper than angle are kept. The remesh can leave a few crossing faces where the
    lattice meets the wall at a sharp angle, so self-intersections are fixed at the end."""
    s = size * (1e-3 if units == "m" else 1.0)
    return "\n".join([
        f'/file/read-mesh "{surface_msh}"',
        "/objects/create fluid-obj fluid 3 (*) () mesh yes",
        f"/size-functions/set-global-controls {s:.6g} {s:.6g} 1.2",
        f"/scoped-sizing/create uniform hard face-zone no yes * {s:.6g} 1.2",
        "/scoped-sizing/compute",
        f"/boundary/remesh/remesh-face-zones-conformally (*) () {angle:g} 20 yes",
        "/boundary/manage/delete (*-orig-*) yes",      # Fluent keeps the originals otherwise
        "/diagnostics/face-connectivity/fix-self-intersections face-zones (*) fix-self-intersection",
        "/file/cff-files? no",                         # classic .msh, read by read_fluent_surface
        f'/file/write-boundaries "{out_msh}" (*)',
        "/exit yes"]) + "\n"


def fluent_solver_journal(mesh_path, case_path, to_poly=False, scale=None):
    """Fluent solver journal: read a mesh, optionally convert tets to polyhedra (raises the
    orthogonal quality a lot), check, report quality and write a case file."""
    jl = [f'/file/read-case "{mesh_path}"']
    if scale:
        jl.append(f"/mesh/scale {scale:g} {scale:g} {scale:g}")   # e.g. mm -> m
    if to_poly:
        jl.append("/mesh/polyhedra/convert-domain")
    jl += ["/mesh/check",
           "/mesh/repair-improve/repair",            # fixes left-handed faces if any
           "/mesh/check", "/mesh/quality", f'/file/write-case "{case_path}"', "/exit yes"]
    return "\n".join(jl) + "\n"


def plan_from_journal(text):
    """Ordered list of the commands a journal / Scheme script will run, for progress display.
    Each entry: {"label": short readable text, "key": command path Fluent echoes after '> '}."""
    import re as _re
    steps = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(";"):
            continue
        m = _re.search(r'ti-menu-load-string\s+(?:\(format\s+#f\s+)?"((?:[^"\\]|\\.)*)', line)
        if m:
            cmd = m.group(1)
        elif line.startswith("(load"):
            continue
        elif not line.startswith("("):
            cmd = line
        else:
            continue
        cmd = cmd.replace("\\n", " ").replace('\\"', '"').strip()
        if not cmd:
            continue
        key = cmd.split()[0].lstrip("/")
        steps.append({"label": _friendly(key, cmd.split()[1:])[:70], "key": key})
    return steps


_FRIENDLY = [
    ("read-mesh", "Read surface mesh"), ("append-mesh", "Append surface mesh"),
    ("objects/create", "Create mesh object"), ("set-global-controls", "Global size controls"),
    ("scoped-sizing/create", "Size control"), ("scoped-sizing/compute", "Compute size field"),
    ("remesh-face-zones-conformally", "Uniform surface remesh"), ("manage/delete", "Delete old surface zones"), ("fix-self-intersections", "Fix crossing surface faces"),
    ("remesh-post-intersection", "Join/intersect settings"), ("create-label-per-zone", "Zone labels"),
    ("join-intersect/join", "Join gyroid with walls"), ("join-intersect/intersect", "Intersect gyroid with walls"),
    ("create-material-point", "Material point (fluid)"), ("volumetric-regions/compute", "Compute volume regions"),
    ("volumetric-regions/change-type", "Set region type"), ("volumetric-regions/list", "List regions"),
    ("scoped-prism", "Prism layers"), ("scoped-prisms/create", "Prism layers"),
    ("repair-face-handedness", "Repair face handedness"), ("cell-sizing", "Poly cell sizing"),
    ("auto-mesh", "Volume mesh (auto-mesh) - longest step"), ("quality-method", "Quality measure"),
    ("auto-node-move", "Improve quality (node move)"), ("check-mesh", "Mesh check"),
    ("check-quality", "Quality report"), ("write-mesh", "Write volume mesh"),
    ("read-case", "Read mesh in the solver"), ("mesh/scale", "Scale mm to m"),
    ("polyhedra/convert-domain", "Convert to polyhedra"), ("repair-improve/repair", "Repair mesh"),
    ("mesh/check", "Mesh check"), ("mesh/quality", "Quality report"), ("write-case", "Write case file"),
    ("switch-to-solution", "Switch to solver"), ("prepare-for-solve", "Prepare for solver"),
    ("scale-model", "Scale model"), ("remesh-face-zones", "Remesh surface"), ("collapse-bad-faces", "Improve surface"),
    ("viscous/", "Turbulence model"), ("define/models", "Models"), ("change-create", "Material"),
    ("named-expressions", "Named expression"), ("boundary-conditions", "Boundary condition"),
    ("p-v-coupling", "Pressure-velocity coupling"), ("discretization-scheme", "Discretization"),
    ("pseudo-time", "Pseudo-time method"), ("report-definitions", "Report definition"),
    ("report-files", "Report file"), ("report-plots", "Report plot"), ("solve/set/limits", "Solution limits"),
    ("hyb-initialization", "Initialize"), ("solve/initialize", "Initialize"), ("solve/iterate", "Iterate - longest step"),
    ("custom-field-functions", "Custom field function"), ("write-case-data", "Write case + data"),
    ("exit", "Exit Fluent"),
]


def _friendly(key, args):
    for k, name in _FRIENDLY:
        if k in key:
            detail = ""
            if k in ("scoped-sizing/create", "scoped-prism", "scoped-prisms/create", "objects/create",
                     "volumetric-regions/change-type") and args:
                detail = ": " + " ".join(a for a in args[:2] if a not in ("~a",))
            elif k in ("read-mesh", "append-mesh", "write-mesh", "read-case", "write-case") and args:
                detail = ": " + args[0].replace("\\", "").strip('"').replace("~a", "...")
            return name + detail
    return key


def summarize_fluent_log(lines):
    """Pick the useful lines (quality, errors, cell counts) from a Fluent transcript."""
    keys = ("error", "warning", "minimum orthogonal", "maximum aspect", "minimum volume",
            "cells,", "cells above", "worst quality", "wedge cells", "poly cells created",
            "mesh check failed", "writing", "minimum ortho", "maximum skew", "total volume")
    return [l for l in lines if any(k in l.lower() for k in keys)]


def run_fluent_batch(fluent_exe, journal_path, meshing=False, processes=1, log=print, cwd=None, precision="3ddp"):
    """Run Fluent (or Fluent Meshing) in batch with a journal; stream the transcript."""
    journal_path = os.path.abspath(journal_path)
    cwd = os.path.abspath(cwd) if cwd else os.path.dirname(journal_path)
    args = [fluent_exe, precision, "-g", f"-t{max(1, int(processes))}", "-i",
            os.path.relpath(journal_path, cwd), "-wait"]
    if meshing:
        args.insert(2, "-meshing")
    # stdin closed: if a journal command fails, Fluent halts at end of input instead of
    # waiting forever at its prompt
    proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            cwd=cwd, errors="replace", start_new_session=os.name != "nt",
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    global _active
    _active = (proc, cwd)
    lines = []
    try:
        for line in proc.stdout:
            line = line.rstrip()
            lines.append(line)
            if line:
                log(line)
        proc.wait()
    finally:
        _active = None
    if any("license problem" in l.lower() for l in lines):
        raise RuntimeError(LICENSE_HELP)
    return proc.returncode, lines


LICENSE_HELP = ("Fluent started but could not get a licence. Check that the Ansys licence server is running "
                "(on the server: ansyslmd must run, not only lmgrd) and that this computer can reach it.")
_active = None


def stop_active(log=print):
    """Stop the Fluent run this app started: its process tree, then Fluent's own cleanup script
    (written in the run folder), which also ends the compute nodes."""
    run = _active
    if run is None:
        return False
    proc, cwd = run
    bats = sorted(glob.glob(os.path.join(cwd, "cleanup-fluent-*.bat")), key=os.path.getmtime)
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        os.killpg(proc.pid, signal.SIGTERM)             # own group, see start_new_session
    if bats:
        subprocess.run(["cmd", "/c", bats[-1]], cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    log(f"[fluent] stopped by the user (process {proc.pid})")
    return True
