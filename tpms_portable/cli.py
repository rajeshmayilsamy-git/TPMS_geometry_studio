"""Command line. Example:

  tpms_cli --out results --kind gyroid --cell 10 --porosity 0.75 --shape cylinder --size 20 20 --steps geometry,cad,surface,volume,export
  tpms_cli --project project.json --out results --set volume.mesh_type=fm-poly
"""
import argparse
import json
import sys
import time

from .core import LATTICE_TYPES, SHAPES, Project, solve_level_for_porosity
from .edition import GEOMETRY_ONLY
from .session import Session


def set_value(p, item):
    key, val = item.split("=", 1)
    group, name = key.split(".", 1)
    obj = getattr(p, group)
    if not hasattr(obj, name):
        raise SystemExit(f"unknown setting {key}")
    try:
        val = json.loads(val)
    except json.JSONDecodeError:
        pass
    setattr(obj, name, val)


def main(argv=None):
    a = argparse.ArgumentParser(prog="tpms_cli", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--project", help="project.json to start from")
    a.add_argument("--out", help="output folder")
    a.add_argument("--kind", choices=LATTICE_TYPES)
    a.add_argument("--form", choices=["sheet", "network"])
    a.add_argument("--cell", type=float, help="cell size (mm)")
    a.add_argument("--porosity", type=float)
    a.add_argument("--shape", choices=[s for s in SHAPES if s != "stl"])
    a.add_argument("--size", type=float, nargs="+", help="diameter length | side | width height length")
    a.add_argument("--steps", default="geometry,cad,export" if GEOMETRY_ONLY else "geometry,cad,surface,volume,export")
    a.add_argument("--set", action="append", default=[], metavar="group.name=value")
    n = a.parse_args(argv)
    p = Project.load(n.project) if n.project else Project()
    if n.kind:
        p.tpms.kind = n.kind
    if n.form:
        p.tpms.form = n.form
    if n.cell:
        p.tpms.cell = [n.cell] * 3
    if n.shape:
        p.shape.shape = n.shape
    if n.size:
        s = p.shape
        names = {"cylinder": ["diameter", "length"], "annulus": ["diameter", "inner_diameter", "length"],
                 "cube": ["side"], "cuboid": ["width", "height", "length"], "sphere": ["diameter"]}[s.shape]
        for k, v in zip(names, n.size):
            setattr(s, k, v)
    for item in n.set:
        set_value(p, item)
    if n.porosity:
        p.tpms.level = solve_level_for_porosity(p.tpms.kind, p.tpms.form, n.porosity, fillet=p.tpms.fillet)
    s = Session(p, n.out, log=lambda m: print(m, flush=True))
    t0 = time.time()
    try:
        for step in n.steps.split(","):
            dict(geometry=s.generate, cad=s.make_cad, surface=s.make_surface, volume=s.volume_mesh,
                 export=s.export)[step.strip()]()
    except (RuntimeError, ValueError, MemoryError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"done in {time.time() - t0:.0f} s, files in {s.folder}")
    return 0
