"""Which program this is. TPMS Studio ("full") has every step. TPMS Geometry Studio ("geometry") stops at
the clean CAD: geometry, STEP and STL, no surface or volume mesh and no Fluent.
build_tools/make_geometry_studio.py writes a copy of the program with EDITION = "geometry"."""
EDITION = "geometry"
GEOMETRY_ONLY = EDITION == "geometry"
NAME = "TPMS Geometry Studio" if GEOMETRY_ONLY else "TPMS Studio"
FOLDER = NAME.replace(" ", "_")          # default output folder in Documents
