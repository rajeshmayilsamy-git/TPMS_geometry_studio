"""Console twin: command line and the Gmsh worker processes."""
import sys

if __name__ == "__main__":
    if sys.argv[1:2] != ["--worker"]:
        sys.argv.insert(1, "cli")
    from tpms_portable.__main__ import main
    sys.exit(main() or 0)
