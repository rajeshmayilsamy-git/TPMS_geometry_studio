#!/bin/sh
# Starts TPMS Geometry Studio from source. Needs Python 3.10+ and internet the first time.
# Linux also needs the OpenGL libraries, e.g. on Ubuntu: sudo apt install libglu1-mesa libegl1 libxcb-cursor0
cd "$(dirname "$0")" || exit 1
ENVDIR="$HOME/.tpms_geometry_studio_env"
if [ ! -f "$ENVDIR/ready.txt" ]; then
  echo "First start: downloading the needed packages. This takes a few minutes."
  python3 -m venv "$ENVDIR" && "$ENVDIR/bin/python" -m pip install -r requirements.txt || exit 1
  echo ok > "$ENVDIR/ready.txt"
fi
exec "$ENVDIR/bin/python" -m tpms_portable "$@"
