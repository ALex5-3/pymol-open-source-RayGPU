#!/bin/bash
# Starts the portable PyMOL with GPU ray tracing. Nothing is installed:
# everything stays in this folder, and other PyMOL installs are not touched.
HERE="$(cd "$(dirname "$0")" && pwd)"
unset PYTHONHOME PYTHONPATH PYMOL_PATH PYMOL_DATA
if [ ! -f "$HERE/env/.unpacked" ]; then
  echo "First start: preparing PyMOL, this happens only once..."
  # files from a downloaded zip are marked as from the internet on macOS
  [ "$(uname)" = Darwin ] && xattr -dr com.apple.quarantine "$HERE" 2>/dev/null
  "$HERE/env/bin/python" "$HERE/env/bin/conda-unpack" || exit 1
  touch "$HERE/env/.unpacked"
fi
# the bundled MoltenVK (macOS) sits in env/lib
export DYLD_FALLBACK_LIBRARY_PATH="$HERE/env/lib"
exec "$HERE/env/bin/python" -m pymol "$@"
