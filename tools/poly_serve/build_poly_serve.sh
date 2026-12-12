#!/usr/bin/env bash
# Build poly_hidden_dump_serve (upstream poly_hidden_dump + --serve) against an existing PolyStrata build tree,
# without touching it: compiles one .cpp and links the tree's other objects/static libs read-only.
# Compiler, defines (incl. STRATA_VERSION), include dirs, CUDA paths and link libraries are all read from the
# tree's own build.ninja / CMakeCache.txt, so the result matches that build exactly and nothing is hard-coded here.
#
# usage: build_poly_serve.sh [SRC.cpp] [OUT_BINARY]
#   SRC.cpp     default: hidden_dump_serve.cpp beside this script
#   OUT_BINARY  default: poly_hidden_dump_serve beside this script (where the node looks first)
# env:
#   POLYSTRATA_BUILD_DIR  the PolyStrata CMake/Ninja build dir that already built target poly_hidden_dump, or
#   POLYSTRATA_DIR        the PolyStrata checkout (dh-hidden-dump patch applied); build dir = $POLYSTRATA_DIR/build-poly
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SRC=$(realpath "${1:-$here/hidden_dump_serve.cpp}")
OUT=$(realpath -m "${2:-$here/poly_hidden_dump_serve}")
if [ -n "${POLYSTRATA_BUILD_DIR:-}" ]; then B=$POLYSTRATA_BUILD_DIR
elif [ -n "${POLYSTRATA_DIR:-}" ]; then B=$POLYSTRATA_DIR/build-poly
else echo "build_poly_serve.sh: set POLYSTRATA_DIR (PolyStrata checkout) or POLYSTRATA_BUILD_DIR (its build dir)" >&2; exit 2; fi
[ -f "$B/build.ninja" ] && [ -f "$B/CMakeCache.txt" ] || { echo "build_poly_serve.sh: $B is not a configured Ninja build dir" >&2; exit 2; }
[ -d "$B/CMakeFiles/poly_hidden_dump.dir/src/poly" ] || { echo "build_poly_serve.sh: build target poly_hidden_dump in $B first" >&2; exit 2; }

# value of "  KEY = ..." under the build statement whose header starts with $1 (ninja escapes $$ / "$ " / "$:" undone)
nvar() { awk -v hdr="$1" -v key="$2" '
  index($0, hdr) == 1 { f = 1; next }
  f && /^[^ ]/ { exit }
  f && $1 == key && $2 == "=" { sub(/^ *[^ ]+ = /, ""); gsub(/\$\$/, "\001"); gsub(/\$ /, " "); gsub(/\$:/, ":"); gsub(/\001/, "$"); print; exit }
' "$B/build.ninja"; }
cvar() { sed -n "s/^$1:[A-Z]*=//p" "$B/CMakeCache.txt" | head -1; }

CXX=$(cvar CMAKE_CXX_COMPILER); ENGINE_SRC=$(cvar CMAKE_HOME_DIRECTORY)
C_HDR="build CMakeFiles/poly_hidden_dump.dir/src/poly/hidden_dump.cpp.o:"
L_HDR="build poly_hidden_dump:"
DEFINES=$(nvar "$C_HDR" DEFINES); INCLUDES=$(nvar "$C_HDR" INCLUDES); CFLAGS=$(nvar "$C_HDR" FLAGS)
LFLAGS=$(nvar "$L_HDR" FLAGS); LINK_PATH=$(nvar "$L_HDR" LINK_PATH); LINK_LIBRARIES=$(nvar "$L_HDR" LINK_LIBRARIES)
[ -n "$CXX" ] && [ -n "$DEFINES" ] && [ -n "$LINK_LIBRARIES" ] || { echo "build_poly_serve.sh: could not read poly_hidden_dump's flags from $B/build.ninja" >&2; exit 2; }

tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
# same command line as ninja's rule (sh -c), plus the engine's src/poly dir because SRC lives outside the tree
eval "$CXX" $DEFINES $INCLUDES -I"$ENGINE_SRC/src/poly" $CFLAGS -o "$tmp/serve.o" -c "$SRC"
cd "$B"   # LINK_LIBRARIES names the static libs relative to the build dir
O=CMakeFiles/poly_hidden_dump.dir
OBJS=$(ls $O/src/poly/*.o $O/src/core/*.o | grep -v '/hidden_dump.cpp.o$')
eval "$CXX" $LFLAGS "$tmp/serve.o" $OBJS -o "$OUT" $LINK_PATH $LINK_LIBRARIES
echo "built $OUT"
