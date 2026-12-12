#!/usr/bin/env bash
# One-command installer for the PolyStrata text encoder used by the DHD-MedImage node (DualHeadStrataEncode).
#
#   bash tools/poly_serve/install_polystrata.sh [--dir DIR] [--cuda DIR] [--cuda-arch N] [--llama-dir DIR]
#                                               [--jobs N] [--force] [--repo-url URL]
#
# What it does (each step is skipped when already done; --force rebuilds):
#   1. checks prerequisites (Linux, git, cmake >= 3.24, ninja, a C++20 compiler, CUDA toolkit with nvcc, disk space)
#   2. clones PolyStrata into DIR, checks out the tested base commit and applies patches/0001-dh-hidden-dump.patch
#   3. builds poly_hidden_dump (CMake target), poly_hidden_dump_serve (resident mode, via build_poly_serve.sh)
#      and poly_tok (the tokenizer helper; by default against the llama.cpp sources PolyStrata already ships,
#      CPU only and statically linked, so nothing else has to be downloaded)
#   4. runs a self-check (no model, no GPU work) and writes tools/poly_serve/polystrata.env.sh, which the node
#      reads automatically (explicit environment variables still win)
#
# Options:
#   --dir DIR        where to put PolyStrata (default: tools/poly_serve/PolyStrata inside this node, git-ignored)
#   --cuda DIR       CUDA toolkit root (default: $CUDA_HOME, $CUDA_PATH, the nvcc on PATH, /usr/local/cuda)
#   --cuda-arch N    GPU architecture(s) for CMAKE_CUDA_ARCHITECTURES, e.g. 120 or "89;120"
#                    (default: read from nvidia-smi; RTX 50 = 120, RTX 40 = 89, RTX 30 = 86)
#   --llama-dir DIR  build poly_tok against an existing llama.cpp checkout built with CMake and shared libs
#                    (DIR/include/llama.h and libllama.so under DIR/build) instead of PolyStrata's bundled copy
#   --jobs N         parallel build jobs (default 6; each CUDA job can take several GB of RAM)
#   --force          delete this installer's build outputs and build again (the source checkout is kept)
#   --repo-url URL   PolyStrata git URL (default https://github.com/VecSzn/PolyStrata.git; a local mirror works too)
#   --env-out FILE   where to write the environment file (default: tools/poly_serve/polystrata.env.sh)
set -euo pipefail

BASE_COMMIT=0d73bb2946e2d2276cd92cffdd2c65c7505931c1   # upstream PolyStrata commit the patch was made and tested on
CMAKE_MIN=3.24                                       # PolyStrata engine/CMakeLists.txt cmake_minimum_required
CUDA_MIN=12.8                                        # cuBLASLt MXFP8 path; RTX 50 (sm_120) needs 13.0, see below
CUDA_MIN_SM120=13.0                                  # upstream: sm_120 engines built with CUDA 12.8 crash on long prompts
DISK_MIN_GB=2                                        # measured 0.5 GB (checkout 50 MB + builds); margin for temp files

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
node_root=$(cd "$here/../.." && pwd)
PATCH="$here/patches/0001-dh-hidden-dump.patch"

DIR="$here/PolyStrata"; CUDA_DIR=""; ARCH=""; LLAMA_DIR=""; JOBS=6; FORCE=0
REPO_URL="https://github.com/VecSzn/PolyStrata.git"; ENV_OUT="$here/polystrata.env.sh"

say()  { printf '[install_polystrata] %s\n' "$*"; }
step() { printf '\n[install_polystrata] == %s\n' "$*"; }
# die "problem" "what to do next"
die()  { printf '\n[install_polystrata] ERROR: %s\n[install_polystrata] Next: %s\n' "$1" "$2" >&2; exit 1; }
need_arg() { [ $# -ge 2 ] && [ -n "$2" ] || die "option $1 needs a value" "run: bash $0 --help"; }
ver_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1)" = "$2" ]; }   # ver_ge A B: A >= B

while [ $# -gt 0 ]; do
  case "$1" in
    --dir) need_arg "$@"; DIR=$2; shift 2 ;;
    --cuda) need_arg "$@"; CUDA_DIR=$2; shift 2 ;;
    --cuda-arch) need_arg "$@"; ARCH=$2; shift 2 ;;
    --llama-dir) need_arg "$@"; LLAMA_DIR=$2; shift 2 ;;
    --jobs) need_arg "$@"; JOBS=$2; shift 2 ;;
    --force) FORCE=1; shift ;;
    --repo-url) need_arg "$@"; REPO_URL=$2; shift 2 ;;
    --env-out) need_arg "$@"; ENV_OUT=$2; shift 2 ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown option: $1" "run: bash $0 --help" ;;
  esac
done
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || die "--jobs must be a positive number (got '$JOBS')" "use e.g. --jobs 6"
DIR=$(realpath -m "$DIR"); ENV_OUT=$(realpath -m "$ENV_OUT")
B="$DIR/build-poly"; TB="$DIR/build-tok"
HD="$B/poly_hidden_dump"; SERVE="$B/poly_hidden_dump_serve"; TOK="$DIR/tools/dh_hidden_dump/poly_tok"
t_start=$SECONDS

# ---------------------------------------------------------------------------------------------------------------
step "1/5 prerequisites"
[ "$(uname -s)" = Linux ] || die "this installer supports Linux only (found $(uname -s))" \
  "on Windows use WSL2 (Ubuntu) with the NVIDIA CUDA toolkit for WSL, or build by hand (docs/MEDGEMMA2.md, appendix)"
[ -f "$PATCH" ] || die "the patch is missing: $PATCH" "re-download the node; the patch ships in tools/poly_serve/patches/"

command -v git >/dev/null || die "git not found" "install git (Ubuntu/Debian: sudo apt install git)"
say "git        $(git --version | awk '{print $3}')"

command -v cmake >/dev/null || die "cmake not found (need >= $CMAKE_MIN)" \
  "install it: 'pip install --user cmake ninja' (then make sure ~/.local/bin is on PATH) or your distro's cmake package"
cm_ver=$(cmake --version | sed -n '1s/[^0-9]*\([0-9][0-9.]*\).*/\1/p')
ver_ge "$cm_ver" "$CMAKE_MIN" || die "cmake $cm_ver is too old (need >= $CMAKE_MIN)" \
  "install a newer one: 'pip install --user --upgrade cmake' and put it first on PATH"
say "cmake      $cm_ver"

NINJA=$(command -v ninja || command -v ninja-build || true)
[ -n "$NINJA" ] || die "ninja not found (the build and build_poly_serve.sh need the Ninja generator; make is not enough)" \
  "install it: 'pip install --user ninja' or 'sudo apt install ninja-build'"
say "ninja      $("$NINJA" --version)"

CXX_BIN=${CXX:-$(command -v c++ || command -v g++ || true)}
# only when the user picked a compiler (CXX=...) is it passed on; otherwise CMake and nvcc use their own defaults
CXX_OPTS=(); CCBIN=()
[ -n "${CXX:-}" ] && { CXX_OPTS=(-DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_CUDA_HOST_COMPILER="$CXX"); CCBIN=(-ccbin "$CXX"); }
[ -n "$CXX_BIN" ] && command -v "$CXX_BIN" >/dev/null || die "no C++ compiler found" \
  "install GCC 11 or newer (Ubuntu/Debian: sudo apt install build-essential)"
tmpc=$(mktemp -d); trap 'rm -rf "$tmpc"' EXIT
printf '#include <span>\n#include <concepts>\nint main(){int a[2]{}; std::span<int> s(a); return (int)s.size()-2;}\n' > "$tmpc/t.cpp"
"$CXX_BIN" -std=c++20 "$tmpc/t.cpp" -o "$tmpc/t" 2>"$tmpc/cxx.err" || die "$CXX_BIN cannot compile C++20 ($(head -1 "$tmpc/cxx.err"))" \
  "install GCC 11 or newer (sudo apt install g++-12) and run again with CXX=g++-12"
say "compiler   $("$CXX_BIN" --version | head -1)"

# CUDA toolkit
if [ -z "$CUDA_DIR" ]; then
  for c in "${CUDA_HOME:-}" "${CUDA_PATH:-}" "$(dirname "$(dirname "$(command -v nvcc 2>/dev/null || echo /x/x/x)")")" /usr/local/cuda; do
    [ -n "$c" ] && [ -x "$c/bin/nvcc" ] && { CUDA_DIR=$c; break; }
  done
fi
[ -n "$CUDA_DIR" ] && [ -x "$CUDA_DIR/bin/nvcc" ] || die "CUDA toolkit (nvcc) not found" \
  "install the CUDA toolkit $CUDA_MIN_SM120+ (developer.nvidia.com/cuda-downloads; the driver alone is not enough) and pass --cuda /path/to/cuda or set CUDA_HOME"
CUDA_DIR=$(realpath "$CUDA_DIR"); NVCC="$CUDA_DIR/bin/nvcc"
cuda_ver=$("$NVCC" --version | sed -n 's/.*release \([0-9][0-9.]*\).*/\1/p')
ver_ge "$cuda_ver" "$CUDA_MIN" || die "CUDA $cuda_ver is too old (need >= $CUDA_MIN; >= $CUDA_MIN_SM120 for RTX 50)" \
  "install CUDA toolkit $CUDA_MIN_SM120 or newer and pass --cuda /path/to/it"
CUDA_LIB=""
for d in "$CUDA_DIR/lib64" "$CUDA_DIR/lib" "$CUDA_DIR/targets/x86_64-linux/lib"; do
  [ -e "$d/libcublas.so" ] && { CUDA_LIB=$d; break; }
done
[ -n "$CUDA_LIB" ] || die "cuBLAS (libcublas.so) not found under $CUDA_DIR" \
  "install the full CUDA toolkit (it includes cuBLAS), not only the compiler package"
say "CUDA       $cuda_ver ($NVCC)"

# GPU architecture
if [ -z "$ARCH" ]; then
  command -v nvidia-smi >/dev/null || die "cannot detect the GPU architecture (nvidia-smi not found)" \
    "pass it yourself, e.g. --cuda-arch 120 (RTX 50), 89 (RTX 40), 86 (RTX 30)"
  ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' .' | sort -u | paste -sd';' -)
  [ -n "$ARCH" ] || die "nvidia-smi did not report a GPU" "check the NVIDIA driver, or pass --cuda-arch 120 (RTX 50) / 89 (RTX 40)"
fi
[[ "$ARCH" =~ ^[0-9]+[af]?(\;[0-9]+[af]?)*$ ]] || die "bad --cuda-arch '$ARCH'" "use numbers like 120 or \"89;120\""
for a in ${ARCH//;/ }; do
  n=${a%[af]}
  [ "$n" -ge 120 ] && ! ver_ge "$cuda_ver" "$CUDA_MIN_SM120" && die \
    "CUDA $cuda_ver with sm_$n (RTX 50): upstream reports crashes on long prompts with CUDA 12.8" \
    "install CUDA toolkit $CUDA_MIN_SM120 or newer and pass --cuda /path/to/it"
  [ "$n" -lt 120 ] && say "note: sm_$n was never tested with this node (only sm_120 was)"
done
# nvcc must accept the host compiler (a too-new GCC is the usual failure); compile only, no GPU needed
printf '__global__ void k(int*p){*p=1;}\nint main(){return 0;}\n' > "$tmpc/t.cu"
first_arch=${ARCH%%;*}; first_arch=${first_arch%[af]}
"$NVCC" "${CCBIN[@]}" -std=c++17 -arch=sm_"$first_arch" -c "$tmpc/t.cu" -o "$tmpc/t.o" 2>"$tmpc/nvcc.err" || die \
  "nvcc $cuda_ver cannot compile for sm_$first_arch with $CXX_BIN: $(grep -m1 -i error "$tmpc/nvcc.err" || head -1 "$tmpc/nvcc.err")" \
  "use a GCC version your CUDA supports (e.g. CXX=g++-13) or a newer CUDA toolkit; check that sm_$first_arch is right for your GPU"
say "GPU arch   $ARCH"

# disk
mkdir -p "$(dirname "$DIR")"
free_gb=$(df -Pk "$(dirname "$DIR")" | awk 'NR==2{printf "%d", $4/1048576}')
if [ ! -x "$HD" ] || [ $FORCE = 1 ]; then
  [ "$free_gb" -ge "$DISK_MIN_GB" ] || die "only ${free_gb} GB free under $(dirname "$DIR") (need about $DISK_MIN_GB GB)" \
    "free some space or choose another place with --dir /path/with/space"
fi
say "disk       ${free_gb} GB free under $(dirname "$DIR")"

# poly_tok source of llama.cpp
if [ -n "$LLAMA_DIR" ]; then
  LLAMA_DIR=$(realpath -m "$LLAMA_DIR")
  [ -f "$LLAMA_DIR/include/llama.h" ] || die "--llama-dir: $LLAMA_DIR/include/llama.h not found" \
    "point --llama-dir at a llama.cpp checkout, or leave it out to use the copy bundled with PolyStrata"
  LLAMA_LIB=$(dirname "$(find "$LLAMA_DIR/build" -name 'libllama.so' -print -quit 2>/dev/null || true)")
  [ -f "$LLAMA_LIB/libllama.so" ] || die "--llama-dir: no libllama.so under $LLAMA_DIR/build" \
    "build llama.cpp first (cmake -B build -DBUILD_SHARED_LIBS=ON && cmake --build build --target llama), or leave --llama-dir out"
  say "llama.cpp  $LLAMA_DIR (libs in $LLAMA_LIB)"
else
  say "llama.cpp  bundled with PolyStrata (engine/third_party/strata-llama), CPU only, static"
fi

# ---------------------------------------------------------------------------------------------------------------
step "2/5 PolyStrata source ($DIR)"
patch_id() { git patch-id --stable | awk '{print $1}'; }
want_pid=$(patch_id < "$PATCH")
if [ -e "$DIR" ] && [ ! -d "$DIR/.git" ] && [ -n "$(ls -A "$DIR" 2>/dev/null)" ]; then
  die "$DIR exists and is not a git checkout" "remove it or choose another place with --dir"
fi
if [ ! -d "$DIR/.git" ]; then
  say "fetching $REPO_URL at ${BASE_COMMIT:0:9} ..."
  rm -rf "$DIR.partial"
  git init -q "$DIR.partial"
  git -C "$DIR.partial" remote add origin "$REPO_URL"
  if ! git -C "$DIR.partial" fetch -q --depth 1 origin "$BASE_COMMIT" 2>/dev/null; then
    say "shallow fetch not possible, fetching the full history ..."
    git -C "$DIR.partial" fetch -q origin || { rm -rf "$DIR.partial"; die "could not fetch $REPO_URL" \
      "check your internet connection / proxy, or clone it yourself and pass --repo-url /path/to/your/clone"; }
  fi
  git -C "$DIR.partial" -c advice.detachedHead=false checkout -q "$BASE_COMMIT" 2>/dev/null || { rm -rf "$DIR.partial"; die \
    "commit $BASE_COMMIT is not in $REPO_URL" "use the official repository (default --repo-url) or a mirror that contains that commit"; }
  mv "$DIR.partial" "$DIR"
fi
git -C "$DIR" rev-parse -q --verify "$BASE_COMMIT^{commit}" >/dev/null || die \
  "$DIR does not contain the base commit ${BASE_COMMIT:0:9}" "use a fresh --dir, or delete $DIR and run again"
have_pid=$(git -C "$DIR" diff "$BASE_COMMIT" | patch_id)
if [ "$have_pid" = "$want_pid" ]; then
  say "patch already applied (skipped)"
else
  head=$(git -C "$DIR" rev-parse HEAD)
  [ "$head" = "$BASE_COMMIT" ] || die "$DIR is at $(git -C "$DIR" rev-parse --short HEAD), not the base commit ${BASE_COMMIT:0:9} with the patch" \
    "use a fresh --dir, or in $DIR run 'git checkout $BASE_COMMIT' (your own changes there would be lost: back them up)"
  [ -z "$(git -C "$DIR" status --porcelain --untracked-files=no)" ] || die "$DIR has local changes (dirty tree)" \
    "commit/stash them (git -C '$DIR' stash) or use a fresh --dir"
  # git am needs a committer identity; give it one for this command only if the user has none configured
  id_env=()
  git -C "$DIR" config user.email >/dev/null || id_env=(GIT_COMMITTER_NAME=install_polystrata GIT_COMMITTER_EMAIL=install_polystrata@localhost)
  if env "${id_env[@]}" git -C "$DIR" am -q "$PATCH" 2>"$tmpc/am.err"; then
    say "patch applied with git am"
  else
    git -C "$DIR" am --abort 2>/dev/null || true
    say "git am failed ($(head -1 "$tmpc/am.err")); trying git apply ..."
    git -C "$DIR" apply --check "$PATCH" 2>"$tmpc/apply.err" || die "the patch does not apply: $(head -1 "$tmpc/apply.err")" \
      "make sure $DIR is a clean checkout of ${BASE_COMMIT:0:9} (use a fresh --dir) and that $PATCH is unmodified"
    git -C "$DIR" apply --index "$PATCH"
    say "patch applied with git apply (staged, not committed)"
  fi
  [ "$(git -C "$DIR" diff "$BASE_COMMIT" | patch_id)" = "$want_pid" ] || die "after applying, the tree does not match the patch" \
    "delete $DIR and run again; if it repeats, report it with the output above"
fi

if [ $FORCE = 1 ]; then
  say "--force: removing previous build outputs"
  rm -rf "$B" "$TB"; rm -f "$TOK"
fi

# ---------------------------------------------------------------------------------------------------------------
step "3/5 poly_hidden_dump (CMake target; the first build takes several minutes)"
CM_OPTS=(-G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_BUILD_TYPE=Release "${CXX_OPTS[@]}"
  -DCMAKE_CUDA_COMPILER="$NVCC" -DCMAKE_CUDA_ARCHITECTURES="$ARCH"
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_POLY=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON
  -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_GEOMETRY=flash_next -DSTRATA_BUILD_TESTS=OFF)
stamp="$B/.install_polystrata.cmake-options"
if [ -f "$B/build.ninja" ] && [ -f "$stamp" ] && [ "$(cat "$stamp")" = "${CM_OPTS[*]}" ]; then
  say "already configured (skipped)"
else
  cmake -S "$DIR/engine" -B "$B" "${CM_OPTS[@]}" > "$DIR/install-configure.log" 2>&1 || die \
    "CMake configure failed (log: $DIR/install-configure.log; last line: $(tail -1 "$DIR/install-configure.log"))" \
    "read the log; usually a CUDA/compiler mismatch: try CXX=g++-13 or another --cuda, then run again with --force"
  printf '%s' "${CM_OPTS[*]}" > "$stamp"
  say "configured"
fi
t0=$SECONDS
cmake --build "$B" --target poly_hidden_dump -j "$JOBS" > "$DIR/install-build.log" 2>&1 || die \
  "building poly_hidden_dump failed (log: $DIR/install-build.log)" \
  "read the first 'error' in the log; out of memory shows as 'Killed': run again with --jobs 2"
grep -q 'no work to do' "$DIR/install-build.log" && say "poly_hidden_dump up to date (skipped)" || say "built poly_hidden_dump in $((SECONDS-t0)) s"

# ---------------------------------------------------------------------------------------------------------------
step "4/5 poly_hidden_dump_serve (resident mode) and poly_tok (tokenizer)"
if [ -x "$SERVE" ] && [ "$SERVE" -nt "$HD" ] && [ "$SERVE" -nt "$here/hidden_dump_serve.cpp" ] && [ "$SERVE" -nt "$here/build_poly_serve.sh" ]; then
  say "poly_hidden_dump_serve up to date (skipped)"
else
  POLYSTRATA_BUILD_DIR="$B" bash "$here/build_poly_serve.sh" "$here/hidden_dump_serve.cpp" "$SERVE" > "$DIR/install-serve.log" 2>&1 || die \
    "building poly_hidden_dump_serve failed (log: $DIR/install-serve.log)" \
    "read the log; mode=oneshot still works without it (uses poly_hidden_dump)"
  say "built $SERVE"
fi

TOK_SRC="$DIR/tools/dh_hidden_dump/poly_tok.cpp"
POLY_TOK_LIB_VAL=""
if [ -n "$LLAMA_DIR" ]; then
  tok_stamp="llama-dir $LLAMA_DIR"
  [ -f "$LLAMA_LIB/libggml-cuda.so" ] && POLY_TOK_LIB_VAL="$LLAMA_LIB:$CUDA_LIB" || POLY_TOK_LIB_VAL="$LLAMA_LIB"
else
  tok_stamp="bundled"
fi
if [ -x "$TOK" ] && [ "$TOK" -nt "$TOK_SRC" ] && [ "$(cat "$TOK.how" 2>/dev/null)" = "$tok_stamp" ]; then
  say "poly_tok up to date (skipped)"
elif [ -n "$LLAMA_DIR" ]; then
  "$CXX_BIN" -O2 -std=c++17 "$TOK_SRC" -o "$TOK" -I"$LLAMA_DIR/include" -I"$LLAMA_DIR/ggml/include" \
    -L"$LLAMA_LIB" -lllama -Wl,-rpath,"$LLAMA_LIB" -Wl,-rpath-link,"$CUDA_LIB" > "$DIR/install-tok.log" 2>&1 || die \
    "building poly_tok against $LLAMA_DIR failed (log: $DIR/install-tok.log)" "leave --llama-dir out to use the bundled llama.cpp copy"
  echo "$tok_stamp" > "$TOK.how"; say "built $TOK (against $LLAMA_DIR)"
else
  LS="$DIR/engine/third_party/strata-llama"
  { cmake -S "$LS" -B "$TB" -G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_BUILD_TYPE=Release "${CXX_OPTS[@]:0:1}" \
      -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_BLAS=OFF -DLLAMA_OPENSSL=OFF \
      -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF \
    && cmake --build "$TB" --target llama -j "$JOBS"; } > "$DIR/install-tok.log" 2>&1 || die \
    "building the bundled llama.cpp library for poly_tok failed (log: $DIR/install-tok.log)" \
    "read the log; or build poly_tok against your own llama.cpp with --llama-dir /path/to/llama.cpp"
  libs=()
  for l in libllama.a libggml.a libggml-cpu.a libggml-base.a; do
    f=$(find "$TB" -name "$l" -print -quit); [ -n "$f" ] || die "$l missing after the llama.cpp build" "run again with --force"
    libs+=("$f")
  done
  "$CXX_BIN" -O2 -std=c++17 "$TOK_SRC" -o "$TOK" -I"$LS/include" -I"$LS/ggml/include" \
    -Wl,--start-group "${libs[@]}" -Wl,--end-group -lpthread -ldl -lm >> "$DIR/install-tok.log" 2>&1 || die \
    "linking poly_tok failed (log: $DIR/install-tok.log)" "run again with --force; or use --llama-dir /path/to/llama.cpp"
  echo "$tok_stamp" > "$TOK.how"; say "built $TOK (bundled llama.cpp, static, CPU only)"
fi

# ---------------------------------------------------------------------------------------------------------------
step "5/5 self-check (no model, no GPU work)"
fail=0
check_bin() {   # check_bin NAME PATH EXPECTED_TEXT ARGS...
  local name=$1 p=$2 want=$3; shift 3
  if [ ! -x "$p" ]; then say "FAIL $name: missing $p"; fail=1; return; fi
  local miss; miss=$(ldd "$p" 2>&1 | grep 'not found' || true)
  if [ -n "$miss" ]; then say "FAIL $name: unresolved libraries: $(echo $miss)"; fail=1; return; fi
  local out; out=$(CUDA_VISIBLE_DEVICES= "$p" "$@" 2>&1 || true)
  if ! grep -q -- "$want" <<<"$out"; then say "FAIL $name: usage text not printed (got: $(head -1 <<<"$out"))"; fail=1; return; fi
  say "ok   $name  ($(du -h "$p" | cut -f1), libraries resolve, prints usage)"
}
check_bin poly_hidden_dump "$HD" "usage: poly_hidden_dump"
check_bin poly_hidden_dump_serve "$SERVE" "--serve"
check_bin poly_tok "$TOK" "usage: poly_tok"
[ -x "$DIR/tools/dh_hidden_dump/poly_te_dump.sh" ] && say "ok   poly_te_dump.sh (mode=oneshot wrapper)" || { say "FAIL poly_te_dump.sh missing"; fail=1; }
[ $fail = 0 ] || die "self-check failed (see the FAIL lines above)" "run again with --force; if it repeats, report the output above"

q() { printf "'%s'" "${1//\'/\'\\\'\'}"; }
mkdir -p "$(dirname "$ENV_OUT")"
{
  echo "# Written by tools/poly_serve/install_polystrata.sh on $(date -u +%Y-%m-%dT%H:%M:%SZ). Re-run the installer to refresh."
  echo "# The DHD-MedImage node reads this file by itself when these variables are not set in the environment."
  echo "export POLYSTRATA_DIR=$(q "$DIR")"
  echo "export POLY_TOK=$(q "$TOK")"
  echo "export POLY_TOK_LIB=$(q "$POLY_TOK_LIB_VAL")"
  echo "export POLY_HD_SERVE=$(q "$SERVE")"
} > "$ENV_OUT"

step "done in $((SECONDS-t_start)) s"
cat <<MSG
PolyStrata is ready. These lines were written to:
  $ENV_OUT
(the node picks them up automatically; to use them in a shell: source '$ENV_OUT')

$(grep '^export' "$ENV_OUT")

Still needed: the text model GGUF (node input model_path, or POLY_GGUF) and the other model files
(see docs/MEDGEMMA2.md, "Quick install"). The node folder must be ComfyUI/custom_nodes/ComfyUI-DualHead-Dragon.
Nothing else to build for the MedGemma 2 nodes (DualHeadStrataEncode, DHDMedModelPatch); 'python build.py'
(after 'git submodule update --init vendor/llama.cpp') is only for the other Dual-Head Dragon nodes.
MSG
