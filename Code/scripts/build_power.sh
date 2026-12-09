#!/usr/bin/env bash
# Self-contained MPI/CUDA/NVML build; no external makefile or manifest.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CODE_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
DEST="${1:-$CODE_ROOT/scripts/power_sampler}"
CUDA_ROOT="${CUDA_HOME:-${CUDA_PATH:-}}"
if [[ -z "$CUDA_ROOT" ]] && command -v nvcc >/dev/null 2>&1; then
  CUDA_ROOT=$(dirname -- "$(dirname -- "$(command -v nvcc)")")
fi
[[ -n "$CUDA_ROOT" ]] || { echo 'CUDA toolkit not found. Load the CUDA module or set CUDA_HOME.' >&2; exit 2; }
MPI_CC="${MPICC:-mpicc}"
command -v "$MPI_CC" >/dev/null || { echo 'mpicc missing. Load the site MPI/compiler modules or set MPICC.' >&2; exit 2; }
BUILD_DIR=$(mktemp -d "${TMPDIR:-/tmp}/gpu_profile_build.XXXXXX")
trap 'rm -rf -- "$BUILD_DIR"' EXIT
cat > "$BUILD_DIR/probe.c" <<'C'
#include <stddef.h>
#include <stdlib.h>
#include <mpi.h>
#include <cuda_runtime.h>
#include <nvml.h>
int main(void) { size_t n = sizeof(int); return n == 0; }
C
INCLUDES=("-I$CUDA_ROOT/include" "-I$CUDA_ROOT/targets/x86_64-linux/include")
SELECTED=''
if "$MPI_CC" "${INCLUDES[@]}" -c "$BUILD_DIR/probe.c" -o "$BUILD_DIR/probe.o" >"$BUILD_DIR/probe.log" 2>&1; then
  SELECTED='module compiler default'
else
  # A broken /usr/bin/gcc internal-header path was observed on PACE.
  # Probe real installed GCC toolchains through the MPI wrapper, not guessed includes.
  candidates=()
  if [[ -n "${GPU_PROFILE_CC:-}" ]]; then candidates+=("$GPU_PROFILE_CC"); fi
  if command -v gcc >/dev/null 2>&1; then candidates+=("$(command -v gcc)"); fi
  shopt -s nullglob
  candidates+=(/usr/local/pace-apps/spack/packages/linux-rhel9-x86_64_v3/gcc-*/gcc-*/bin/gcc)
  shopt -u nullglob
  for candidate in "${candidates[@]}"; do
    [[ -x "$candidate" ]] || continue
    export OMPI_CC="$candidate" MPICH_CC="$candidate" I_MPI_CC="$candidate"
    if "$MPI_CC" "${INCLUDES[@]}" -c "$BUILD_DIR/probe.c" -o "$BUILD_DIR/probe.o" >"$BUILD_DIR/probe.log" 2>&1; then SELECTED="$candidate"; break; fi
  done
fi
if [[ -z "$SELECTED" ]]; then cat "$BUILD_DIR/probe.log" >&2; echo 'Compiler/MPI/CUDA header probe failed; no workload started.' >&2; exit 2; fi
echo "POWER compiler selected: $SELECTED ($MPI_CC)"
LIBS=()
for directory in "$CUDA_ROOT/lib64" "$CUDA_ROOT/targets/x86_64-linux/lib" "$CUDA_ROOT/lib64/stubs" "$CUDA_ROOT/targets/x86_64-linux/lib/stubs"; do
  [[ ! -d "$directory" ]] || LIBS+=("-L$directory")
done
mkdir -p -- "$(dirname -- "$DEST")"
"$MPI_CC" -std=c11 -D_POSIX_C_SOURCE=200809L -O3 -Wall -Wextra "${INCLUDES[@]}" \
  "$CODE_ROOT/scripts/power_sampler.c" "${LIBS[@]}" -lcudart -lnvidia-ml -lm -o "$BUILD_DIR/power_sampler"
cp -- "$BUILD_DIR/power_sampler" "$DEST"
echo "POWER BUILD CHECK PASSED: $DEST"
