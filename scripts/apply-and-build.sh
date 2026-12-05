#!/usr/bin/env bash
set -euo pipefail

# Apply RDNA3 (gfx1100) patches onto a llama.cpp checkout and build ROCm/HIP binaries.
# Usage:
#   ./scripts/apply-and-build.sh /path/to/llama.cpp [/path/to/build-dir]
# Optional env vars:
#   ROCM_PATH=/opt/rocm
#   AMDGPU_TARGETS=gfx1100
#   JOBS=6
#   TASKSET_CPUS=""        # e.g. "16-23" to restrict build to E-cores for thermal safety
#   TARGET=llama-server    # or "ggml-hip" for fast incremental kernel rebuilds

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="${1:?Usage: $0 /path/to/llama.cpp [build-dir]}"
BUILD_DIR="${2:-${LLAMA_DIR}/build-rdna3}"
PATCH_FILE="${PATCH_FILE:-${REPO_ROOT}/patches/rdna3-gfx1100-full.patch}"
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
AMDGPU_TARGETS="${AMDGPU_TARGETS:-gfx1100}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
TARGET="${TARGET:-llama-server}"
TASKSET_CPUS="${TASKSET_CPUS:-}"

echo "[1/3] Checking patch cleanly against ${LLAMA_DIR}..."
(
  cd "${LLAMA_DIR}"
  if patch --dry-run -p1 -N < "${PATCH_FILE}" >/dev/null 2>&1; then
    patch -p1 -N < "${PATCH_FILE}"
    echo "      Patch applied cleanly."
  elif patch --dry-run -p1 -R < "${PATCH_FILE}" >/dev/null 2>&1; then
    echo "      Patch already applied; skipping."
  else
    echo "ERROR: Patch does not apply cleanly. Inspect conflicts with: patch --dry-run -p1 < ${PATCH_FILE}" >&2
    exit 1
  fi
)

echo "[2/3] Configuring CMake (ROCm HIP, AMDGPU_TARGETS=${AMDGPU_TARGETS})..."
if [ ! -f "${BUILD_DIR}/CMakeCache.txt" ]; then
  HIPCXX="${ROCM_PATH}/llvm/bin/clang++" \
  HIP_PATH="${ROCM_PATH}" \
  cmake -S "${LLAMA_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_HIP=ON \
    -DAMDGPU_TARGETS="${AMDGPU_TARGETS}" \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF
fi

echo "[3/3] Building target '${TARGET}' (-j ${JOBS}${TASKSET_CPUS:+, taskset -c ${TASKSET_CPUS}})..."
BUILD_CMD=(cmake --build "${BUILD_DIR}" --target "${TARGET}" -j "${JOBS}")
if [ -n "${TASKSET_CPUS}" ]; then
  taskset -c "${TASKSET_CPUS}" "${BUILD_CMD[@]}"
else
  "${BUILD_CMD[@]}"
fi

echo "Done! Binaries in: ${BUILD_DIR}/bin"
