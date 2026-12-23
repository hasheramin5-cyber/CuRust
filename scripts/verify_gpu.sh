#!/usr/bin/env bash
set -euo pipefail

# One-command GPU verification script for CuRust (designed for a fresh Linux / Colab T4 host).
# Fails fast on any error and prints a short PASS/FAIL summary with commit, GPU, and CUDA version.

CURRENT_STEP="init"
COMMIT_SHORT="$(git rev-parse --short HEAD 2>/dev/null || echo 'unknown')"
COMMIT_FULL="$(git rev-parse HEAD 2>/dev/null || echo 'unknown')"
RUN_DATE="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
GPU_NAME="unknown"
GPU_DRIVER="unknown"
GPU_MEM="unknown"
CUDA_VERSION="unknown"
SM_ARCH="${CURUST_CUDA_ARCHITECTURES:-}"
RUST_VER="unknown"
PY_VER="unknown"
SANITIZER_RESULTS=""

print_summary() {
  local rc="$1"
  local status="PASS"
  if [[ "$rc" -ne 0 ]]; then
    status="FAIL"
  fi
  echo ""
  echo "=========================================="
  echo "CuRust GPU Verification Summary"
  echo "=========================================="
  echo "RESULT:       ${status} (exit=${rc})"
  if [[ "$rc" -ne 0 ]]; then
    echo "FAILED STEP:  ${CURRENT_STEP}"
  fi
  echo "DATE (UTC):   ${RUN_DATE}"
  echo "COMMIT:       ${COMMIT_SHORT} (${COMMIT_FULL})"
  echo "GPU:          ${GPU_NAME} (driver ${GPU_DRIVER}, ${GPU_MEM})"
  echo "CUDA:         ${CUDA_VERSION} (SM arch: ${SM_ARCH:-unknown})"
  echo "RUST:         ${RUST_VER}"
  echo "PYTHON:       ${PY_VER}"
  if [[ -n "$SANITIZER_RESULTS" ]]; then
    echo "MEMCHECK:${SANITIZER_RESULTS}"
  fi
  echo "=========================================="
}

trap 'rc=$?; print_summary "$rc"; exit "$rc"' EXIT

echo "[1/8] Detecting GPU and CUDA toolkit..."
CURRENT_STEP="detect-gpu-cuda"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Attach an NVIDIA GPU runtime." >&2
  exit 1
fi

IFS=',' read -r GPU_NAME GPU_DRIVER GPU_MEM COMPUTE_CAP < <(
  nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader | head -n 1 | sed 's/, */,/g'
)
echo "GPU: ${GPU_NAME} | driver ${GPU_DRIVER} | ${GPU_MEM} | compute capability ${COMPUTE_CAP}"

if [[ -z "$SM_ARCH" ]]; then
  SM_ARCH="${COMPUTE_CAP//./}"
fi

export CUDA_PATH="${CUDA_PATH:-/usr/local/cuda}"
export PATH="$HOME/.cargo/bin:${CUDA_PATH}/bin:${PATH}"

if ! command -v nvcc >/dev/null 2>&1; then
  echo "ERROR: nvcc not found on PATH (CUDA_PATH=${CUDA_PATH})." >&2
  exit 1
fi
CUDA_VERSION="$(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p' | head -n 1)"
echo "CUDA release: ${CUDA_VERSION} | target SM arch: ${SM_ARCH}"

if ! command -v compute-sanitizer >/dev/null 2>&1; then
  echo "ERROR: compute-sanitizer not found on PATH." >&2
  exit 1
fi

echo "[2/8] Ensuring system build dependencies..."
CURRENT_STEP="install-system-deps"
MISSING_PKGS=()
for cmd_pkg in "cmake:cmake" "g++:build-essential" "pkg-config:pkg-config"; do
  cmd="${cmd_pkg%%:*}"
  pkg="${cmd_pkg##*:}"
  if ! command -v "$cmd" >/dev/null 2>&1; then
    MISSING_PKGS+=("$pkg")
  fi
done
PY_INC="$(python3 -c 'import sysconfig; print(sysconfig.get_path("include") or "")' 2>/dev/null || true)"
if [[ -z "$PY_INC" || ! -f "${PY_INC}/Python.h" ]]; then
  MISSING_PKGS+=("python3-dev")
fi
if [[ "${#MISSING_PKGS[@]}" -gt 0 ]]; then
  SUDO=""
  if [[ "$(id -u)" -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
  fi
  $SUDO apt-get update -qq
  DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y --no-install-recommends "${MISSING_PKGS[@]}"
fi

echo "[3/8] Ensuring Rust toolchain and Python build/test packages..."
CURRENT_STEP="install-rust-and-python-deps"
if ! command -v cargo >/dev/null 2>&1 || ! command -v rustc >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
  export PATH="$HOME/.cargo/bin:${PATH}"
fi
RUST_VER="$(rustc --version)"
PY_VER="$(python3 --version)"
echo "Rust: ${RUST_VER}"
echo "Python: ${PY_VER}"

python3 -m pip install -q -U pip maturin numpy pytest

export CURUST_ENABLE_CUDA=ON
export CURUST_REQUIRE_CUDA=1
export CURUST_CUDA_ARCHITECTURES="$SM_ARCH"

echo "[4/8] Running cargo test --workspace (CURUST_REQUIRE_CUDA=1)..."
CURRENT_STEP="cargo-test-workspace"
cargo test --workspace -- --nocapture

echo "[5/8] Running Rust examples (expecting Cuda backend)..."
CURRENT_STEP="rust-examples"
HYBRID_OUT="$(cargo run -p curust-sdk --example hybrid_vector_ops)"
echo "$HYBRID_OUT"
grep -q "active backend: Cuda" <<<"$HYBRID_OUT"

TENSOR_OUT="$(cargo run -p curust-sdk --example typed_strided_tensors)"
echo "$TENSOR_OUT"
grep -q "active backend: Cuda" <<<"$TENSOR_OUT"

echo "[6/8] Building and installing CUDA-enabled Python wheel..."
CURRENT_STEP="pip-install-cuda-wheel"
python3 -m pip install --no-build-isolation --force-reinstall .

echo "[7/8] Running pytest suite and Python example..."
CURRENT_STEP="pytest-and-python-example"
python3 -m pytest crates/python/tests -v
PY_EX_OUT="$(python3 examples/python_hybrid_ops.py)"
echo "$PY_EX_OUT"
grep -q "CUDA available: True" <<<"$PY_EX_OUT"
grep -q "Active backend: cuda" <<<"$PY_EX_OUT"

echo "[8/8] Running compute-sanitizer memcheck (leak check full)..."
CURRENT_STEP="compute-sanitizer-memcheck"
JSON_FILE="$(mktemp)"
cargo test --workspace --no-run --message-format=json >"$JSON_FILE"

mapfile -t SAN_BINS < <(
  python3 - "$JSON_FILE" <<'PY'
import json
import sys

want = {
    "curust_cuda_backend": None,
    "curust_sdk": None,
    "cpu_gpu_parity": None,
    "hybrid_execution": None,
}
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    for line in fh:
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if msg.get("reason") != "compiler-artifact":
            continue
        if not msg.get("profile", {}).get("test", False):
            continue
        exe = msg.get("executable")
        target = msg.get("target", {})
        name = target.get("name", "").replace("-", "_")
        if exe and name in want:
            want[name] = exe

missing = [k for k, v in want.items() if v is None]
if missing:
    sys.stderr.write(f"ERROR: missing compiled test binaries: {missing}\n")
    sys.exit(1)

for key in ("curust_cuda_backend", "curust_sdk", "cpu_gpu_parity", "hybrid_execution"):
    print(f"{key}={want[key]}")
PY
)
rm -f "$JSON_FILE"

if [[ "${#SAN_BINS[@]}" -ne 4 ]]; then
  echo "ERROR: expected 4 test binaries for compute-sanitizer, found ${#SAN_BINS[@]}" >&2
  exit 1
fi

for entry in "${SAN_BINS[@]}"; do
  label="${entry%%=*}"
  bin="${entry#*=}"
  echo "--- memcheck: ${label} (${bin}) ---"
  compute-sanitizer --tool memcheck --leak-check full --report-api-errors no --error-exitcode 1 "$bin"
  SANITIZER_RESULTS="${SANITIZER_RESULTS} ${label}=OK"
done
