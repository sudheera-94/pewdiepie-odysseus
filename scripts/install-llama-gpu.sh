#!/usr/bin/env bash
# install-llama-gpu.sh — Install a prebuilt CUDA build of llama-cpp-python so
# Cookbook can serve GGUF models on an NVIDIA GPU WITHOUT compiling llama.cpp.
#
# WHY THIS EXISTS
#   The slim Odysseus image ships no CUDA toolkit (nvcc + headers + cudart-dev),
#   so the Cookbook run-script's "build llama-server from source" path fails with
#   "Could NOT find CUDAToolkit (missing: CUDA_CUDART)". Instead of building, this
#   installs abetlen's prebuilt CUDA wheel (no compilation) plus the CUDA 12
#   runtime libs it links against, and wires them up so they load automatically.
#
#   The GPU is only passed THROUGH to the container (driver/libcuda.so.1); the
#   CUDA *runtime* (libcudart.so.12 / libcublas.so.12) is not, so we pip-install
#   it. A cu124 wheel runs fine on a newer (e.g. CUDA 13) driver via back-compat.
#
# WHERE IT INSTALLS
#   Into the per-user site (`pip --user` → $HOME/.local). In Docker that is
#   /app/.local, which is bind-mounted to ./data/local on the host, so the
#   install SURVIVES `docker compose down/up` and container recreates.
#
# USAGE
#   # Native:
#   scripts/install-llama-gpu.sh
#
#   # Docker (run as the app user 'odysseus', uid 1000, HOME=/app):
#   docker compose exec -u 1000 -e HOME=/app odysseus scripts/install-llama-gpu.sh
#   # (or: bash /app/scripts/install-llama-gpu.sh)
#
# OVERRIDES (env vars)
#   LLAMA_CUDA=cu124     CUDA wheel index tag (cu121 cu122 cu123 cu124 …)
#   LLAMA_VERSION=0.3.19 pin a specific llama-cpp-python version (default: newest
#                        wheel available on the index for this Python)
#
# Idempotent: re-running upgrades/repairs the install and re-creates the symlinks.
set -euo pipefail

CUDA_TAG="${LLAMA_CUDA:-cu124}"
INDEX="https://abetlen.github.io/llama-cpp-python/whl/${CUDA_TAG}"
PY="${PYTHON:-python3}"

log() { printf '[install-llama-gpu] %s\n' "$*"; }
die() { printf '[install-llama-gpu] ERROR: %s\n' "$*" >&2; exit 1; }

command -v "$PY" >/dev/null 2>&1 || die "python3 not found"
"$PY" -m pip --version >/dev/null 2>&1 || die "pip not available for $PY"

PYTAG="$("$PY" -c 'import sys;print(f"cp{sys.version_info.major}{sys.version_info.minor}")')"
log "python tag: ${PYTAG}, CUDA wheel index: ${CUDA_TAG}"

# 1) Pick the llama-cpp-python version. Default to the newest prebuilt wheel on
#    the index for this Python tag so we never silently fall back to a CPU sdist.
VER="${LLAMA_VERSION:-}"
if [ -z "$VER" ]; then
  log "querying ${INDEX} for newest ${PYTAG} wheel…"
  VER="$(curl -fsSL "${INDEX}/llama-cpp-python/" 2>/dev/null \
    | grep -oE "llama_cpp_python-[0-9.]+-${PYTAG}-${PYTAG}-linux_x86_64\.whl" \
    | sed -E 's/.*python-([0-9.]+)-.*/\1/' | sort -V | tail -1 || true)"
fi
[ -n "$VER" ] || die "no prebuilt ${PYTAG} wheel found at ${INDEX} (try a different LLAMA_CUDA tag)"
log "installing llama-cpp-python[server]==${VER} (prebuilt CUDA wheel)"

# --only-binary forces the wheel: if no matching wheel exists we fail loudly
# rather than building a CPU-only copy from the PyPI sdist.
"$PY" -m pip install --user --no-cache-dir --only-binary=llama-cpp-python \
  --extra-index-url "$INDEX" "llama-cpp-python[server]==${VER}"

# 2) Install the CUDA 12 runtime libs the wheel links against.
log "installing CUDA 12 runtime libs (libcudart.so.12, libcublas.so.12)"
"$PY" -m pip install --user --no-cache-dir nvidia-cuda-runtime-cu12 nvidia-cublas-cu12

# 3) Symlink those libs next to libllama.so. That dir has RPATH=$ORIGIN, so the
#    dynamic linker finds them with no LD_LIBRARY_PATH — which means the app's
#    serve process picks them up automatically too.
#    NOTE: use find_spec (does NOT import/dlopen llama_cpp) — importing now would
#    fail because the CUDA libs are not linked yet (chicken-and-egg).
LIBDIR="$("$PY" -c 'import importlib.util,os; s=importlib.util.find_spec("llama_cpp"); print(os.path.join(os.path.dirname(s.origin),"lib"))')"
[ -d "$LIBDIR" ] || die "llama_cpp lib dir not found at ${LIBDIR}"
USERSITE="$("$PY" -c 'import site;print(site.getusersitepackages())')"

linked=0
for name in libcudart.so.12 libcublas.so.12 libcublasLt.so.12; do
  src="$(find "${USERSITE}/nvidia" -name "$name" 2>/dev/null | head -1 || true)"
  if [ -n "$src" ]; then
    ln -sf "$src" "${LIBDIR}/${name}"
    log "linked ${name} -> ${src}"
    linked=$((linked + 1))
  else
    log "WARN: ${name} not found under ${USERSITE}/nvidia"
  fi
done
[ "$linked" -ge 2 ] || die "expected to link at least libcudart + libcublas; only linked ${linked}"

# 4) Verify the CUDA backend resolves and GPU offload is real.
log "verifying GPU offload…"
if "$PY" -c 'from llama_cpp import llama_cpp as C; assert C.llama_supports_gpu_offload(); print("[install-llama-gpu] supports_gpu_offload: True")'; then
  log "SUCCESS — Cookbook llama.cpp serves will now run on the GPU."
  log "  Serve a GGUF via Cookbook (llama.cpp backend) with n-gpu-layers 99."
else
  die "llama_cpp imported but GPU offload is not available — check 'ldd ${LIBDIR}/libggml-cuda.so' for missing libs."
fi
