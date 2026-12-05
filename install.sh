#!/bin/sh
# One-line installer for particleaccelerator (native Softspace unified cavity engine + `pa` CLI)
set -eu

REPO_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"

mkdir -p "$REPO_DIR/bin" "$REPO_DIR/receipts" "$HOME/.local/bin"

if [ "$OS_NAME" = "Darwin" ]; then
    echo "[particleaccelerator] Building primary native Softspace Apple Metal engine (pa_unified_cavity, $ARCH_NAME)..."
    clang++ -std=c++17 -O3 -Wall -Wextra -Werror -ObjC++ -fobjc-arc \
        -framework Metal -framework Foundation \
        "$REPO_DIR/src/pa_unified_cavity.mm" -o "$REPO_DIR/bin/pa_unified_cavity"
    echo "[particleaccelerator] Building legacy SHA-256d compat engines (pa_metal_engine, pa_softspace_v2)..."
    clang++ -std=c++17 -O3 -Wall -Wextra -Werror -ObjC++ -fobjc-arc \
        -framework Metal -framework Foundation \
        "$REPO_DIR/src/pa_metal_engine.mm" -o "$REPO_DIR/bin/pa_metal_engine"
    clang++ -std=c++17 -O3 -Wall -Wextra -Werror -ObjC++ -fobjc-arc \
        -framework Metal -framework Foundation \
        "$REPO_DIR/src/pa_softspace_v2.mm" -o "$REPO_DIR/bin/pa_softspace_v2"
elif command -v nvcc >/dev/null 2>&1; then
    CUDA_SM=""
    if command -v nvidia-smi >/dev/null 2>&1; then
        CUDA_SM="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' .')"
    fi
    if [ -n "$CUDA_SM" ]; then
        CUDA_ARCH="sm_${CUDA_SM}"
    else
        CUDA_ARCH="native"
    fi
    echo "[particleaccelerator] Building primary native Softspace CUDA Tensor Core engine (pa_unified_cavity_cuda, -arch=$CUDA_ARCH, BMMA.88128.XOR.POPC)..."
    nvcc -std=c++17 -O3 -arch="$CUDA_ARCH" -Xcompiler -pthread \
        "$REPO_DIR/src/pa_unified_cavity.cu" -o "$REPO_DIR/bin/pa_unified_cavity_cuda"
    echo "[particleaccelerator] Building legacy SHA-256d compat engines (pa_cuda_engine, pa_softspace_v2_cuda)..."
    nvcc -std=c++17 -O3 -arch="$CUDA_ARCH" "$REPO_DIR/src/pa_cuda_engine.cu" -o "$REPO_DIR/bin/pa_cuda_engine"
    nvcc -std=c++17 -O3 -arch="$CUDA_ARCH" "$REPO_DIR/src/pa_softspace_v2.cu" -o "$REPO_DIR/bin/pa_softspace_v2_cuda"
else
    echo "[particleaccelerator] Warning: neither macOS Metal nor nvcc detected; CPU verifier only." >&2
fi

chmod +x "$REPO_DIR/bin/pa" "$REPO_DIR/src/pa_cpu_ref.py" "$REPO_DIR/bench/prove_optimal.py" "$REPO_DIR/bench/demo_thermodynamic_decoupling.py"
ln -sf "$REPO_DIR/bin/pa" "$HOME/.local/bin/pa"

echo "[particleaccelerator] Installed CLI -> $HOME/.local/bin/pa"
echo "Usage (native Softspace is the default):"
echo "  pa bench                                    # CUDA: SSTen-B1-4B Tensor Core (30-40+ TH/s) | Metal: SSRes-128 (10+ GH/s)"
echo "  ./bin/pa_unified_cavity_cuda                # Standalone NVIDIA Tensor Core Softspace (zero flags needed)"
echo "  ./bin/pa_unified_cavity                     # Standalone Apple Metal Softspace (zero flags needed)"
echo "  pa bench --compat                           # Legacy SHA-256d compatibility benchmark"
