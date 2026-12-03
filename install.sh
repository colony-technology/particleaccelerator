#!/bin/sh
# One-line installer for particleaccelerator (`pa`)
set -eu

REPO_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"

mkdir -p "$REPO_DIR/bin" "$REPO_DIR/receipts" "$HOME/.local/bin"

if [ "$OS_NAME" = "Darwin" ]; then
    echo "[particleaccelerator] Building native Apple Metal engine ($ARCH_NAME)..."
    clang++ -std=c++17 -O3 -Wall -Wextra -Werror -ObjC++ -fobjc-arc \
        -framework Metal -framework Foundation \
        "$REPO_DIR/src/pa_metal_engine.mm" -o "$REPO_DIR/bin/pa_metal_engine"
elif command -v nvcc >/dev/null 2>&1; then
    echo "[particleaccelerator] Building native NVIDIA CUDA engine..."
    nvcc -std=c++17 -O3 "$REPO_DIR/src/pa_cuda_engine.cu" -o "$REPO_DIR/bin/pa_cuda_engine"
else
    echo "[particleaccelerator] Warning: neither macOS Metal nor nvcc detected; CPU verifier only." >&2
fi

chmod +x "$REPO_DIR/bin/pa" "$REPO_DIR/src/pa_cpu_ref.py" "$REPO_DIR/bench/prove_optimal.py"
ln -sf "$REPO_DIR/bin/pa" "$HOME/.local/bin/pa"

echo "[particleaccelerator] Installed CLI -> $HOME/.local/bin/pa"
echo "Usage:"
echo "  pa bench"
echo "  pa engines spawn --count 4 --node 127.0.0.1:18550 --world <world_id>"
echo "  pa status --node 127.0.0.1:18550"
