#!/bin/sh
# One-line installer for particleaccelerator (`pa` + `pa_softspace_v2`)
set -eu

REPO_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"

mkdir -p "$REPO_DIR/bin" "$REPO_DIR/receipts" "$HOME/.local/bin"

if [ "$OS_NAME" = "Darwin" ]; then
    echo "[particleaccelerator] Building native Apple Metal v1 and Softspace v2 engines ($ARCH_NAME)..."
    clang++ -std=c++17 -O3 -Wall -Wextra -Werror -ObjC++ -fobjc-arc \
        -framework Metal -framework Foundation \
        "$REPO_DIR/src/pa_metal_engine.mm" -o "$REPO_DIR/bin/pa_metal_engine"
    clang++ -std=c++17 -O3 -Wall -Wextra -Werror -ObjC++ -fobjc-arc \
        -framework Metal -framework Foundation \
        "$REPO_DIR/src/pa_softspace_v2.mm" -o "$REPO_DIR/bin/pa_softspace_v2"
elif command -v nvcc >/dev/null 2>&1; then
    echo "[particleaccelerator] Building native NVIDIA CUDA v1 and Softspace v2 engines..."
    nvcc -std=c++17 -O3 -arch=native "$REPO_DIR/src/pa_cuda_engine.cu" -o "$REPO_DIR/bin/pa_cuda_engine"
    nvcc -std=c++17 -O3 -arch=native "$REPO_DIR/src/pa_softspace_v2.cu" -o "$REPO_DIR/bin/pa_softspace_v2_cuda"
else
    echo "[particleaccelerator] Warning: neither macOS Metal nor nvcc detected; CPU verifier only." >&2
fi

chmod +x "$REPO_DIR/bin/pa" "$REPO_DIR/src/pa_cpu_ref.py" "$REPO_DIR/bench/prove_optimal.py" "$REPO_DIR/bench/demo_thermodynamic_decoupling.py"
ln -sf "$REPO_DIR/bin/pa" "$HOME/.local/bin/pa"

echo "[particleaccelerator] Installed CLI -> $HOME/.local/bin/pa"
echo "Usage:"
echo "  pa bench"
echo "  ./bin/pa_softspace_v2 --mode audit --base-nonce 2573300000 --count 4194304"
echo "  ./bin/pa_softspace_v2 --mode reg --versions 16 --base-nonce 0 --count 5242880"
echo "  pa engines spawn --count 4 --node 127.0.0.1:18550 --world <world_id>"
