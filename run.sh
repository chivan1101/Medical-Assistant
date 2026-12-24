#!/usr/bin/env bash
#
# run.sh — one entry point for this project.
#
#   ./run.sh help                this text
#   ./run.sh check               preflight: uv, model, RAM, GPU, port
#   ./run.sh setup               uv sync (create .venv, install deps)
#   ./run.sh setup --gpu         ... plus a CUDA build of llama-cpp-python
#   ./run.sh test                unit tests
#   ./run.sh index               build the product index from data/product
#   ./run.sh ui                  the Streamlit UI, pipeline in-process (port 8501)
#   ./run.sh up                  check, then the Streamlit UI
#
# One process: Streamlit runs BioMistral-7B (Q4_K_M GGUF via llama.cpp) and the
# LlamaIndex RAG over data/product in-process. CPU by default; ./run.sh setup --gpu
# for NVIDIA offload.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

c_reset=$'\033[0m'; c_dim=$'\033[2m'; c_red=$'\033[31m'
c_grn=$'\033[32m'; c_ylw=$'\033[33m'; c_cyn=$'\033[36m'

say()  { printf '%s==>%s %s\n' "$c_cyn" "$c_reset" "$*"; }
ok()   { printf '%s  ok%s %s\n' "$c_grn" "$c_reset" "$*"; }
warn() { printf '%swarn%s  %s\n' "$c_ylw" "$c_reset" "$*"; }
fail() { printf '%sfail%s  %s\n' "$c_red" "$c_reset" "$*"; }
die()  { fail "$*"; exit 1; }

have() { command -v "$1" >/dev/null 2>&1; }

# Shell env wins; then .env; then the default. Also used for settings the
# Python side reads, so run.sh and the app agree on host/port/model.
env_get() {
    local key="$1" default="${2:-}" line=""
    if [[ -n "${!key:-}" ]]; then printf '%s' "${!key}"; return 0; fi
    [[ -f .env ]] && line="$(grep -E "^${key}=" .env 2>/dev/null | tail -1 || true)"
    if [[ -n "$line" ]]; then printf '%s' "${line#*=}"; else printf '%s' "$default"; fi
}

need_uv() { have uv || die "uv not found — install: curl -LsSf https://astral.sh/uv/install.sh | sh"; }
uv_run()  { need_uv; uv run "$@"; }
py_run() {
    if [[ -x .venv/bin/python ]]; then .venv/bin/python "$@"; else uv_run python "$@"; fi
}

port_busy() { (echo >/dev/tcp/127.0.0.1/"$1") >/dev/null 2>&1; }

gpu_hardware() {
    have lspci || return 0
    lspci 2>/dev/null | grep -iE "nvidia" | grep -iE "vga|3d|display" | head -1 || true
}

# A CUDA build loads libcuda.so.1 from the NVIDIA driver; without the driver
# (e.g. the GPU sits on nouveau) nothing GPU-related can work, whatever wheels
# are installed.
nvidia_driver_present() {
    [[ -e /proc/driver/nvidia/version ]] && return 0
    have nvidia-smi && nvidia-smi >/dev/null 2>&1 && return 0
    return 1
}

# CUDA runtime/cuBLAS shipped as pip packages (nvidia-*-cu12) live under
# site-packages/nvidia/*/lib; put them on the loader path for every command.
cuda_lib_path() {
    local spd dirs=""
    for spd in .venv/lib/python*/site-packages; do
        [[ -d "$spd/nvidia" ]] || continue
        dirs="$(find "$spd/nvidia" -maxdepth 2 -type d -name lib 2>/dev/null | paste -sd: -)"
    done
    printf '%s' "$dirs"
}

# A cache directory can exist from a failed attempt with no weights in it, so
# look for an actual shard. HF_HOME is the project's .hf/ directory.
model_cached() {
    local id="$1" file="$2" slug root
    slug="models--${id//\//--}"
    for root in "$HF_HOME/hub/$slug/snapshots" "$HOME/.cache/huggingface/hub/$slug/snapshots"; do
        [[ -d "$root" ]] || continue
        # snapshot entries are symlinks into blobs/, so -type f would miss them
        if find "$root" -maxdepth 2 -name "$file" -print -quit 2>/dev/null | grep -q .; then
            return 0
        fi
    done
    return 1
}

avail_ram_mb() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo 2>/dev/null || echo 0; }

# Keep downloaded GGUF weights inside the project rather than in the user's
# home: predictable, gitignored, and one place to delete.
export HF_HOME="${HF_HOME:-$ROOT/.hf}"
UI_PORT="${UI_PORT:-$(env_get UI_PORT 8501)}"
UI_HOST="${UI_HOST:-$(env_get UI_HOST 127.0.0.1)}"
MODEL_ID="${MODEL_ID:-$(env_get MODEL_ID BioMistral/BioMistral-7B-GGUF)}"
MODEL_FILE="${MODEL_FILE:-$(env_get MODEL_FILE ggml-model-Q4_K_M.gguf)}"
INDEX_DIR="${INDEX_DIR:-$(env_get INDEX_DIR data/index)}"
PRODUCT_DIR="${PRODUCT_DIR:-$(env_get PRODUCT_DIR data/product)}"

CUDA_LIBS="$(cuda_lib_path)"
if [[ -n "$CUDA_LIBS" ]]; then
    export LD_LIBRARY_PATH="$CUDA_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

cmd_help() {
    awk 'NR > 2 && /^#/ { sub(/^# ?/, ""); print; next } NR > 2 { exit }' "$0" || true
    (
        cat <<EOF 2>/dev/null

${c_dim}Model:    ${c_reset}$MODEL_ID / $MODEL_FILE
${c_dim}Index:    ${c_reset}$INDEX_DIR  (built from $PRODUCT_DIR)
${c_dim}UI:       ${c_reset}http://$UI_HOST:$UI_PORT  (Streamlit, pipeline in-process)
${c_dim}Overrides:${c_reset}MODEL_ID, MODEL_FILE, N_CTX, N_THREADS, MAX_NEW_TOKENS,
            TEMPERATURE, N_GPU_LAYERS, EMBED_GPU_LAYERS, ANSWER_MODE, UI_HOST, UI_PORT
EOF
    )
}

cmd_check() {
    local errors=0
    say "preflight"

    if have uv; then ok "uv $(uv --version | awk '{print $2}')"
    else fail "uv missing — curl -LsSf https://astral.sh/uv/install.sh | sh"; errors=$((errors + 1)); fi

    if [[ -f .env ]]; then ok ".env present"
    else warn ".env missing — cp .env.example .env"; fi

    if [[ -d .venv ]]; then ok ".venv present"
    else warn ".venv missing — ./run.sh setup"; fi

    if [[ -x .venv/bin/streamlit ]]; then
        ok "Streamlit installed (UI runs the pipeline in-process)"
    elif [[ -d .venv ]]; then
        warn "streamlit missing from .venv — ./run.sh setup"
    fi

    ok "model: $MODEL_ID / $MODEL_FILE"
    if [[ -f "$INDEX_DIR/docstore.json" ]]; then ok "RAG index: $INDEX_DIR"
    else warn "no RAG index at $INDEX_DIR — ./run.sh index (needed for product questions)"; fi
    if model_cached "$MODEL_ID" "$MODEL_FILE"; then ok "GGUF cached locally"
    else warn "not downloaded yet — first question fetches ~4.4 GB"; fi

    local ram; ram="$(avail_ram_mb)"
    if [[ "$ram" -gt 0 && "$ram" -lt 6000 ]]; then
        warn "only ${ram} MB RAM available — a 7B Q4 with a 4k context needs ~5 GB"
    elif [[ "$ram" -gt 0 ]]; then
        ok "available RAM: ${ram} MB"
    fi

    local gpu_hw driver_ok=0
    gpu_hw="$(gpu_hardware)"
    if nvidia_driver_present; then
        driver_ok=1
        local gpu; gpu="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
        ok "GPU: ${gpu:-${gpu_hw:-NVIDIA}} (driver loaded)"
    elif [[ -n "$gpu_hw" ]]; then
        warn "NVIDIA GPU present but driver not loaded: $gpu_hw"
        warn "  CUDA offload needs the NVIDIA driver — install it, then ./run.sh setup --gpu"
    else
        warn "no NVIDIA GPU detected — CPU mode"
    fi

    local gpu_build="unknown"
    if [[ -x .venv/bin/python ]]; then
        gpu_build="$(.venv/bin/python -c 'import llama_cpp; print("yes" if llama_cpp.llama_supports_gpu_offload() else "no")' 2>/dev/null || echo broken)"
    fi
    case "$gpu_build" in
        yes)
            if [[ "$driver_ok" == "1" ]]; then
                ok "llama-cpp-python: GPU offload compiled in"
            else
                warn "llama-cpp-python is a CUDA build but the driver is missing — questions will fail;"
                warn "  ./run.sh setup restores the CPU build, or install the driver first"
            fi ;;
        no) warn "llama-cpp-python is a CPU build — ./run.sh setup --gpu for CUDA (driver required)" ;;
        broken) warn "llama-cpp-python cannot load (missing CUDA libs or driver) — ./run.sh setup restores CPU" ;;
        *) warn "could not probe llama-cpp-python — ./run.sh setup" ;;
    esac
    local layers; layers="$(env_get N_GPU_LAYERS "")"
    if [[ -z "$layers" ]]; then
        if [[ "$gpu_build" == "yes" ]]; then
            ok "N_GPU_LAYERS unset — will auto-offload every layer"
        fi
    elif [[ "$layers" != "0" && "$gpu_build" != "yes" ]]; then
        warn "N_GPU_LAYERS=$layers but this build cannot offload — it will run on CPU"
    elif [[ "$layers" == "0" && "$gpu_build" == "yes" ]]; then
        warn "GPU build present but N_GPU_LAYERS=0 — generation will stay on CPU"
    fi

    local answer_mode; answer_mode="$(py_run -c 'from backend import pipeline; print("extractive" if pipeline.EXTRACTIVE else "full")' 2>/dev/null || echo unknown)"
    case "$answer_mode" in
        full) ok "answer mode: full (BioMistral-7B)" ;;
        extractive) ok "answer mode: extractive (low-memory host: leaflet quotes, no 7B); ANSWER_MODE=full forces the model" ;;
        *) warn "could not determine answer mode" ;;
    esac

    if port_busy "$UI_PORT"; then warn "port $UI_PORT already in use (UI)"
    else ok "port $UI_PORT free (UI)"; fi

    echo
    say "read this before trusting an answer"
    (
        cat <<EOF 2>/dev/null
${c_dim}  * product questions are grounded in data/product with sources; uncovered ones fall back to labelled general knowledge${c_reset}
${c_dim}  * 7B on CPU is slow — ./run.sh setup --gpu enables NVIDIA offload automatically${c_reset}
${c_dim}  * Apache 2.0 model${c_reset}
EOF
    )

    if [[ $errors -gt 0 ]]; then
        echo; fail "$errors blocking problem(s)"; return 1
    fi
    echo; ok "ready"
}

cmd_setup() {
    need_uv
    say "uv sync"
    uv sync
    ok "environment ready"

    if [[ "${1:-}" == "--gpu" ]]; then
        # The NVIDIA driver is a hard prerequisite: a CUDA build cannot load
        # libcuda.so.1 without it, whatever wheels we install.
        if ! nvidia_driver_present; then
            local gpu_hw; gpu_hw="$(gpu_hardware)"
            fail "NVIDIA driver not loaded — CUDA offload cannot work"
            if [[ -n "$gpu_hw" ]]; then
                say "GPU found: $gpu_hw"
                say "but no driver: no /dev/nvidia*, no libcuda.so.1 (GPU is on nouveau)"
            else
                say "no NVIDIA GPU detected on this machine"
            fi
            say "install the driver first (Debian 13 example):"
            say "  1. add contrib non-free non-free-firmware to /etc/apt/sources.list"
            say "  2. sudo apt update && sudo apt install nvidia-driver linux-headers-\\$(uname -r)"
            say "  3. sudo reboot, confirm 'nvidia-smi' works"
            say "  4. ./run.sh setup --gpu"
            say "the CPU build is untouched and still works"
            exit 1
        fi

        say "installing a CUDA build of llama-cpp-python"
        # Build the same version the lockfile pins, so a later `uv sync` does not
        # quietly put the CPU wheel back.
        local ver
        ver="$(.venv/bin/python -c "import importlib.metadata as m; print(m.version('llama-cpp-python'))" 2>/dev/null || true)"
        [[ -n "$ver" ]] || die "llama-cpp-python not installed — run ./run.sh setup first"
        # Prebuilt wheel for this version, if the index has one; else compile.
        if uv pip install --python .venv/bin/python --force-reinstall --no-deps \
            --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124 \
            "llama-cpp-python==$ver" 2>/dev/null; then
            ok "installed the prebuilt CUDA wheel ($ver)"
        else
            say "no wheel for $ver — building from source (needs nvcc and cmake)"
            CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=89" uv pip install --python .venv/bin/python \
                --force-reinstall --no-deps --no-binary llama-cpp-python \
                "llama-cpp-python==$ver" \
                || die "CUDA build failed — install the CUDA toolkit, or stay on CPU"
            ok "built llama-cpp-python $ver with CUDA"
        fi

        # The CUDA wheel links libcudart/libcublas 12; a machine with only the
        # driver has neither. The pip packages supply them.
        say "installing CUDA runtime libraries (nvidia-cuda-runtime-cu12, nvidia-cublas-cu12)"
        uv pip install --python .venv/bin/python \
            "nvidia-cuda-runtime-cu12>=12.4,<13" "nvidia-cublas-cu12>=12.4,<13" \
            || die "could not install the CUDA runtime packages"

        CUDA_LIBS="$(cuda_lib_path)"
        export LD_LIBRARY_PATH="$CUDA_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

        local probe
        probe="$(py_run -c "import llama_cpp; print('yes' if llama_cpp.llama_supports_gpu_offload() else 'no')" 2>/dev/null || true)"
        if [[ "$probe" != "yes" ]]; then
            fail "the CUDA build still cannot load — restoring the CPU build"
            uv pip install --python .venv/bin/python --force-reinstall --no-deps "llama-cpp-python==$ver" >/dev/null 2>&1 || true
            uv pip uninstall --python .venv/bin/python nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 nvidia-cuda-nvrtc-cu12 >/dev/null 2>&1 || true
            die "CUDA setup failed; the CPU build is restored (try ./run.sh setup --gpu with the toolkit installed)"
        fi
        ok "GPU offload compiled in"
        say "N_GPU_LAYERS is auto: all layers on the GPU while this build is installed"
        say "(set N_GPU_LAYERS=0 to force CPU, or a layer count to offload only some)"
    fi
}

cmd_index() {
    [[ -d "$PRODUCT_DIR" ]] || die "no corpus at $PRODUCT_DIR — put product .md/.txt files there"
    say "building the product index from $PRODUCT_DIR (needs only the small embedder)"
    py_run scripts/build_index.py --docs "$PRODUCT_DIR" --out "$INDEX_DIR"
}

cmd_test() {
    say "unit tests"
    if [[ -x .venv/bin/pytest ]]; then .venv/bin/pytest -q; else uv_run pytest -q; fi
}

cmd_ui() {
    [[ -x .venv/bin/streamlit ]] || die "streamlit not installed — ./run.sh setup"
    port_busy "$UI_PORT" && die "UI port $UI_PORT already in use — stop that process, or set UI_PORT"
    say "UI on http://$UI_HOST:$UI_PORT  (one process, pipeline in-process)"
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
        .venv/bin/streamlit run app.py \
        --server.address "$UI_HOST" --server.port "$UI_PORT" \
        --server.headless true --browser.gatherUsageStats false
}

cmd_up() {
    cmd_check || die "fix the problems above first"
    cmd_ui
}

main() {
    local cmd="${1:-help}"; shift || true
    case "$cmd" in
        help|-h|--help) cmd_help ;;
        check|doctor)   cmd_check ;;
        setup)          cmd_setup "$@" ;;
        test)           cmd_test ;;
        index)          cmd_index ;;
        ui)             cmd_ui ;;
        up)             cmd_up ;;
        *) fail "unknown command: $cmd"; echo; cmd_help; exit 2 ;;
    esac
}

main "$@"
