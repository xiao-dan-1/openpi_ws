#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

GPU="0"
HOST="127.0.0.1"
PORT="8000"
POLICY_CONFIG="pi05_libero"
CHECKPOINT=""
OUTPUT_DIR=""
PRESET=""

MEMORY_FRACTION="0.60"
MAX_BATCH_SIZE="4"
BATCH_TIMEOUT_MS="10"
FAST_PREFIX="1"
FAST_MAX_TOKEN_LEN="80"
MERGE_LORA="0"

BENCHMARK=""
SUITE=""
SUITES=()
PERTURBATIONS=()
SAMPLE_PER_CATEGORY=""
PROMPT_MODE=""
TRIALS=""
REPLAN_STEPS=""
WORKERS="8"
RENDER_BACKEND="egl"
NO_VIDEOS="1"
SEED="7"
SHARD_TIMEOUT_S="1800"
SERVER_STARTUP_TIMEOUT_S="300"
RESUME="0"
DRY_RUN="0"

EXPLICIT_BENCHMARK=""
EXPLICIT_SUITE=""
EXPLICIT_SUITES_SET="0"
EXPLICIT_PERTURBATIONS_SET="0"
EXPLICIT_SAMPLE_PER_CATEGORY=""
EXPLICIT_PROMPT_MODE=""
EXPLICIT_TRIALS=""
EXPLICIT_REPLAN_STEPS=""

usage() {
    cat <<'EOF'
Usage: scripts/run_eval_single_gpu.sh --checkpoint <dir> --output-dir <dir> [options]

Safe single-GPU (24 GB RTX 3090) launcher combining policy server + pooled LIBERO/LIBERO-Plus
evaluator, workspace-local TMPDIR/JAX cache, and post-run NaN/truncation audit.

Required:
  --checkpoint <dir>          Policy checkpoint directory (--policy.dir)
  --output-dir <dir>          Evaluation output directory

Presets (--preset):
  l1-libero                   libero / libero_spatial / 5 trials (50 eps), replan_steps=5
  l1-plus                     libero_plus / all 4 suites / sample=1 / clean, replan_steps=10
  l2-dev                      libero_plus / all 4 suites / sample=5 / clean, replan_steps=10
  l3-libero                   libero / all 4 suites / 50 trials (2000 eps), replan_steps=5
  l3-plus-cam                 libero_plus / all 4 suites / camera / clean, replan_steps=5
  l3-plus-full                libero_plus / all 4 suites / all 7 dims / clean, replan_steps=5

Single-GPU Server & Runtime Defaults:
  --policy-config <name>      pi05_libero | pi05_q5 (default: pi05_libero)
  --gpu <id>                  GPU index (default: 0)
  --port <port>               WebSocket server port (default: 8000)
  --memory-fraction <float>   JAX memory pool fraction (default: 0.60)
  --max-batch-size <int>      Dynamic batch size (default: 4)
  --batch-timeout-ms <float>  Dynamic batching window ms (default: 10)
  --fast-prefix               Enable fast-prefix inference (default: on)
  --no-fast-prefix            Disable fast-prefix inference
  --fast-max-token-len <int>  Fast-prefix max_token_len (default: 80)
  --merge-lora                Merge LoRA weights in memory before warmup (default: off)
  --no-merge-lora             Disable in-memory LoRA weight merging

Evaluator Options (override preset values):
  --benchmark <name>          libero | libero_plus
  --suite <name>              Single suite (clears preset --suites)
  --suites <s1> [s2 ...]      Multiple suites in shared pool
  --perturbations <p1> [...]  LIBERO-Plus perturbation dims
  --sample-per-category <n>   LIBERO-Plus stratified sample per suite/category
  --prompt-mode <mode>        raw | clean
  --trials <n>                Trials per task
  --replan-steps <n>          Action chunk steps before re-query (default: 5 or preset)
  --workers <n>               Evaluator worker processes (default: 8)
  --render-backend <name>     egl | osmesa (default: egl)
  --seed <n>                  Random seed (default: 7)
  --shard-timeout-s <sec>     Per-shard IPC timeout (default: 1800)
  --resume                    Resume interrupted evaluation in --output-dir
  --save-videos               Save rollout MP4s (default: --no-videos)
  --no-videos                 Skip MP4 video encoding (default)
  --dry-run                   Print planned server/eval commands and exit without running
  -h, --help                  Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --preset)
            PRESET="${2:-}"
            shift 2
            ;;
        --checkpoint)
            CHECKPOINT="${2:-}"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="${2:-}"
            shift 2
            ;;
        --policy-config)
            POLICY_CONFIG="${2:-}"
            shift 2
            ;;
        --gpu)
            GPU="${2:-}"
            shift 2
            ;;
        --port)
            PORT="${2:-}"
            shift 2
            ;;
        --memory-fraction)
            MEMORY_FRACTION="${2:-}"
            shift 2
            ;;
        --max-batch-size)
            MAX_BATCH_SIZE="${2:-}"
            shift 2
            ;;
        --batch-timeout-ms)
            BATCH_TIMEOUT_MS="${2:-}"
            shift 2
            ;;
        --fast-prefix)
            FAST_PREFIX="1"
            shift
            ;;
        --no-fast-prefix)
            FAST_PREFIX="0"
            shift
            ;;
        --fast-max-token-len)
            FAST_MAX_TOKEN_LEN="${2:-}"
            shift 2
            ;;
        --merge-lora)
            MERGE_LORA="1"
            shift
            ;;
        --no-merge-lora)
            MERGE_LORA="0"
            shift
            ;;
        --benchmark)
            EXPLICIT_BENCHMARK="${2:-}"
            shift 2
            ;;
        --suite)
            EXPLICIT_SUITE="${2:-}"
            EXPLICIT_SUITES_SET="0"
            SUITES=()
            shift 2
            ;;
        --suites)
            EXPLICIT_SUITES_SET="1"
            EXPLICIT_SUITE=""
            SUITES=()
            shift
            while [[ $# -gt 0 && "$1" != --* ]]; do
                SUITES+=("$1")
                shift
            done
            if [[ ${#SUITES[@]} -eq 0 ]]; then
                echo "Error: --suites requires at least one suite name" >&2
                exit 2
            fi
            ;;
        --perturbations)
            EXPLICIT_PERTURBATIONS_SET="1"
            PERTURBATIONS=()
            shift
            while [[ $# -gt 0 && "$1" != --* ]]; do
                PERTURBATIONS+=("$1")
                shift
            done
            if [[ ${#PERTURBATIONS[@]} -eq 0 ]]; then
                echo "Error: --perturbations requires at least one perturbation name" >&2
                exit 2
            fi
            ;;
        --sample-per-category)
            EXPLICIT_SAMPLE_PER_CATEGORY="${2:-}"
            shift 2
            ;;
        --prompt-mode)
            EXPLICIT_PROMPT_MODE="${2:-}"
            shift 2
            ;;
        --trials)
            EXPLICIT_TRIALS="${2:-}"
            shift 2
            ;;
        --replan-steps)
            EXPLICIT_REPLAN_STEPS="${2:-}"
            shift 2
            ;;
        --workers)
            WORKERS="${2:-}"
            shift 2
            ;;
        --render-backend)
            RENDER_BACKEND="${2:-}"
            shift 2
            ;;
        --seed)
            SEED="${2:-}"
            shift 2
            ;;
        --shard-timeout-s)
            SHARD_TIMEOUT_S="${2:-}"
            shift 2
            ;;
        --resume)
            RESUME="1"
            shift
            ;;
        --save-videos)
            NO_VIDEOS="0"
            shift
            ;;
        --no-videos)
            NO_VIDEOS="1"
            shift
            ;;
        --dry-run)
            DRY_RUN="1"
            shift
            ;;
        *)
            echo "Error: unknown argument '$1'" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "${CHECKPOINT}" || -z "${OUTPUT_DIR}" ]]; then
    echo "Error: --checkpoint and --output-dir are required" >&2
    usage >&2
    exit 2
fi

if [[ -n "${PRESET}" ]]; then
    case "${PRESET}" in
        l1-libero)
            BENCHMARK="libero"
            SUITE="libero_spatial"
            TRIALS="5"
            REPLAN_STEPS="5"
            ;;
        l1-plus)
            BENCHMARK="libero_plus"
            SUITES=("libero_spatial" "libero_object" "libero_goal" "libero_10")
            SAMPLE_PER_CATEGORY="1"
            PROMPT_MODE="clean"
            TRIALS="1"
            REPLAN_STEPS="10"
            ;;
        l2-dev)
            BENCHMARK="libero_plus"
            SUITES=("libero_spatial" "libero_object" "libero_goal" "libero_10")
            SAMPLE_PER_CATEGORY="5"
            PROMPT_MODE="clean"
            TRIALS="1"
            REPLAN_STEPS="10"
            ;;
        l3-libero)
            BENCHMARK="libero"
            SUITES=("libero_spatial" "libero_object" "libero_goal" "libero_10")
            TRIALS="50"
            REPLAN_STEPS="5"
            ;;
        l3-plus-cam)
            BENCHMARK="libero_plus"
            SUITES=("libero_spatial" "libero_object" "libero_goal" "libero_10")
            PERTURBATIONS=("camera")
            PROMPT_MODE="clean"
            TRIALS="1"
            REPLAN_STEPS="5"
            ;;
        l3-plus-full)
            BENCHMARK="libero_plus"
            SUITES=("libero_spatial" "libero_object" "libero_goal" "libero_10")
            PROMPT_MODE="clean"
            TRIALS="1"
            REPLAN_STEPS="5"
            ;;
        *)
            echo "Error: unknown preset '${PRESET}'" >&2
            exit 2
            ;;
    esac
fi

if [[ -n "${EXPLICIT_BENCHMARK}" ]]; then
    BENCHMARK="${EXPLICIT_BENCHMARK}"
fi
if [[ -n "${EXPLICIT_SUITE}" ]]; then
    SUITE="${EXPLICIT_SUITE}"
    SUITES=()
elif [[ "${EXPLICIT_SUITES_SET}" == "1" ]]; then
    SUITE=""
fi
if [[ "${EXPLICIT_PERTURBATIONS_SET}" == "1" ]]; then
    : # PERTURBATIONS already populated
fi
if [[ -n "${EXPLICIT_SAMPLE_PER_CATEGORY}" ]]; then
    SAMPLE_PER_CATEGORY="${EXPLICIT_SAMPLE_PER_CATEGORY}"
fi
if [[ -n "${EXPLICIT_PROMPT_MODE}" ]]; then
    PROMPT_MODE="${EXPLICIT_PROMPT_MODE}"
fi
if [[ -n "${EXPLICIT_TRIALS}" ]]; then
    TRIALS="${EXPLICIT_TRIALS}"
fi
if [[ -n "${EXPLICIT_REPLAN_STEPS}" ]]; then
    REPLAN_STEPS="${EXPLICIT_REPLAN_STEPS}"
fi

BENCHMARK="${BENCHMARK:-libero}"
REPLAN_STEPS="${REPLAN_STEPS:-5}"
if [[ -z "${SUITE}" && ${#SUITES[@]} -eq 0 ]]; then
    SUITE="libero_spatial"
fi

PYTHON_BIN="${WORKSPACE}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
    PYTHON_BIN="$(command -v python3 || command -v python)"
fi

LOCAL_TMPDIR="${WORKSPACE}/.tmp"
CACHE_ROOT="${WORKSPACE}/.cache"
JAX_CACHE_DIR="${CACHE_ROOT}/jax"

SERVER_CMD=(
    "${PYTHON_BIN}" -B -u -m pipeline.inference.serve_policy
    --gpu "${GPU}"
    --policy.config "${POLICY_CONFIG}"
    --policy.dir "${CHECKPOINT}"
    --host "${HOST}"
    --port "${PORT}"
    --memory-fraction "${MEMORY_FRACTION}"
    --max-batch-size "${MAX_BATCH_SIZE}"
    --batch-timeout-ms "${BATCH_TIMEOUT_MS}"
    --compile-cache-dir "${JAX_CACHE_DIR}"
)
if [[ "${MERGE_LORA}" == "1" ]]; then
    SERVER_CMD+=(--merge-lora)
fi
if [[ "${FAST_PREFIX}" == "1" && "${POLICY_CONFIG}" == "pi05_libero" ]]; then
    SERVER_CMD+=(--fast-prefix --fast-max-token-len "${FAST_MAX_TOKEN_LEN}")
fi

EVAL_CMD=(
    "${PYTHON_BIN}" -B -u -m pipeline.eval.eval_libero
    --host "${HOST}"
    --port "${PORT}"
    --benchmark "${BENCHMARK}"
    --workers "${WORKERS}"
    --render-backend "${RENDER_BACKEND}"
    --replan-steps "${REPLAN_STEPS}"
    --shard-timeout-s "${SHARD_TIMEOUT_S}"
    --seed "${SEED}"
    --output-dir "${OUTPUT_DIR}"
)
if [[ ${#SUITES[@]} -gt 0 ]]; then
    EVAL_CMD+=(--suites "${SUITES[@]}")
else
    EVAL_CMD+=(--suite "${SUITE}")
fi
if [[ "${BENCHMARK}" == "libero_plus" ]]; then
    EVAL_CMD+=(--prompt-mode "${PROMPT_MODE:-clean}")
    if [[ ${#PERTURBATIONS[@]} -gt 0 ]]; then
        EVAL_CMD+=(--perturbations "${PERTURBATIONS[@]}")
    fi
    if [[ -n "${SAMPLE_PER_CATEGORY}" ]]; then
        EVAL_CMD+=(--sample-per-category "${SAMPLE_PER_CATEGORY}")
    fi
fi
if [[ -n "${TRIALS}" ]]; then
    EVAL_CMD+=(--trials "${TRIALS}")
fi
if [[ "${NO_VIDEOS}" == "1" ]]; then
    EVAL_CMD+=(--no-videos)
fi
if [[ "${RESUME}" == "1" ]]; then
    EVAL_CMD+=(--resume)
fi

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "WORKSPACE=${WORKSPACE}"
    echo "TMPDIR=${LOCAL_TMPDIR}"
    echo "XDG_CACHE_HOME=${CACHE_ROOT}"
    echo "CUDA_CACHE_PATH=${CACHE_ROOT}/nv/ComputeCache"
    echo "JAX_COMPILATION_CACHE_DIR=${JAX_CACHE_DIR}"
    printf 'SERVER_CMD:'
    printf ' %q' "${SERVER_CMD[@]}"
    printf '\n'
    printf 'EVAL_CMD:'
    printf ' %q' "${EVAL_CMD[@]}"
    printf '\n'
    exit 0
fi

mkdir -p \
    "${LOCAL_TMPDIR}" \
    "${JAX_CACHE_DIR}" \
    "${CACHE_ROOT}/nv/ComputeCache" \
    "${CACHE_ROOT}/nvidia" \
    "${CACHE_ROOT}/mesa_shader_cache" \
    "${CACHE_ROOT}/matplotlib" \
    "${CACHE_ROOT}/torch" \
    "${CACHE_ROOT}/huggingface"
export TMPDIR="${LOCAL_TMPDIR}"
export TEMP="${LOCAL_TMPDIR}"
export TMP="${LOCAL_TMPDIR}"
export XDG_CACHE_HOME="${CACHE_ROOT}"
export CUDA_CACHE_PATH="${CACHE_ROOT}/nv/ComputeCache"
export __GL_SHADER_DISK_CACHE_PATH="${CACHE_ROOT}/nvidia"
export MESA_SHADER_CACHE_DIR="${CACHE_ROOT}/mesa_shader_cache"
export MPLCONFIGDIR="${CACHE_ROOT}/matplotlib"
export TORCH_HOME="${CACHE_ROOT}/torch"
export HF_HOME="${CACHE_ROOT}/huggingface"
export OPENPI_DATA_HOME="${WORKSPACE}/openpi_cache"

if [[ "${RESUME}" != "1" && -e "${OUTPUT_DIR}" ]]; then
    echo "Error: output directory '${OUTPUT_DIR}' already exists (pass --resume or pick a fresh path)" >&2
    exit 2
fi

SERVER_LOG="${LOCAL_TMPDIR}/serve_policy_${PORT}_$$.log"
SERVER_PID=""
cleanup() {
    local rc=$?
    if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
        kill "${SERVER_PID}" 2>/dev/null || true
        wait "${SERVER_PID}" 2>/dev/null || true
    fi
    return "${rc}"
}
trap cleanup EXIT INT TERM

cd "${WORKSPACE}"
echo "[run_eval_single_gpu] Starting policy server on ${HOST}:${PORT} (GPU=${GPU}, mem=${MEMORY_FRACTION}, bs=${MAX_BATCH_SIZE})..."
"${SERVER_CMD[@]}" >"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!

READY="0"
for ((i = 0; i < SERVER_STARTUP_TIMEOUT_S; i++)); do
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
        echo "[run_eval_single_gpu] Policy server exited prematurely. Log tail:" >&2
        tail -n 40 "${SERVER_LOG}" >&2 || true
        exit 1
    fi
    if "${PYTHON_BIN}" -c "import urllib.request; opener = urllib.request.build_opener(urllib.request.ProxyHandler({})); r = opener.open('http://${HOST}:${PORT}/healthz', timeout=2); assert r.status == 200" 2>/dev/null; then
        READY="1"
        break
    fi
    sleep 1
done

if [[ "${READY}" != "1" ]]; then
    echo "[run_eval_single_gpu] Policy server did not become healthy within ${SERVER_STARTUP_TIMEOUT_S}s. Log tail:" >&2
    tail -n 40 "${SERVER_LOG}" >&2 || true
    exit 1
fi

echo "[run_eval_single_gpu] Policy server ready. Running evaluator..."
"${EVAL_CMD[@]}"

echo "[run_eval_single_gpu] Post-run audit on ${OUTPUT_DIR}:"
"${PYTHON_BIN}" - "${OUTPUT_DIR}" <<'PY'
import glob
import json
import os
import sys

out_dir = sys.argv[1]
result_path = os.path.join(out_dir, "result.json")
with open(result_path, "r", encoding="utf-8") as f:
    res = json.load(f)

print(
    f"  status={res.get('status')} eps={res.get('episodes_succeeded')}/{res.get('episodes_completed')} "
    f"rate={res.get('task_success_rate')} elapsed_s={res.get('elapsed_seconds')} "
    f"epm={res.get('episodes_per_min')} replan_steps={res.get('replan_steps')} "
    f"prompt_truncations={res.get('prompt_truncations', 0)}"
)
ctrl_hits = []
for log_path in sorted(glob.glob(os.path.join(out_dir, "workers", "worker_*.log"))):
    with open(log_path, "r", encoding="utf-8", errors="replace") as lf:
        for idx, line in enumerate(lf, 1):
            if "Nan, Inf" in line or "simulation is unstable" in line:
                ctrl_hits.append(f"{os.path.basename(log_path)}:{idx}: {line.strip()}")
print(f"  mujoco_instability_hits={len(ctrl_hits)}")
for hit in ctrl_hits[:5]:
    print(f"    {hit}")
if res.get("status") != "PASS" or ctrl_hits:
    sys.exit(1)
PY
