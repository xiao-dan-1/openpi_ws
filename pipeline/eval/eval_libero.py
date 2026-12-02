"""Run the official LIBERO evaluator against a WebSocket policy server."""
import argparse
import atexit
import concurrent.futures
import contextlib
import importlib.util
import io
import json
import logging
import os
from pathlib import Path
import queue
import selectors
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from unittest.mock import patch

from pipeline.common.config import WORKSPACE
from pipeline.common.metrics import make_rpc_sample, summarize_rpc_samples
from pipeline.common.reporting import artifact_directory, emit_report
from pipeline.eval.eval_worker import (
    FatalNonFiniteActionError,
    _extract_prompt_truncated,
    _validate_finite_actions,
)
from pipeline.eval.libero_plus import (
    BENCHMARK_CHOICES,
    PROMPT_MODE_CHOICES,
    clamp_video_path,
    extract_clean_prompt,
    install_numba_noise_kernels,
    libero_plus_root,
    load_task_classification,
    magick_runtime_env,
    normalize_perturbations,
    patch_libero_plus_env_args,
    select_libero_plus_tasks,
    sensor_noise_weight_multiplier,
    summarize_by_perturbation,
)
from pipeline.eval.runtime import add_runtime_arguments, dispatch_simulation
from pipeline.inference.policy_rpc import read_server_metadata

SUITE_TASK_COUNTS = {
    "libero_spatial": 10,
    "libero_object": 10,
    "libero_goal": 10,
    "libero_10": 10,
}

SUITE_LPT_WEIGHTS = {
    "libero_10": 520,
    "libero_goal": 300,
    "libero_object": 280,
    "libero_spatial": 220,
}


class EvaluationLog(logging.Handler):
    def __init__(self):
        super().__init__()
        self.errors = []
        self.total_episodes = None
        self.total_successes = None
        self.success_rate = None

    def emit(self, record):
        message = record.getMessage()
        if record.levelno >= logging.ERROR:
            self.errors.append(message)
        if message.startswith("# successes: "):
            self.total_successes = int(message.split(": ", 1)[1].split()[0])
        if message.startswith("Total episodes: "):
            self.total_episodes = int(message.split(": ", 1)[1])
        if message.startswith("Total success rate: "):
            self.success_rate = float(message.split(": ", 1)[1])


def prepare_simulation(backend, benchmark="libero"):
    if sys.version_info[:2] != (3, 8):
        raise RuntimeError("LIBERO simulation requires Python 3.8")
    if backend == "osmesa":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["MUJOCO_GL"] = backend
    os.environ["PYOPENGL_PLATFORM"] = backend
    os.environ["PYNPUT_BACKEND"] = "dummy"
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("LP_NUM_THREADS", "4")

    is_libero_plus = benchmark == "libero_plus"
    if is_libero_plus:
        for key, value in magick_runtime_env(WORKSPACE, os.environ).items():
            os.environ[key] = value
        libero_pkg_root = libero_plus_root(WORKSPACE)
        root = libero_pkg_root / "libero/libero"
        classification_file = root / "benchmark/task_classification.json"
        if not classification_file.is_file():
            raise FileNotFoundError(
                f"Missing LIBERO-Plus task classification: {classification_file}"
            )
    else:
        libero_pkg_root = WORKSPACE / "openpi/third_party/libero"
        root = libero_pkg_root / "libero/libero"

    required_paths = {
        "benchmark_root": root,
        "bddl_files": root / "bddl_files",
        "init_states": root / "init_files",
        "assets": root / "assets",
    }
    label = "LIBERO-Plus" if is_libero_plus else "LIBERO"
    for key, path in required_paths.items():
        if not path.is_dir():
            raise FileNotFoundError(f"Missing {label} {key}: {path}")

    prefix = "openpi-libero-plus-runtime-" if is_libero_plus else "openpi-libero-runtime-"
    temporary = tempfile.TemporaryDirectory(prefix=prefix)
    # LIBERO caches its config path at import time, so keep it until the process exits.
    atexit.register(temporary.cleanup)
    temp_root = Path(temporary.name)
    numba_dir = temp_root / "numba"
    config_dir = temp_root / "config"
    datasets_dir = temp_root / "datasets"
    for directory in (numba_dir, config_dir, datasets_dir):
        directory.mkdir()
    os.environ["NUMBA_CACHE_DIR"] = str(numba_dir)
    paths = {**required_paths, "datasets": datasets_dir}
    # JSON is valid YAML; writing before LIBERO import avoids its interactive prompt.
    (config_dir / "config.yaml").write_text(
        json.dumps({key: str(path) for key, path in paths.items()}, indent=2), encoding="utf-8"
    )
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
    for extra_path in (
        str(WORKSPACE / "openpi/packages/openpi-client/src"),
        str(libero_pkg_root),
    ):
        if extra_path not in sys.path:
            sys.path.insert(0, extra_path)
    if sys.path and sys.path[0] != str(libero_pkg_root):
        if str(libero_pkg_root) in sys.path:
            sys.path.remove(str(libero_pkg_root))
        sys.path.insert(0, str(libero_pkg_root))


class _SelectedTasksSuite:
    def __init__(self, suite, task_ids):
        self._suite = suite
        self._task_ids = [int(tid) for tid in task_ids]
        for tid in self._task_ids:
            if not 0 <= tid < suite.n_tasks:
                raise ValueError(f"task-id must be in 0..{suite.n_tasks - 1}, got {tid}")
        self.n_tasks = len(self._task_ids)

    def get_task(self, index):
        return self._suite.get_task(self._task_ids[index])

    def get_task_init_states(self, index):
        return self._suite.get_task_init_states(self._task_ids[index])

    def __getattr__(self, name):
        return getattr(self._suite, name)


class _SingleTaskSuite:
    n_tasks = 1

    def __init__(self, suite, task_id):
        if not 0 <= task_id < suite.n_tasks:
            raise ValueError(f"task-id must be in 0..{suite.n_tasks - 1}, got {task_id}")
        self._suite = suite
        self._task_id = task_id

    def get_task(self, _index):
        return self._suite.get_task(self._task_id)

    def get_task_init_states(self, _index):
        return self._suite.get_task_init_states(self._task_id)

    def __getattr__(self, name):
        return getattr(self._suite, name)


def _resolve_libero_plus_selection(args, suites):
    classification = load_task_classification(WORKSPACE)
    if args.task_id is not None:
        suite_name = suites[0]
        entries = classification.get(suite_name)
        if not entries:
            raise ValueError(f"Suite {suite_name!r} not found in LIBERO-Plus task_classification.json")
        if not 0 <= args.task_id < len(entries):
            raise ValueError(f"task-id must be in 0..{len(entries) - 1} for {suite_name}, got {args.task_id}")
        return {suite_name: [entries[args.task_id]]}, normalize_perturbations(None)

    normalized_perts = normalize_perturbations(args.perturbations)
    selected = select_libero_plus_tasks(
        classification,
        suites,
        perturbations=normalized_perts,
        sample_per_category=args.sample_per_category,
        seed=args.seed,
    )
    return selected, normalized_perts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Policy server host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Policy server port (default: 8000)")
    parser.add_argument("--benchmark", choices=list(BENCHMARK_CHOICES), default="libero",
                        help="Benchmark variant to evaluate (default: %(default)s)")
    parser.add_argument("--suite", choices=["libero_spatial", "libero_object", "libero_goal", "libero_10"],
                        default=None, help="Single LIBERO suite to evaluate (default: libero_spatial)")
    parser.add_argument("--suites", nargs="+", choices=["libero_spatial", "libero_object", "libero_goal", "libero_10"],
                        default=None, help="Multiple LIBERO suites to run in one shared worker pool")
    parser.add_argument("--perturbations", nargs="+", default=None,
                        help="LIBERO-Plus perturbation dimensions to evaluate (only with --benchmark libero_plus)")
    parser.add_argument("--sample-per-category", type=int, default=None,
                        help="Deterministic per-suite task sample count for each LIBERO-Plus perturbation category")
    parser.add_argument("--prompt-mode", choices=list(PROMPT_MODE_CHOICES), default="raw",
                        help="LIBERO-Plus task prompt mode: raw task.language or clean BDDL instruction (default: %(default)s)")
    parser.add_argument("--schedule", choices=["lpt", "fifo"], default=None,
                        help="Shard dispatch schedule (default: fifo for --suite, lpt for --suites)")
    parser.add_argument("--trials", type=int, default=None,
                        help="Rollouts per task using the first N official initial states (default: 50 for libero, 1 for libero_plus)")
    parser.add_argument("--task-id", type=int, default=None,
                        help="Optional single task index within the suite (default: evaluate all tasks)")
    parser.add_argument("--workers", type=int, default=1,
                        help="Persistent worker processes for shard-parallel evaluation (default: %(default)s)")
    parser.add_argument("--shard-trials", type=int, default=None,
                        help="Max trials per work shard when using --workers > 1 or --resume")
    parser.add_argument("--resume", action="store_true",
                        help="Resume an interrupted evaluation in --output-dir by skipping PASS shards")
    parser.add_argument("--no-videos", action="store_true",
                        help="Skip MP4 rollout video encoding during evaluation")
    parser.add_argument("--shard-timeout-s", type=float, default=1800.0,
                        help="Per-shard IPC timeout in seconds when using pooled workers (default: %(default)s)")
    parser.add_argument("--replan-steps", type=int, default=5,
                        help="Action chunk steps executed before re-querying policy (default: 5; e.g. 10 for dev)")
    parser.add_argument("--seed", type=int, default=7)
    add_runtime_arguments(parser)
    parser.add_argument("--output-dir", type=Path,
                        help="Optionally keep evaluation videos and report; otherwise use temporary files")
    args = parser.parse_args()
    if args.trials is None:
        args.trials = 1 if args.benchmark == "libero_plus" else 50
    if args.benchmark != "libero_plus":
        if args.perturbations is not None:
            parser.error("--perturbations requires --benchmark libero_plus")
        if args.sample_per_category is not None:
            parser.error("--sample-per-category requires --benchmark libero_plus")
    else:
        if args.perturbations is not None:
            try:
                normalize_perturbations(args.perturbations)
            except ValueError as error:
                parser.error(str(error))
        if args.sample_per_category is not None and args.sample_per_category < 1:
            parser.error("--sample-per-category must be >= 1")
    if args.suite is not None and args.suites is not None:
        parser.error("--suite and --suites cannot be used together")
    if args.suites is not None:
        if args.task_id is not None:
            parser.error("--task-id cannot be used with --suites")
        if len(set(args.suites)) != len(args.suites):
            parser.error("--suites cannot contain duplicate suite names")
    else:
        if args.suite is None:
            args.suite = "libero_spatial"
    if args.benchmark == "libero_plus" and args.task_id is not None and (
        args.perturbations is not None or args.sample_per_category is not None
    ):
        parser.error("--task-id cannot be used with --perturbations or --sample-per-category")
    if not 1 <= args.trials <= 50 or not 1 <= args.port <= 65535 or (args.task_id is not None and args.task_id < 0):
        parser.error("trials must be 1..50; port 1..65535; task-id >= 0")
    if args.benchmark == "libero" and args.task_id is not None and args.task_id >= SUITE_TASK_COUNTS[args.suite]:
        parser.error(f"task-id must be < {SUITE_TASK_COUNTS[args.suite]} for {args.suite}")
    if args.workers < 1:
        parser.error("workers must be >= 1")
    if args.shard_trials is not None and args.shard_trials < 1:
        parser.error("shard-trials must be >= 1")
    if args.shard_timeout_s <= 0:
        parser.error("shard-timeout-s must be > 0")
    if args.replan_steps < 1:
        parser.error("--replan-steps must be >= 1")
    if args.resume and args.output_dir is None:
        parser.error("--resume requires --output-dir")
    dispatch_simulation(parser, args, module="pipeline.eval.eval_libero", workspace=WORKSPACE)
    with artifact_directory(args.output_dir, exist_ok=args.resume) as output:
        if args.suites is not None:
            run_multi_suite_evaluation(args, output)
        elif args.workers > 1 or args.resume:
            run_pooled_evaluation(args, output)
        else:
            run_evaluation(args, output)


def _terminate_processes(processes):
    for proc in processes:
        if proc.poll() is None:
            proc.terminate()
    for proc in processes:
        if proc.poll() is None:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def _readline_with_timeout(stream, timeout_s):
    """Read one line from a pipe with a bounded wall-clock timeout; returns (timed_out, line)."""
    if timeout_s is None or not hasattr(stream, "fileno"):
        return False, stream.readline()
    try:
        fd = stream.fileno()
    except (OSError, ValueError, io.UnsupportedOperation):
        return False, stream.readline()
    sel = selectors.DefaultSelector()
    try:
        sel.register(fd, selectors.EVENT_READ)
        events = sel.select(timeout=float(timeout_s))
        if not events:
            return True, ""
    finally:
        sel.close()
    return False, stream.readline()


def _resolve_shard_trials(task_id, num_tasks, trials, workers, shard_trials):
    if shard_trials is not None:
        return int(shard_trials)
    if task_id is not None:
        if trials >= workers * 2:
            return min(5, max(1, (trials + workers * 2 - 1) // (workers * 2)))
        return max(1, (trials + workers - 1) // workers)
    if trials == 1:
        return 1
    return max(1, min(10, (num_tasks * trials + workers * 2 - 1) // (workers * 2)))


def build_shards(suite, task_id, trials, workers, shard_trials=None, schedule="fifo", task_specs=None, benchmark="libero"):
    """Build deterministic (task_id, trial_indices) work shards."""
    if task_specs is None:
        task_entries = [
            {"task_id": tid, "category": None, "difficulty_level": None, "name": None}
            for tid in ([task_id] if task_id is not None else list(range(SUITE_TASK_COUNTS[suite])))
        ]
    else:
        task_entries = list(task_specs)

    step = _resolve_shard_trials(task_id, len(task_entries), trials, workers, shard_trials)
    shards = []
    for entry in task_entries:
        tid = int(entry["task_id"])
        for start in range(0, trials, step):
            indices = list(range(start, min(start + step, trials)))
            shard_id = f"task_{tid:02d}_trials_{indices[0]:02d}_{indices[-1]:02d}"
            shard = {
                "shard_id": shard_id,
                "global_shard_id": shard_id,
                "suite": suite,
                "task_id": tid,
                "trial_indices": indices,
            }
            if benchmark == "libero_plus":
                noise_mult = sensor_noise_weight_multiplier(entry.get("category"), entry.get("name", ""))
                shard.update({
                    "benchmark": "libero_plus",
                    "perturbation": entry.get("category"),
                    "difficulty_level": entry.get("difficulty_level"),
                    "task_name": entry.get("name"),
                    "_lpt_weight": len(indices) * noise_mult,
                })
            shards.append(shard)
    if schedule == "lpt":
        shards.sort(
            key=lambda item: (
                -item.get("_lpt_weight", len(item["trial_indices"])),
                item["task_id"],
                item["trial_indices"][0],
            )
        )
    for item in shards:
        item.pop("_lpt_weight", None)
    return shards, step


def build_multi_suite_shards(
    suites,
    trials,
    workers,
    shard_trials=None,
    schedule="lpt",
    selected_tasks_by_suite=None,
    benchmark="libero",
):
    """Build cross-suite work shards with optional longest-processing-time-first (LPT) ordering."""
    if selected_tasks_by_suite is None:
        suite_entries_map = {
            suite: [
                {"task_id": tid, "category": None, "difficulty_level": None, "name": None}
                for tid in range(SUITE_TASK_COUNTS[suite])
            ]
            for suite in suites
        }
    else:
        suite_entries_map = {suite: list(selected_tasks_by_suite[suite]) for suite in suites}

    total_tasks = sum(len(suite_entries_map[suite]) for suite in suites)
    step = _resolve_shard_trials(None, total_tasks, trials, workers, shard_trials)
    shards = []
    for suite_idx, suite in enumerate(suites):
        suite_weight = SUITE_LPT_WEIGHTS.get(suite, 0)
        for entry in suite_entries_map[suite]:
            tid = int(entry["task_id"])
            for start in range(0, trials, step):
                indices = list(range(start, min(start + step, trials)))
                shard_id = f"task_{tid:02d}_trials_{indices[0]:02d}_{indices[-1]:02d}"
                shard = {
                    "shard_id": shard_id,
                    "global_shard_id": f"{suite}/{shard_id}",
                    "suite": suite,
                    "_suite_idx": suite_idx,
                    "task_id": tid,
                    "trial_indices": indices,
                }
                if benchmark == "libero_plus":
                    noise_mult = sensor_noise_weight_multiplier(entry.get("category"), entry.get("name", ""))
                    shard.update({
                        "benchmark": "libero_plus",
                        "perturbation": entry.get("category"),
                        "difficulty_level": entry.get("difficulty_level"),
                        "task_name": entry.get("name"),
                        "_lpt_weight": suite_weight * len(indices) * noise_mult,
                    })
                shards.append(shard)
    if schedule == "lpt":
        shards.sort(
            key=lambda item: (
                -item.get("_lpt_weight", SUITE_LPT_WEIGHTS.get(item["suite"], 0)),
                -len(item["trial_indices"]),
                item["_suite_idx"],
                item["task_id"],
                item["trial_indices"][0],
            )
        )
    for item in shards:
        item.pop("_suite_idx", None)
        item.pop("_lpt_weight", None)
    return shards, step


def _is_valid_resumed_shard(
    data,
    shard,
    suite,
    seed,
    benchmark="libero",
    prompt_mode="raw",
    replan_steps=5,
):
    if not isinstance(data, dict):
        return False
    expected_len = len(shard["trial_indices"])
    recorded_replan = 5 if "replan_steps" not in data else data.get("replan_steps")
    base_ok = (
        data.get("status") == "PASS"
        and data.get("shard_id") == shard["shard_id"]
        and data.get("suite") == suite
        and data.get("seed") == seed
        and recorded_replan == int(replan_steps)
        and data.get("task_id") == shard["task_id"]
        and data.get("trial_indices") == shard["trial_indices"]
        and data.get("episodes_completed") == expected_len
    )
    if not base_ok:
        return False
    if benchmark == "libero_plus":
        return (
            data.get("benchmark") == "libero_plus"
            and data.get("prompt_mode", "raw") == prompt_mode
            and data.get("perturbation") == shard.get("perturbation")
        )
    return True


def _check_server_preflight_warnings(
    metadata,
    *,
    benchmark="libero",
    prompt_mode="raw",
    render_backend="osmesa",
    workers=1,
):
    warnings = []
    if not isinstance(metadata, dict):
        return warnings
    fast_prefix = metadata.get("fast_prefix")
    if benchmark == "libero_plus" and isinstance(fast_prefix, dict) and fast_prefix.get("enabled"):
        max_token_len = fast_prefix.get("max_token_len")
        if isinstance(max_token_len, int) and not isinstance(max_token_len, bool) and max_token_len < 64:
            msg = (
                "Server fast-prefix max_token_len={} (< 64) with benchmark=libero_plus (prompt_mode={}) "
                "may truncate long prompts; recommend --fast-max-token-len 80."
            ).format(max_token_len, prompt_mode)
            logging.warning(msg)
            warnings.append(msg)
    server_runtime = metadata.get("server_runtime")
    if render_backend == "egl" and isinstance(server_runtime, dict):
        mem_frac = server_runtime.get("memory_fraction")
        max_bs = server_runtime.get("max_batch_size")
        if isinstance(mem_frac, (int, float)) and not isinstance(mem_frac, bool) and float(mem_frac) > 0.65:
            msg = (
                "Co-located render_backend=egl (workers={}) with server memory_fraction={:.2f} (> 0.65, max_batch_size={}) "
                "risks CUDA OOM on 24 GB GPUs; recommend --memory-fraction 0.60."
            ).format(workers, float(mem_frac), max_bs)
            logging.warning(msg)
            warnings.append(msg)
    return warnings


def _count_prompt_truncations(shards, shard_reports):
    total = 0
    for shard in shards:
        data = shard_reports.get(shard["global_shard_id"])
        if isinstance(data, dict):
            total += int(data.get("prompt_truncations") or 0)
    return total


def _atomic_write_json(path, payload):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(str(tmp), str(target))


def _build_worker_env(render_backend, benchmark="libero"):
    child_env = os.environ.copy()
    if benchmark == "libero_plus":
        child_env = magick_runtime_env(WORKSPACE, child_env)
    child_env["OMP_NUM_THREADS"] = "1"
    child_env["LP_NUM_THREADS"] = "1"
    child_env["OPENBLAS_NUM_THREADS"] = "1"
    child_env["MKL_NUM_THREADS"] = "1"
    child_env["NUMEXPR_NUM_THREADS"] = "1"
    child_env["TORCH_NUM_THREADS"] = "1"
    child_env.setdefault("MALLOC_ARENA_MAX", "2")
    if render_backend == "osmesa":
        child_env["CUDA_VISIBLE_DEVICES"] = ""
    return child_env


def _load_resumed_and_pending_shards(
    shards,
    shard_path_fn,
    seed,
    resume,
    benchmark="libero",
    prompt_mode="raw",
    replan_steps=5,
):
    shard_reports = {}
    resumed_keys = []
    pending_shards = []
    for shard in shards:
        key = shard["global_shard_id"]
        shard_path = shard_path_fn(shard)
        if resume and shard_path.is_file():
            try:
                existing = json.loads(shard_path.read_text(encoding="utf-8"))
            except ValueError:
                existing = None
            if _is_valid_resumed_shard(
                existing,
                shard,
                shard["suite"],
                seed,
                benchmark=benchmark,
                prompt_mode=prompt_mode,
                replan_steps=replan_steps,
            ):
                shard_reports[key] = existing
                resumed_keys.append(key)
                continue
        pending_shards.append(shard)
    return shard_reports, resumed_keys, pending_shards


def _execute_shard_pool(
    args,
    workers_dir,
    pending_shards,
    shard_reports,
    executed_keys,
    shard_path_fn,
    video_dir_fn,
    videos_out_dir_fn,
    shard_spans=None,
):
    effective_workers = min(args.workers, len(pending_shards)) if pending_shards else 0
    if effective_workers <= 0:
        return []
    benchmark = getattr(args, "benchmark", "libero") or "libero"
    prompt_mode = getattr(args, "prompt_mode", "raw") or "raw"
    child_env = _build_worker_env(args.render_backend) if benchmark == "libero" else _build_worker_env(
        args.render_backend, benchmark=benchmark
    )
    active_lock = threading.Lock()
    active_procs = {}
    results_lock = threading.Lock()
    stop_event = threading.Event()
    worker_errors = []

    work_queue = queue.Queue()
    for shard in pending_shards:
        work_queue.put(shard)

    def run_worker(worker_index):
        log_path = workers_dir / f"worker_{worker_index}.log"
        cmd = [
            sys.executable, "-B", "-u", "-m", "pipeline.eval.eval_worker",
            "--host", args.host,
            "--port", str(args.port),
            "--render-backend", args.render_backend,
            "--log-file", str(log_path),
        ]
        if benchmark != "libero":
            cmd.extend(["--benchmark", benchmark, "--prompt-mode", prompt_mode])
        proc = subprocess.Popen(
            cmd,
            cwd=str(WORKSPACE),
            env=child_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        with active_lock:
            active_procs[id(proc)] = proc
        try:
            while not stop_event.is_set():
                try:
                    shard = work_queue.get_nowait()
                except queue.Empty:
                    break
                shard_id = shard["shard_id"]
                global_id = shard["global_shard_id"]
                shard_path = shard_path_fn(shard)
                video_dir = video_dir_fn(shard)
                shard_path.parent.mkdir(parents=True, exist_ok=True)
                task_payload = {
                    "shard_id": shard_id,
                    "suite": shard["suite"],
                    "task_id": shard["task_id"],
                    "trial_indices": shard["trial_indices"],
                    "seed": args.seed,
                    "replan_steps": getattr(args, "replan_steps", 5),
                    "no_videos": args.no_videos,
                    "video_dir": str(video_dir),
                    "shard_result_path": str(shard_path),
                }
                if benchmark == "libero_plus":
                    task_payload.update({
                        "benchmark": benchmark,
                        "prompt_mode": prompt_mode,
                        "perturbation": shard.get("perturbation"),
                        "difficulty_level": shard.get("difficulty_level"),
                        "task_name": shard.get("task_name"),
                    })
                dispatched_at = time.monotonic()
                proc.stdin.write(json.dumps(task_payload) + "\n")
                proc.stdin.flush()
                shard_timeout_s = getattr(args, "shard_timeout_s", 1800.0)
                timed_out, ack_line = _readline_with_timeout(proc.stdout, shard_timeout_s)
                finished_at = time.monotonic()
                if timed_out:
                    _terminate_processes([proc])
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:] if log_path.is_file() else ""
                    with results_lock:
                        worker_errors.append(
                            f"Worker {worker_index} timed out after {shard_timeout_s}s on {global_id}: {tail}"
                        )
                    stop_event.set()
                    break
                if not ack_line:
                    returncode = proc.poll()
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:] if log_path.is_file() else ""
                    with results_lock:
                        worker_errors.append(
                            f"Worker {worker_index} exited unexpectedly (code={returncode}) on {global_id}: {tail}"
                        )
                    stop_event.set()
                    break
                ack = json.loads(ack_line)
                if shard_path.is_file():
                    shard_data = json.loads(shard_path.read_text(encoding="utf-8"))
                else:
                    shard_data = {
                        "status": ack.get("status", "FAIL"),
                        "shard_id": shard_id,
                        "suite": shard["suite"],
                        "task_id": shard["task_id"],
                        "trial_indices": shard["trial_indices"],
                        "episodes_completed": ack.get("episodes_completed", 0),
                        "episodes_succeeded": ack.get("episodes_succeeded", 0),
                        "elapsed_seconds": ack.get("elapsed_seconds", 0.0),
                        "rpc_samples": [],
                        "error": ack.get("error") or "Missing shard result JSON",
                    }
                with results_lock:
                    shard_reports[global_id] = shard_data
                    executed_keys.append(global_id)
                    if shard_spans is not None:
                        shard_spans[global_id] = (dispatched_at, finished_at)
                if args.output_dir is not None and not args.no_videos and video_dir.is_dir():
                    dst_videos = videos_out_dir_fn(shard)
                    dst_videos.mkdir(parents=True, exist_ok=True)
                    for mp4 in video_dir.glob("*.mp4"):
                        shutil.move(str(mp4), str(dst_videos / f"{shard_id}_{mp4.name}"))
                    shutil.rmtree(str(video_dir), ignore_errors=True)
                logging.info(
                    "Shard %s (%d/%d pending) finished: status=%s, eps=%s, elapsed=%.1fs",
                    global_id, len(executed_keys), len(pending_shards),
                    shard_data.get("status"), shard_data.get("episodes_completed"),
                    shard_data.get("elapsed_seconds", 0.0),
                )
                if shard_data.get("status") != "PASS":
                    with results_lock:
                        worker_errors.append(f"Shard {global_id} failed: {shard_data.get('error')}")
                    stop_event.set()
                    break
        finally:
            try:
                if proc.stdin is not None and not proc.stdin.closed:
                    proc.stdin.close()
            except OSError:
                pass
            if proc.poll() is None:
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    _terminate_processes([proc])
            with active_lock:
                active_procs.pop(id(proc), None)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=effective_workers) as executor:
            futures = [executor.submit(run_worker, idx) for idx in range(effective_workers)]
            for future in futures:
                future.result()
    except BaseException:
        with active_lock:
            remaining = list(active_procs.values())
        if remaining:
            _terminate_processes(remaining)
        raise
    return worker_errors


def _aggregate_shards(shards, shard_reports, resumed_count, executed_count, effective_shard_trials):
    task_buckets = {}
    all_rpc_samples = []
    failed_shards = []
    stage_totals = {}
    for shard in shards:
        key = shard["global_shard_id"]
        data = shard_reports.get(key)
        tid = shard["task_id"]
        bucket = task_buckets.setdefault(tid, {
            "task_id": tid,
            "perturbation": shard.get("perturbation"),
            "difficulty_level": shard.get("difficulty_level"),
            "task_name": shard.get("task_name"),
            "episodes_completed": 0,
            "episodes_succeeded": 0,
            "elapsed_seconds": 0.0,
            "rpc_samples": [],
            "status": "PASS",
            "errors": [],
        })
        if data is None or data.get("status") != "PASS":
            bucket["status"] = "FAIL"
            failed_shards.append(key)
            if data and data.get("error"):
                bucket["errors"].append(data["error"])
        if data is not None:
            bucket["episodes_completed"] += int(data.get("episodes_completed") or 0)
            bucket["episodes_succeeded"] += int(data.get("episodes_succeeded") or 0)
            bucket["elapsed_seconds"] = round(bucket["elapsed_seconds"] + float(data.get("elapsed_seconds") or 0.0), 3)
            samples = data.get("rpc_samples") or []
            bucket["rpc_samples"].extend(samples)
            all_rpc_samples.extend(samples)
            shard_stages = data.get("stage_timing")
            if isinstance(shard_stages, dict):
                for stage_key, stage_val in shard_stages.items():
                    if isinstance(stage_val, (int, float)) and not isinstance(stage_val, bool):
                        stage_totals[stage_key] = round(stage_totals.get(stage_key, 0.0) + float(stage_val), 3)

    task_results = []
    for tid in sorted(task_buckets):
        bucket = task_buckets[tid]
        completed = bucket["episodes_completed"]
        succeeded = bucket["episodes_succeeded"]
        entry = {
            "task_id": tid,
            "status": bucket["status"],
            "episodes_completed": completed,
            "episodes_succeeded": succeeded,
            "task_success_rate": (succeeded / completed) if completed > 0 else None,
            "elapsed_seconds": bucket["elapsed_seconds"],
            "rpc_timing": summarize_rpc_samples(bucket["rpc_samples"]),
        }
        if bucket.get("perturbation") is not None:
            entry["perturbation"] = bucket["perturbation"]
            entry["difficulty_level"] = bucket.get("difficulty_level")
            entry["task_name"] = bucket.get("task_name")
        if bucket["errors"]:
            entry["error"] = "; ".join(bucket["errors"])
        task_results.append(entry)

    shards_summary = {
        "total": len(shards),
        "resumed": resumed_count,
        "executed": executed_count,
        "failed": len(failed_shards),
        "shard_trials": effective_shard_trials,
    }
    return task_results, all_rpc_samples, failed_shards, stage_totals, shards_summary


def _validate_resume_manifest(
    existing_manifest,
    base_pairs,
    current_pipeline,
    requested_shard_trials,
    *,
    benchmark="libero",
    prompt_mode="raw",
    normalized_perts=None,
    sample_per_category=None,
    task_id=None,
    replan_steps=5,
):
    for key, value in base_pairs:
        if existing_manifest.get(key) != value:
            raise ValueError(f"Resume configuration differs for {key}: {existing_manifest.get(key)} != {value}")
    recorded_replan = 5 if "replan_steps" not in existing_manifest else existing_manifest.get("replan_steps")
    if recorded_replan != int(replan_steps):
        raise ValueError(f"Resume configuration differs for replan_steps: {recorded_replan} != {replan_steps}")
    if benchmark == "libero_plus" or "benchmark" in existing_manifest:
        recorded_benchmark = existing_manifest.get("benchmark", "libero")
        if recorded_benchmark != benchmark:
            raise ValueError(f"Resume configuration differs for benchmark: {recorded_benchmark} != {benchmark}")
    if benchmark == "libero_plus":
        for key, value in (
            ("prompt_mode", prompt_mode),
            ("perturbations", normalized_perts if task_id is None else None),
            ("sample_per_category", sample_per_category),
        ):
            if existing_manifest.get(key) != value:
                raise ValueError(f"Resume configuration differs for {key}: {existing_manifest.get(key)} != {value}")
    recorded_pipeline = existing_manifest.get("pipeline_identity")
    if (recorded_pipeline is not None or current_pipeline is not None) and recorded_pipeline != current_pipeline:
        raise ValueError("Resume server metadata differs from original evaluation")
    recorded_shard_trials = existing_manifest.get("shard_trials")
    if requested_shard_trials is None and isinstance(recorded_shard_trials, int):
        requested_shard_trials = recorded_shard_trials
    elif requested_shard_trials is not None and recorded_shard_trials != requested_shard_trials:
        raise ValueError(
            f"Resume shard-trials differs: {recorded_shard_trials} != {requested_shard_trials}"
        )
    return requested_shard_trials


def run_pooled_evaluation(args, output):
    logging.basicConfig(level=logging.INFO, force=True)
    metadata = read_server_metadata(args.host, args.port)
    started = time.monotonic()

    benchmark = getattr(args, "benchmark", "libero") or "libero"
    prompt_mode = getattr(args, "prompt_mode", "raw") or "raw"
    replan_steps = int(getattr(args, "replan_steps", 5))
    sample_per_category = getattr(args, "sample_per_category", None)
    _check_server_preflight_warnings(
        metadata,
        benchmark=benchmark,
        prompt_mode=prompt_mode,
        render_backend=args.render_backend,
        workers=args.workers,
    )
    selected_tasks = None
    normalized_perts = None
    if benchmark == "libero_plus":
        selected_tasks, normalized_perts = _resolve_libero_plus_selection(args, [args.suite])

    shards_dir = output / "shards"
    workers_dir = output / "workers"
    shards_dir.mkdir(parents=True, exist_ok=True)
    workers_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output / "shards_manifest.json"
    requested_shard_trials = args.shard_trials
    effective_schedule = args.schedule or "fifo"
    if args.resume and manifest_path.is_file():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        requested_shard_trials = _validate_resume_manifest(
            existing_manifest,
            (
                ("suite", args.suite),
                ("task_id", args.task_id),
                ("trials_per_task", args.trials),
                ("seed", args.seed),
            ),
            metadata.get("pipeline"),
            requested_shard_trials,
            benchmark=benchmark,
            prompt_mode=prompt_mode,
            normalized_perts=normalized_perts,
            sample_per_category=sample_per_category,
            task_id=args.task_id,
            replan_steps=replan_steps,
        )

    if benchmark == "libero_plus":
        suite_specs = selected_tasks[args.suite]
        shards, effective_shard_trials = build_shards(
            args.suite,
            args.task_id,
            args.trials,
            args.workers,
            requested_shard_trials,
            schedule=effective_schedule,
            task_specs=suite_specs,
            benchmark="libero_plus",
        )
        expected_task_count = len(suite_specs)
    else:
        shards, effective_shard_trials = build_shards(
            args.suite, args.task_id, args.trials, args.workers, requested_shard_trials, schedule=effective_schedule
        )
        expected_task_count = 1 if args.task_id is not None else SUITE_TASK_COUNTS[args.suite]

    if not manifest_path.is_file():
        manifest_payload = {
            "suite": args.suite,
            "task_id": args.task_id,
            "trials_per_task": args.trials,
            "seed": args.seed,
            "replan_steps": replan_steps,
            "shard_trials": effective_shard_trials,
            "pipeline_identity": metadata.get("pipeline"),
        }
        if benchmark == "libero_plus":
            manifest_payload.update({
                "benchmark": "libero_plus",
                "prompt_mode": prompt_mode,
                "perturbations": normalized_perts if args.task_id is None else None,
                "sample_per_category": sample_per_category,
            })
        manifest_path.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")

    shard_path_fn = lambda s: shards_dir / f"{s['shard_id']}.json"
    video_dir_fn = lambda s: shards_dir / f"{s['shard_id']}_videos"
    videos_out_dir_fn = lambda _s: output / "videos"

    shard_reports, resumed_ids, pending_shards = _load_resumed_and_pending_shards(
        shards, shard_path_fn, args.seed, args.resume, benchmark=benchmark, prompt_mode=prompt_mode, replan_steps=replan_steps
    )
    effective_workers = min(args.workers, len(pending_shards)) if pending_shards else 0
    report = {
        "status": "FAIL",
        "host": args.host,
        "port": args.port,
        "server_metadata": metadata,
        "suite": args.suite,
        "task_id": args.task_id,
        "trials_per_task": args.trials,
        "seed": args.seed,
        "replan_steps": replan_steps,
        "render_backend": args.render_backend,
        "workers": effective_workers if effective_workers > 0 else args.workers,
        "no_videos": args.no_videos,
        "resume": args.resume,
        "output_dir": str(output) if args.output_dir is not None else None,
    }
    if benchmark == "libero_plus":
        report.update({
            "benchmark": "libero_plus",
            "prompt_mode": prompt_mode,
            "perturbations": normalized_perts if args.task_id is None else None,
            "sample_per_category": sample_per_category,
        })

    executed_ids = []
    try:
        worker_errors = _execute_shard_pool(
            args,
            workers_dir,
            pending_shards,
            shard_reports,
            executed_ids,
            shard_path_fn,
            video_dir_fn,
            videos_out_dir_fn,
        )
        task_results, all_rpc_samples, failed_shards, stage_totals, shards_summary = _aggregate_shards(
            shards, shard_reports, len(resumed_ids), len(executed_ids), effective_shard_trials
        )

        raw_elapsed = time.monotonic() - started
        elapsed = round(raw_elapsed, 3)
        report["tasks"] = task_results
        if benchmark == "libero_plus":
            ordered_reports = [shard_reports[s["global_shard_id"]] for s in shards if s["global_shard_id"] in shard_reports]
            report["perturbation_results"] = summarize_by_perturbation(ordered_reports)
        report["elapsed_seconds"] = elapsed
        report["rpc_timing"] = summarize_rpc_samples(all_rpc_samples)
        if stage_totals:
            report["stage_timing"] = stage_totals
        report["shards_summary"] = shards_summary
        prompt_truncations = _count_prompt_truncations(shards, shard_reports)
        report["prompt_truncations"] = prompt_truncations
        if prompt_truncations > 0:
            logging.warning(
                "Observed %d prompt truncation(s) across %s; consider increasing --fast-max-token-len.",
                prompt_truncations,
                args.suite,
            )

        if worker_errors or failed_shards:
            detail = worker_errors[0] if worker_errors else f"Failed shards: {failed_shards}"
            raise RuntimeError(f"Pooled LIBERO evaluation failed: {detail}")

        total_episodes = sum(item["episodes_completed"] for item in task_results)
        total_succeeded = sum(item["episodes_succeeded"] for item in task_results)
        expected_total = expected_task_count * args.trials
        if total_episodes != expected_total:
            raise RuntimeError(f"Expected {expected_total} completed episodes, got {total_episodes}")
        episodes_per_min = round(total_episodes / (raw_elapsed / 60.0), 3) if raw_elapsed > 0 else None
        report.update(
            status="PASS",
            episodes_completed=total_episodes,
            episodes_succeeded=total_succeeded,
            task_success_rate=total_succeeded / total_episodes,
            episodes_per_min=episodes_per_min,
            scope="Pooled shard evaluation completed; PASS describes execution, not policy quality",
        )
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        emit_report(report, output / "result.json" if args.output_dir is not None else None)


def run_multi_suite_evaluation(args, output):
    logging.basicConfig(level=logging.INFO, force=True)
    metadata = read_server_metadata(args.host, args.port)
    started = time.monotonic()

    suites = list(args.suites)
    effective_schedule = args.schedule or "lpt"
    benchmark = getattr(args, "benchmark", "libero") or "libero"
    prompt_mode = getattr(args, "prompt_mode", "raw") or "raw"
    replan_steps = int(getattr(args, "replan_steps", 5))
    sample_per_category = getattr(args, "sample_per_category", None)
    _check_server_preflight_warnings(
        metadata,
        benchmark=benchmark,
        prompt_mode=prompt_mode,
        render_backend=args.render_backend,
        workers=args.workers,
    )
    selected_tasks = None
    normalized_perts = None
    if benchmark == "libero_plus":
        selected_tasks, normalized_perts = _resolve_libero_plus_selection(args, suites)

    workers_dir = output / "workers"
    workers_dir.mkdir(parents=True, exist_ok=True)
    for suite in suites:
        (output / suite / "shards").mkdir(parents=True, exist_ok=True)

    manifest_path = output / "shards_manifest.json"
    requested_shard_trials = args.shard_trials
    if args.resume and manifest_path.is_file():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        requested_shard_trials = _validate_resume_manifest(
            existing_manifest,
            (
                ("suites", suites),
                ("trials_per_task", args.trials),
                ("seed", args.seed),
                ("schedule", effective_schedule),
            ),
            metadata.get("pipeline"),
            requested_shard_trials,
            benchmark=benchmark,
            prompt_mode=prompt_mode,
            normalized_perts=normalized_perts,
            sample_per_category=sample_per_category,
            replan_steps=replan_steps,
        )

    if benchmark == "libero_plus":
        shards, effective_shard_trials = build_multi_suite_shards(
            suites,
            args.trials,
            args.workers,
            requested_shard_trials,
            schedule=effective_schedule,
            selected_tasks_by_suite=selected_tasks,
            benchmark="libero_plus",
        )
    else:
        shards, effective_shard_trials = build_multi_suite_shards(
            suites, args.trials, args.workers, requested_shard_trials, schedule=effective_schedule
        )
    if not manifest_path.is_file():
        manifest_payload = {
            "suites": suites,
            "trials_per_task": args.trials,
            "seed": args.seed,
            "replan_steps": replan_steps,
            "schedule": effective_schedule,
            "shard_trials": effective_shard_trials,
            "pipeline_identity": metadata.get("pipeline"),
        }
        if benchmark == "libero_plus":
            manifest_payload.update({
                "benchmark": "libero_plus",
                "prompt_mode": prompt_mode,
                "perturbations": normalized_perts,
                "sample_per_category": sample_per_category,
            })
        manifest_path.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")

    shard_path_fn = lambda s: output / s["suite"] / "shards" / f"{s['shard_id']}.json"
    video_dir_fn = lambda s: output / s["suite"] / "shards" / f"{s['shard_id']}_videos"
    videos_out_dir_fn = lambda s: output / s["suite"] / "videos"

    shard_reports, resumed_keys, pending_shards = _load_resumed_and_pending_shards(
        shards, shard_path_fn, args.seed, args.resume, benchmark=benchmark, prompt_mode=prompt_mode, replan_steps=replan_steps
    )
    resumed_set = set(resumed_keys)
    effective_workers = min(args.workers, len(pending_shards)) if pending_shards else 0

    root_report = {
        "status": "FAIL",
        "host": args.host,
        "port": args.port,
        "server_metadata": metadata,
        "suites": suites,
        "schedule": effective_schedule,
        "trials_per_task": args.trials,
        "seed": args.seed,
        "replan_steps": replan_steps,
        "render_backend": args.render_backend,
        "workers": effective_workers if effective_workers > 0 else args.workers,
        "no_videos": args.no_videos,
        "resume": args.resume,
        "output_dir": str(output) if args.output_dir is not None else None,
    }
    if benchmark == "libero_plus":
        root_report.update({
            "benchmark": "libero_plus",
            "prompt_mode": prompt_mode,
            "perturbations": normalized_perts,
            "sample_per_category": sample_per_category,
        })

    executed_keys = []
    shard_spans = {}
    suite_reports_to_save = {}
    try:
        worker_errors = _execute_shard_pool(
            args,
            workers_dir,
            pending_shards,
            shard_reports,
            executed_keys,
            shard_path_fn,
            video_dir_fn,
            videos_out_dir_fn,
            shard_spans=shard_spans,
        )
        executed_set = set(executed_keys)
        raw_elapsed = time.monotonic() - started
        pool_elapsed = round(raw_elapsed, 3)

        all_rpc_samples = []
        all_failed_shards = []
        total_stage_totals = {}
        suite_results = {}
        total_episodes = 0
        total_succeeded = 0

        for suite in suites:
            suite_shards = [item for item in shards if item["suite"] == suite]
            suite_resumed = sum(1 for item in suite_shards if item["global_shard_id"] in resumed_set)
            suite_executed = sum(1 for item in suite_shards if item["global_shard_id"] in executed_set)
            (
                task_results,
                suite_rpc_samples,
                suite_failed,
                suite_stages,
                suite_shards_summary,
            ) = _aggregate_shards(
                suite_shards, shard_reports, suite_resumed, suite_executed, effective_shard_trials
            )
            spans = [shard_spans[item["global_shard_id"]] for item in suite_shards if item["global_shard_id"] in shard_spans]
            suite_span_raw = (max(end for _, end in spans) - min(start for start, _ in spans)) if spans else 0.0
            suite_elapsed = round(suite_span_raw, 3)
            suite_completed = sum(item["episodes_completed"] for item in task_results)
            suite_succeeded = sum(item["episodes_succeeded"] for item in task_results)
            suite_expected = (
                len(selected_tasks[suite]) if benchmark == "libero_plus" else SUITE_TASK_COUNTS[suite]
            ) * args.trials
            suite_ok = not suite_failed and suite_completed == suite_expected
            suite_rpc_timing = summarize_rpc_samples(suite_rpc_samples)
            suite_epm = round(suite_completed / (suite_span_raw / 60.0), 3) if suite_span_raw > 0 else None

            suite_report = {
                "status": "PASS" if suite_ok else "FAIL",
                "host": args.host,
                "port": args.port,
                "server_metadata": metadata,
                "suite": suite,
                "task_id": None,
                "trials_per_task": args.trials,
                "seed": args.seed,
                "replan_steps": replan_steps,
                "render_backend": args.render_backend,
                "workers": root_report["workers"],
                "no_videos": args.no_videos,
                "resume": args.resume,
                "schedule": effective_schedule,
                "output_dir": str(output / suite) if args.output_dir is not None else None,
                "tasks": task_results,
                "elapsed_seconds": suite_elapsed,
                "shared_pool_elapsed_seconds": pool_elapsed,
                "rpc_timing": suite_rpc_timing,
                "shards_summary": suite_shards_summary,
                "prompt_truncations": _count_prompt_truncations(suite_shards, shard_reports),
                "episodes_completed": suite_completed,
                "episodes_succeeded": suite_succeeded,
                "task_success_rate": (suite_succeeded / suite_completed) if suite_completed > 0 else None,
                "episodes_per_min": suite_epm,
            }
            if benchmark == "libero_plus":
                suite_ordered_reports = [
                    shard_reports[s["global_shard_id"]]
                    for s in suite_shards
                    if s["global_shard_id"] in shard_reports
                ]
                suite_report["benchmark"] = "libero_plus"
                suite_report["prompt_mode"] = prompt_mode
                suite_report["perturbation_results"] = summarize_by_perturbation(suite_ordered_reports)
            if suite_stages:
                suite_report["stage_timing"] = suite_stages
                for stage_key, stage_val in suite_stages.items():
                    total_stage_totals[stage_key] = round(total_stage_totals.get(stage_key, 0.0) + float(stage_val), 3)
            suite_reports_to_save[suite] = suite_report

            all_rpc_samples.extend(suite_rpc_samples)
            all_failed_shards.extend(suite_failed)
            total_episodes += suite_completed
            total_succeeded += suite_succeeded

            suite_summary_entry = {
                "status": suite_report["status"],
                "episodes_completed": suite_completed,
                "episodes_succeeded": suite_succeeded,
                "task_success_rate": suite_report["task_success_rate"],
                "elapsed_seconds": suite_elapsed,
                "episodes_per_min": suite_epm,
                "rpc_timing": suite_rpc_timing,
            }
            if suite_stages:
                suite_summary_entry["stage_timing"] = suite_stages
            suite_results[suite] = suite_summary_entry

        root_report["suite_results"] = suite_results
        if benchmark == "libero_plus":
            ordered_reports = [
                shard_reports[s["global_shard_id"]] for s in shards if s["global_shard_id"] in shard_reports
            ]
            root_report["perturbation_results"] = summarize_by_perturbation(ordered_reports)
        root_report["elapsed_seconds"] = pool_elapsed
        root_report["rpc_timing"] = summarize_rpc_samples(all_rpc_samples)
        if total_stage_totals:
            root_report["stage_timing"] = total_stage_totals
        root_report["shards_summary"] = {
            "total": len(shards),
            "resumed": len(resumed_keys),
            "executed": len(executed_keys),
            "failed": len(all_failed_shards),
            "shard_trials": effective_shard_trials,
        }
        root_prompt_truncations = _count_prompt_truncations(shards, shard_reports)
        root_report["prompt_truncations"] = root_prompt_truncations
        if root_prompt_truncations > 0:
            logging.warning(
                "Observed %d prompt truncation(s) across %s; consider increasing --fast-max-token-len.",
                root_prompt_truncations,
                ",".join(suites),
            )

        if worker_errors or all_failed_shards:
            detail = worker_errors[0] if worker_errors else f"Failed shards: {all_failed_shards}"
            raise RuntimeError(f"Multi-suite pooled LIBERO evaluation failed: {detail}")

        expected_total = (
            sum(len(selected_tasks[suite]) for suite in suites)
            if benchmark == "libero_plus"
            else sum(SUITE_TASK_COUNTS[suite] for suite in suites)
        ) * args.trials
        if total_episodes != expected_total:
            raise RuntimeError(f"Expected {expected_total} completed episodes, got {total_episodes}")
        episodes_per_min = round(total_episodes / (raw_elapsed / 60.0), 3) if raw_elapsed > 0 else None
        root_report.update(
            status="PASS",
            episodes_completed=total_episodes,
            episodes_succeeded=total_succeeded,
            task_success_rate=total_succeeded / total_episodes,
            episodes_per_min=episodes_per_min,
            scope="Multi-suite pooled shard evaluation completed; PASS describes execution, not policy quality",
        )
    except BaseException as error:
        root_report["error"] = f"{type(error).__name__}: {error}"
        for suite_report in suite_reports_to_save.values():
            if suite_report.get("status") != "PASS":
                suite_report["error"] = root_report["error"]
        raise
    finally:
        if args.output_dir is not None:
            for suite, suite_report in suite_reports_to_save.items():
                _atomic_write_json(output / suite / "result.json", suite_report)
        emit_report(root_report, output / "result.json" if args.output_dir is not None else None)


def run_evaluation(args, output):
    benchmark = getattr(args, "benchmark", "libero") or "libero"
    prompt_mode = getattr(args, "prompt_mode", "raw") or "raw"
    replan_steps = int(getattr(args, "replan_steps", 5))
    sample_per_category = getattr(args, "sample_per_category", None)
    selected_specs = None
    normalized_perts = None
    if benchmark == "libero_plus":
        selected_tasks, normalized_perts = _resolve_libero_plus_selection(args, [args.suite])
        selected_specs = selected_tasks[args.suite]
        prepare_simulation(args.render_backend, benchmark="libero_plus")
        expected_episodes = len(selected_specs) * args.trials
    else:
        prepare_simulation(args.render_backend)
        expected_episodes = (1 if args.task_id is not None else SUITE_TASK_COUNTS[args.suite]) * args.trials

    logging.basicConfig(level=logging.INFO, force=True)
    metadata = read_server_metadata(args.host, args.port)
    _check_server_preflight_warnings(
        metadata,
        benchmark=benchmark,
        prompt_mode=prompt_mode,
        render_backend=args.render_backend,
        workers=1,
    )
    capture = EvaluationLog()
    logging.getLogger().addHandler(capture)
    started = time.monotonic()
    truncations = {"count": 0}
    report = {
        "status": "FAIL",
        "host": args.host,
        "port": args.port,
        "server_metadata": metadata,
        "suite": args.suite,
        "task_id": args.task_id,
        "trials_per_task": args.trials,
        "seed": args.seed,
        "replan_steps": replan_steps,
        "render_backend": args.render_backend,
        "workers": 1,
        "no_videos": args.no_videos,
        "prompt_truncations": 0,
        "output_dir": str(output) if args.output_dir is not None else None,
    }
    if benchmark == "libero_plus":
        report.update({
            "benchmark": "libero_plus",
            "prompt_mode": prompt_mode,
            "perturbations": normalized_perts if args.task_id is None else None,
            "sample_per_category": sample_per_category,
            "selected_tasks": len(selected_specs),
        })
    try:
        path = WORKSPACE / "openpi/examples/libero/main.py"
        spec = importlib.util.spec_from_file_location("_pipeline_libero_evaluator", path)
        official = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = official
        spec.loader.exec_module(official)
        eval_args = official.Args(
            host=args.host,
            port=args.port,
            replan_steps=replan_steps,
            task_suite_name=args.suite,
            num_trials_per_task=args.trials,
            seed=args.seed,
            video_out_path=str(output / "videos"),
        )
        rpc_samples = []
        with contextlib.ExitStack() as stack:
            if benchmark == "libero_plus":
                install_numba_noise_kernels()
                real_get_benchmark_dict = official.benchmark.get_benchmark_dict
                selected_task_ids = [int(item["task_id"]) for item in selected_specs]

                def selected_benchmark_dict():
                    original = real_get_benchmark_dict()
                    factory = original[args.suite]
                    return {**original, args.suite: lambda: _SelectedTasksSuite(factory(), selected_task_ids)}

                stack.enter_context(patch.object(official.benchmark, "get_benchmark_dict", selected_benchmark_dict))
                if hasattr(official, "OffScreenRenderEnv"):
                    real_offscreen_env = official.OffScreenRenderEnv

                    def compatible_offscreen_env(*env_args, **env_kwargs):
                        clean_args, clean_kwargs = patch_libero_plus_env_args(env_args, env_kwargs)
                        return real_offscreen_env(*clean_args, **clean_kwargs)

                    stack.enter_context(patch.object(official, "OffScreenRenderEnv", compatible_offscreen_env))
                if prompt_mode == "clean" and hasattr(official, "_get_libero_env"):
                    real_get_env = official._get_libero_env

                    def clean_prompt_get_env(*env_args, **env_kwargs):
                        env, desc = real_get_env(*env_args, **env_kwargs)
                        return env, extract_clean_prompt(env, desc)

                    stack.enter_context(patch.object(official, "_get_libero_env", clean_prompt_get_env))
            elif args.task_id is not None:
                real_get_benchmark_dict = official.benchmark.get_benchmark_dict

                def filtered_benchmark_dict():
                    original = real_get_benchmark_dict()
                    factory = original[args.suite]
                    return {**original, args.suite: lambda: _SingleTaskSuite(factory(), args.task_id)}

                stack.enter_context(patch.object(official.benchmark, "get_benchmark_dict", filtered_benchmark_dict))
            if args.no_videos and hasattr(official, "imageio"):
                stack.enter_context(patch.object(official.imageio, "mimwrite", lambda *a, **kw: None))
            elif benchmark == "libero_plus" and hasattr(official, "imageio") and hasattr(official.imageio, "mimwrite"):
                real_mimwrite = official.imageio.mimwrite

                def bounded_mimwrite(uri, *m_args, **m_kwargs):
                    return real_mimwrite(clamp_video_path(uri), *m_args, **m_kwargs)

                stack.enter_context(patch.object(official.imageio, "mimwrite", bounded_mimwrite))
            if (hasattr(official, "_websocket_client_policy")
                    and hasattr(official._websocket_client_policy, "WebsocketClientPolicy")):
                real_client_cls = official._websocket_client_policy.WebsocketClientPolicy

                def timed_client_factory(*client_args, **client_kwargs):
                    inner = real_client_cls(*client_args, **client_kwargs)

                    class _TimedClient:
                        def infer(self, obs):
                            infer_started = time.perf_counter()
                            response = inner.infer(obs)
                            client_rtt_ms = (time.perf_counter() - infer_started) * 1000.0
                            _validate_finite_actions(response)
                            if _extract_prompt_truncated(response):
                                truncations["count"] += 1
                            rpc_samples.append(make_rpc_sample(client_rtt_ms, response))
                            return response

                        def __getattr__(self, name):
                            return getattr(inner, name)

                    return _TimedClient()

                stack.enter_context(
                    patch.object(official._websocket_client_policy, "WebsocketClientPolicy", timed_client_factory)
                )
            official.eval_libero(eval_args)
        report["rpc_timing"] = summarize_rpc_samples(rpc_samples)
        if os.environ.get("OPENPI_RECORD_RPC_SAMPLES") == "1" and rpc_samples:
            (output / "rpc_samples.json").write_text(json.dumps(rpc_samples), encoding="utf-8")
        if capture.errors:
            raise RuntimeError("Official evaluator logged runtime errors; these are not task failures")
        if capture.total_episodes != expected_episodes or capture.success_rate is None:
            raise RuntimeError("Official evaluator did not report the expected completed episodes")
        episodes_succeeded = (
            capture.total_successes
            if capture.total_successes is not None
            else round(capture.success_rate * capture.total_episodes)
        )
        raw_elapsed = time.monotonic() - started
        elapsed = round(raw_elapsed, 3)
        episodes_per_min = round(capture.total_episodes / (raw_elapsed / 60.0), 3) if raw_elapsed > 0 else None
        report.update(
            status="PASS",
            episodes_completed=capture.total_episodes,
            episodes_succeeded=episodes_succeeded,
            task_success_rate=capture.success_rate,
            elapsed_seconds=elapsed,
            episodes_per_min=episodes_per_min,
            scope="Evaluation completed; PASS describes execution, not policy quality",
        )
    except (Exception, FatalNonFiniteActionError) as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        logging.getLogger().removeHandler(capture)
        report["runtime_errors"] = capture.errors
        report["prompt_truncations"] = truncations["count"]
        if truncations["count"] > 0:
            logging.warning(
                "Observed %d prompt truncation(s) during evaluation; consider increasing --fast-max-token-len.",
                truncations["count"],
            )
        emit_report(report, output / "result.json" if args.output_dir is not None else None)


if __name__ == "__main__":
    main()
