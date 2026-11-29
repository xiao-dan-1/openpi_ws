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
from pipeline.eval.runtime import add_runtime_arguments, dispatch_simulation
from pipeline.inference.policy_rpc import read_server_metadata

SUITE_TASK_COUNTS = {
    "libero_spatial": 10,
    "libero_object": 10,
    "libero_goal": 10,
    "libero_10": 10,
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


def prepare_simulation(backend):
    if sys.version_info[:2] != (3, 8):
        raise RuntimeError("LIBERO simulation requires Python 3.8")
    if backend == "osmesa":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["MUJOCO_GL"] = backend
    os.environ["PYOPENGL_PLATFORM"] = backend
    os.environ["PYNPUT_BACKEND"] = "dummy"
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("LP_NUM_THREADS", "4")
    root = WORKSPACE / "openpi/third_party/libero/libero/libero"
    required_paths = {
        "benchmark_root": root,
        "bddl_files": root / "bddl_files",
        "init_states": root / "init_files",
        "assets": root / "assets",
    }
    for key, path in required_paths.items():
        if not path.is_dir():
            raise FileNotFoundError(f"Missing LIBERO {key}: {path}")
    temporary = tempfile.TemporaryDirectory(prefix="openpi-libero-runtime-")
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
        str(WORKSPACE / "openpi/third_party/libero"),
    ):
        if extra_path not in sys.path:
            sys.path.insert(0, extra_path)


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


def _forward_args(args):
    forwarded = [
        "--host", args.host,
        "--port", str(args.port),
        "--suite", args.suite,
        "--trials", str(args.trials),
        "--seed", str(args.seed),
    ]
    if args.task_id is not None:
        forwarded += ["--task-id", str(args.task_id)]
    if args.workers > 1:
        forwarded += ["--workers", str(args.workers)]
    if args.shard_trials is not None:
        forwarded += ["--shard-trials", str(args.shard_trials)]
    if args.resume:
        forwarded.append("--resume")
    if args.no_videos:
        forwarded.append("--no-videos")
    if args.shard_timeout_s != 1800.0:
        forwarded += ["--shard-timeout-s", str(args.shard_timeout_s)]
    return forwarded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Policy server host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Policy server port (default: 8000)")
    parser.add_argument("--suite", choices=["libero_spatial", "libero_object", "libero_goal", "libero_10"],
                        default="libero_spatial")
    parser.add_argument("--trials", type=int, default=50,
                        help="Rollouts per task using the first N official initial states (default: %(default)s)")
    parser.add_argument("--task-id", type=int, default=None,
                        help="Optional single task index within the suite (default: evaluate all 10 tasks)")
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
    parser.add_argument("--seed", type=int, default=7)
    add_runtime_arguments(parser)
    parser.add_argument("--output-dir", type=Path,
                        help="Optionally keep evaluation videos and report; otherwise use temporary files")
    args = parser.parse_args()
    if not 1 <= args.trials <= 50 or not 1 <= args.port <= 65535 or (args.task_id is not None and args.task_id < 0):
        parser.error("trials must be 1..50; port 1..65535; task-id >= 0")
    if args.task_id is not None and args.task_id >= SUITE_TASK_COUNTS[args.suite]:
        parser.error(f"task-id must be < {SUITE_TASK_COUNTS[args.suite]} for {args.suite}")
    if args.workers < 1:
        parser.error("workers must be >= 1")
    if args.shard_trials is not None and args.shard_trials < 1:
        parser.error("shard-trials must be >= 1")
    if args.shard_timeout_s <= 0:
        parser.error("shard-timeout-s must be > 0")
    if args.resume and args.output_dir is None:
        parser.error("--resume requires --output-dir")
    if dispatch_simulation(parser, args, module="pipeline.eval.eval_libero", workspace=WORKSPACE,
                           docker_args=_forward_args(args), host=args.host, allow_existing_output=args.resume):
        return
    with artifact_directory(args.output_dir, exist_ok=args.resume) as output:
        if args.workers > 1 or args.resume:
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


def build_shards(suite, task_id, trials, workers, shard_trials=None):
    """Build deterministic (task_id, trial_indices) work shards."""
    task_ids = [task_id] if task_id is not None else list(range(SUITE_TASK_COUNTS[suite]))
    step = _resolve_shard_trials(task_id, len(task_ids), trials, workers, shard_trials)
    shards = []
    for tid in task_ids:
        for start in range(0, trials, step):
            indices = list(range(start, min(start + step, trials)))
            shard_id = f"task_{tid:02d}_trials_{indices[0]:02d}_{indices[-1]:02d}"
            shards.append({
                "shard_id": shard_id,
                "suite": suite,
                "task_id": tid,
                "trial_indices": indices,
            })
    return shards, step


def _is_valid_resumed_shard(data, shard, suite, seed):
    if not isinstance(data, dict):
        return False
    expected_len = len(shard["trial_indices"])
    return (
        data.get("status") == "PASS"
        and data.get("shard_id") == shard["shard_id"]
        and data.get("suite") == suite
        and data.get("seed") == seed
        and data.get("task_id") == shard["task_id"]
        and data.get("trial_indices") == shard["trial_indices"]
        and data.get("episodes_completed") == expected_len
    )


def run_pooled_evaluation(args, output):
    logging.basicConfig(level=logging.INFO, force=True)
    metadata = read_server_metadata(args.host, args.port)
    started = time.monotonic()

    shards_dir = output / "shards"
    workers_dir = output / "workers"
    shards_dir.mkdir(parents=True, exist_ok=True)
    workers_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output / "shards_manifest.json"
    requested_shard_trials = args.shard_trials
    if args.resume and manifest_path.is_file():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key, value in (
            ("suite", args.suite),
            ("task_id", args.task_id),
            ("trials_per_task", args.trials),
            ("seed", args.seed),
        ):
            if existing_manifest.get(key) != value:
                raise ValueError(f"Resume configuration differs for {key}: {existing_manifest.get(key)} != {value}")
        recorded_pipeline = existing_manifest.get("pipeline_identity")
        current_pipeline = metadata.get("pipeline")
        if (recorded_pipeline is not None or current_pipeline is not None) and recorded_pipeline != current_pipeline:
            raise ValueError("Resume server metadata differs from original evaluation")
        recorded_shard_trials = existing_manifest.get("shard_trials")
        if requested_shard_trials is None and isinstance(recorded_shard_trials, int):
            requested_shard_trials = recorded_shard_trials
        elif requested_shard_trials is not None and recorded_shard_trials != requested_shard_trials:
            raise ValueError(
                f"Resume shard-trials differs: {recorded_shard_trials} != {requested_shard_trials}"
            )

    shards, effective_shard_trials = build_shards(
        args.suite, args.task_id, args.trials, args.workers, requested_shard_trials
    )
    if not manifest_path.is_file():
        manifest_payload = {
            "suite": args.suite,
            "task_id": args.task_id,
            "trials_per_task": args.trials,
            "seed": args.seed,
            "shard_trials": effective_shard_trials,
            "pipeline_identity": metadata.get("pipeline"),
        }
        manifest_path.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")

    shard_reports = {}
    resumed_ids = []
    pending_shards = []
    for shard in shards:
        shard_path = shards_dir / f"{shard['shard_id']}.json"
        if args.resume and shard_path.is_file():
            try:
                existing = json.loads(shard_path.read_text(encoding="utf-8"))
            except ValueError:
                existing = None
            if _is_valid_resumed_shard(existing, shard, args.suite, args.seed):
                shard_reports[shard["shard_id"]] = existing
                resumed_ids.append(shard["shard_id"])
                continue
        pending_shards.append(shard)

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
        "render_backend": args.render_backend,
        "workers": effective_workers if effective_workers > 0 else args.workers,
        "no_videos": args.no_videos,
        "resume": args.resume,
        "output_dir": str(output) if args.output_dir is not None else None,
    }

    child_env = os.environ.copy()
    child_env["OMP_NUM_THREADS"] = "1"
    child_env["LP_NUM_THREADS"] = "1"
    child_env["OPENBLAS_NUM_THREADS"] = "1"
    child_env["MKL_NUM_THREADS"] = "1"
    child_env["NUMEXPR_NUM_THREADS"] = "1"
    child_env["TORCH_NUM_THREADS"] = "1"
    if args.render_backend == "osmesa":
        child_env["CUDA_VISIBLE_DEVICES"] = ""

    active_lock = threading.Lock()
    active_procs = {}
    results_lock = threading.Lock()
    stop_event = threading.Event()
    executed_ids = []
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
                shard_path = shards_dir / f"{shard_id}.json"
                video_dir = shards_dir / f"{shard_id}_videos"
                task_payload = {
                    "shard_id": shard_id,
                    "suite": shard["suite"],
                    "task_id": shard["task_id"],
                    "trial_indices": shard["trial_indices"],
                    "seed": args.seed,
                    "no_videos": args.no_videos,
                    "video_dir": str(video_dir),
                    "shard_result_path": str(shard_path),
                }
                proc.stdin.write(json.dumps(task_payload) + "\n")
                proc.stdin.flush()
                shard_timeout_s = getattr(args, "shard_timeout_s", 1800.0)
                timed_out, ack_line = _readline_with_timeout(proc.stdout, shard_timeout_s)
                if timed_out:
                    _terminate_processes([proc])
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:] if log_path.is_file() else ""
                    with results_lock:
                        worker_errors.append(
                            f"Worker {worker_index} timed out after {shard_timeout_s}s on {shard_id}: {tail}"
                        )
                    stop_event.set()
                    break
                if not ack_line:
                    returncode = proc.poll()
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:] if log_path.is_file() else ""
                    with results_lock:
                        worker_errors.append(
                            f"Worker {worker_index} exited unexpectedly (code={returncode}) on {shard_id}: {tail}"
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
                        "task_id": shard["task_id"],
                        "trial_indices": shard["trial_indices"],
                        "episodes_completed": ack.get("episodes_completed", 0),
                        "episodes_succeeded": ack.get("episodes_succeeded", 0),
                        "elapsed_seconds": ack.get("elapsed_seconds", 0.0),
                        "rpc_samples": [],
                        "error": ack.get("error") or "Missing shard result JSON",
                    }
                with results_lock:
                    shard_reports[shard_id] = shard_data
                    executed_ids.append(shard_id)
                if args.output_dir is not None and not args.no_videos and video_dir.is_dir():
                    dst_videos = output / "videos"
                    dst_videos.mkdir(parents=True, exist_ok=True)
                    for mp4 in video_dir.glob("*.mp4"):
                        shutil.move(str(mp4), str(dst_videos / f"{shard_id}_{mp4.name}"))
                    shutil.rmtree(str(video_dir), ignore_errors=True)
                logging.info(
                    "Shard %s (%d/%d pending) finished: status=%s, eps=%s, elapsed=%.1fs",
                    shard_id, len(executed_ids), len(pending_shards),
                    shard_data.get("status"), shard_data.get("episodes_completed"),
                    shard_data.get("elapsed_seconds", 0.0),
                )
                if shard_data.get("status") != "PASS":
                    with results_lock:
                        worker_errors.append(f"Shard {shard_id} failed: {shard_data.get('error')}")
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
        if effective_workers > 0:
            with concurrent.futures.ThreadPoolExecutor(max_workers=effective_workers) as executor:
                futures = [executor.submit(run_worker, idx) for idx in range(effective_workers)]
                for future in futures:
                    future.result()

        task_buckets = {}
        all_rpc_samples = []
        failed_shards = []
        stage_totals = {}
        for shard in shards:
            shard_id = shard["shard_id"]
            data = shard_reports.get(shard_id)
            tid = shard["task_id"]
            bucket = task_buckets.setdefault(tid, {
                "task_id": tid,
                "episodes_completed": 0,
                "episodes_succeeded": 0,
                "elapsed_seconds": 0.0,
                "rpc_samples": [],
                "status": "PASS",
                "errors": [],
            })
            if data is None or data.get("status") != "PASS":
                bucket["status"] = "FAIL"
                failed_shards.append(shard_id)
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
            if bucket["errors"]:
                entry["error"] = "; ".join(bucket["errors"])
            task_results.append(entry)

        raw_elapsed = time.monotonic() - started
        elapsed = round(raw_elapsed, 3)
        report["tasks"] = task_results
        report["elapsed_seconds"] = elapsed
        report["rpc_timing"] = summarize_rpc_samples(all_rpc_samples)
        if stage_totals:
            report["stage_timing"] = stage_totals
        report["shards_summary"] = {
            "total": len(shards),
            "resumed": len(resumed_ids),
            "executed": len(executed_ids),
            "failed": len(failed_shards),
            "shard_trials": effective_shard_trials,
        }

        if worker_errors or failed_shards:
            detail = worker_errors[0] if worker_errors else f"Failed shards: {failed_shards}"
            raise RuntimeError(f"Pooled LIBERO evaluation failed: {detail}")

        total_episodes = sum(item["episodes_completed"] for item in task_results)
        total_succeeded = sum(item["episodes_succeeded"] for item in task_results)
        expected_total = (1 if args.task_id is not None else SUITE_TASK_COUNTS[args.suite]) * args.trials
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
        with active_lock:
            remaining = list(active_procs.values())
        if remaining:
            _terminate_processes(remaining)
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        emit_report(report, output / "result.json" if args.output_dir is not None else None)


def run_evaluation(args, output):
    prepare_simulation(args.render_backend)
    logging.basicConfig(level=logging.INFO, force=True)
    metadata = read_server_metadata(args.host, args.port)
    capture = EvaluationLog()
    logging.getLogger().addHandler(capture)
    started = time.monotonic()
    expected_episodes = (1 if args.task_id is not None else 10) * args.trials
    report = {
        "status": "FAIL",
        "host": args.host,
        "port": args.port,
        "server_metadata": metadata,
        "suite": args.suite,
        "task_id": args.task_id,
        "trials_per_task": args.trials,
        "seed": args.seed,
        "render_backend": args.render_backend,
        "workers": 1,
        "no_videos": args.no_videos,
        "output_dir": str(output) if args.output_dir is not None else None,
    }
    try:
        path = WORKSPACE / "openpi/examples/libero/main.py"
        spec = importlib.util.spec_from_file_location("_pipeline_libero_evaluator", path)
        official = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = official
        spec.loader.exec_module(official)
        eval_args = official.Args(
            host=args.host,
            port=args.port,
            task_suite_name=args.suite,
            num_trials_per_task=args.trials,
            seed=args.seed,
            video_out_path=str(output / "videos"),
        )
        rpc_samples = []
        with contextlib.ExitStack() as stack:
            if args.task_id is not None:
                real_get_benchmark_dict = official.benchmark.get_benchmark_dict

                def filtered_benchmark_dict():
                    original = real_get_benchmark_dict()
                    factory = original[args.suite]
                    return {**original, args.suite: lambda: _SingleTaskSuite(factory(), args.task_id)}

                stack.enter_context(patch.object(official.benchmark, "get_benchmark_dict", filtered_benchmark_dict))
            if args.no_videos and hasattr(official, "imageio"):
                stack.enter_context(patch.object(official.imageio, "mimwrite", lambda *a, **kw: None))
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
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        logging.getLogger().removeHandler(capture)
        report["runtime_errors"] = capture.errors
        emit_report(report, output / "result.json" if args.output_dir is not None else None)


if __name__ == "__main__":
    main()
