"""Persistent LIBERO simulation worker process for pooled trial-level evaluation."""
import argparse
import contextlib
import gc
import importlib.util
import inspect
import json
import logging
import math
import os
from pathlib import Path
import shutil
import sys
import time
from unittest.mock import patch

from pipeline.common.config import WORKSPACE
from pipeline.common.metrics import make_rpc_sample, summarize_rpc_samples
from pipeline.eval.libero_plus import (
    BENCHMARK_CHOICES,
    PROMPT_MODE_CHOICES,
    clamp_video_path,
    extract_clean_prompt,
    install_numba_noise_kernels,
    patch_libero_plus_env_args,
)
from pipeline.inference.policy_rpc import prepare_client


class FatalPolicyConnectionError(BaseException):
    """Raised when policy server reconnection fails, aborting the shard immediately."""


class FatalNonFiniteActionError(BaseException):
    """Raised when policy server returns empty or non-finite actions, aborting immediately."""


_MUJOCO_INSTABILITY_MARKERS = (
    "Nan, Inf or huge value in CTRL",
    "The simulation is unstable",
)


def _is_finite_nested(value):
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    if isinstance(value, (list, tuple)):
        if not value:
            return False
        return all(_is_finite_nested(item) for item in value)
    return True


def _validate_finite_actions(response):
    """Raise FatalNonFiniteActionError if a response carries empty or non-finite actions."""
    if not isinstance(response, dict) or "actions" not in response:
        return
    actions = response["actions"]
    if actions is None:
        raise FatalNonFiniteActionError("Policy server returned None actions")
    if hasattr(actions, "size") and hasattr(actions, "dtype"):
        import numpy as np

        arr = np.asarray(actions)
        if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
            raise FatalNonFiniteActionError("Policy server returned empty or non-finite actions")
        return
    if isinstance(actions, (list, tuple)):
        if not actions or not _is_finite_nested(actions):
            raise FatalNonFiniteActionError("Policy server returned empty or non-finite actions")
        return
    if isinstance(actions, (int, float)) and not isinstance(actions, bool):
        if not math.isfinite(float(actions)):
            raise FatalNonFiniteActionError("Policy server returned non-finite actions")


def _extract_prompt_truncated(response):
    """Return True if server_timing flags prompt truncation for this response."""
    if not isinstance(response, dict):
        return False
    timing = response.get("server_timing")
    return bool(isinstance(timing, dict) and timing.get("prompt_truncated", False))


def _scan_stderr_for_instability(log_path, start_offset=0):
    """Return the first matching MuJoCo instability warning line appended to log_path since start_offset."""
    if log_path is None:
        return None
    target = Path(log_path)
    if not target.is_file():
        return None
    try:
        sys.stderr.flush()
    except Exception:
        pass
    try:
        with open(str(target), "rb") as handle:
            if start_offset > 0:
                handle.seek(int(start_offset))
            chunk = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    for line in chunk.splitlines():
        for marker in _MUJOCO_INSTABILITY_MARKERS:
            if marker in line:
                return line.strip()
    return None


class _TrialSliceSuite:
    n_tasks = 1

    def __init__(self, suite, task_id, trial_indices):
        if not 0 <= task_id < suite.n_tasks:
            raise ValueError("task-id must be in 0..{}, got {}".format(suite.n_tasks - 1, task_id))
        self._suite = suite
        self._task_id = task_id
        self._trial_indices = list(trial_indices)

    def get_task(self, _index):
        return self._suite.get_task(self._task_id)

    def get_task_init_states(self, _index):
        all_states = self._suite.get_task_init_states(self._task_id)
        num_states = len(all_states)
        selected = []
        for index in self._trial_indices:
            if not 0 <= index < num_states:
                raise ValueError(
                    "trial index {} out of range for task_id={} (num_init_states={})".format(
                        index, self._task_id, num_states
                    )
                )
            selected.append(all_states[index])
        return selected

    def __getattr__(self, name):
        return getattr(self._suite, name)


def _is_transient_rpc_error(exc):
    if isinstance(exc, (OSError, EOFError, TimeoutError, ConnectionError)):
        return True
    module_name = getattr(type(exc), "__module__", "") or ""
    return module_name.startswith("websockets")


class _BoundedWebsocketClient:
    """Bounded-timeout sync WebSocket client that fails fast instead of looping in _wait_for_server."""

    def __init__(self, host, port, *, open_timeout=10.0, recv_timeout=60.0):
        from openpi_client import msgpack_numpy
        from websockets.sync.client import connect

        if str(host).startswith("ws"):
            uri = str(host)
        else:
            uri = "ws://{}".format(host)
        if port is not None:
            uri = "{}:{}".format(uri, port)
        kwargs = {
            "compression": None,
            "max_size": None,
            "open_timeout": float(open_timeout),
        }
        if "proxy" in inspect.signature(connect).parameters:
            kwargs["proxy"] = None
        self._recv_timeout = float(recv_timeout)
        self._packer = msgpack_numpy.Packer()
        self._unpackb = msgpack_numpy.unpackb
        self._ws = connect(uri, **kwargs)
        try:
            self._server_metadata = self._unpackb(self._ws.recv(timeout=float(open_timeout)))
        except Exception:
            self.close()
            raise
        self.last_pack_s = 0.0

    def get_server_metadata(self):
        return self._server_metadata

    def infer(self, obs):
        pack_started = time.perf_counter()
        data = self._packer.pack(obs)
        self.last_pack_s = time.perf_counter() - pack_started
        self._ws.send(data)
        response = self._ws.recv(timeout=self._recv_timeout)
        if isinstance(response, str):
            raise RuntimeError("Error in inference server:\n{}".format(response))
        return self._unpackb(response)

    def close(self):
        ws = self._ws
        self._ws = None
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass


def _should_use_bounded_ws(client_cls):
    if client_cls is None:
        return True
    return (
        getattr(client_cls, "__name__", "") == "WebsocketClientPolicy"
        and getattr(client_cls, "__module__", "") == "openpi_client.websocket_client_policy"
    )


class _ReconnectingTimedClient:
    """Persistent WebSocket client with bounded connect/recv timeouts and reconnect on transient drops."""

    def __init__(
        self,
        client_cls,
        host,
        port,
        *,
        max_retries=3,
        retry_backoff_base=0.5,
        open_timeout=10.0,
        recv_timeout=60.0,
    ):
        self._client_cls = client_cls
        self._host = host
        self._port = port
        self._max_retries = int(max_retries)
        self._retry_backoff_base = float(retry_backoff_base)
        self._open_timeout = float(open_timeout)
        self._recv_timeout = float(recv_timeout)
        self._client = None
        self.rpc_samples = []
        self.client_pack_s = 0.0
        self.rpc_wait_s = 0.0
        self.prompt_truncations = 0

    def _ensure_connected(self):
        if self._client is None:
            if _should_use_bounded_ws(self._client_cls):
                self._client = _BoundedWebsocketClient(
                    self._host,
                    self._port,
                    open_timeout=self._open_timeout,
                    recv_timeout=self._recv_timeout,
                )
            else:
                self._client = self._client_cls(self._host, self._port)
        return self._client

    def close(self):
        client = self._client
        self._client = None
        if client is None:
            return
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass
            return
        ws = getattr(client, "_ws", None)
        ws_close = getattr(ws, "close", None)
        if callable(ws_close):
            try:
                ws_close()
            except Exception:
                pass

    def infer(self, obs):
        last_exc = None
        for attempt in range(self._max_retries + 1):
            try:
                client = self._ensure_connected()
                started = time.perf_counter()
                response = client.infer(obs)
                elapsed_s = time.perf_counter() - started
                _validate_finite_actions(response)
                pack_s = float(getattr(client, "last_pack_s", 0.0) or 0.0)
                client_rtt_ms = elapsed_s * 1000.0
                self.client_pack_s += pack_s
                self.rpc_wait_s += max(0.0, elapsed_s - pack_s)
                if _extract_prompt_truncated(response):
                    self.prompt_truncations += 1
                self.rpc_samples.append(make_rpc_sample(client_rtt_ms, response))
                return response
            except Exception as exc:
                if not _is_transient_rpc_error(exc):
                    raise
                last_exc = exc
                self.close()
                if attempt >= self._max_retries:
                    break
                delay = self._retry_backoff_base * (2 ** attempt)
                if delay > 0:
                    time.sleep(delay)
        raise FatalPolicyConnectionError(
            "Policy server connection failed after {} retries: {}".format(self._max_retries, last_exc)
        )

    def __getattr__(self, name):
        return getattr(self._ensure_connected(), name)


class _TimedEnv:
    """Thin proxy around a LIBERO environment to accumulate reset and step+render time."""

    def __init__(self, env, timers):
        self._env = env
        self._timers = timers

    def reset(self):
        started = time.perf_counter()
        out = self._env.reset()
        self._timers["reset_s"] += time.perf_counter() - started
        return out

    def set_init_state(self, state):
        started = time.perf_counter()
        out = self._env.set_init_state(state)
        self._timers["reset_s"] += time.perf_counter() - started
        return out

    def step(self, action):
        started = time.perf_counter()
        out = self._env.step(action)
        self._timers["sim_step_render_s"] += time.perf_counter() - started
        self._timers["step_count"] = self._timers.get("step_count", 0) + 1
        return out

    def close(self):
        close_fn = getattr(self._env, "close", None)
        if callable(close_fn):
            return close_fn()
        return None

    def __getattr__(self, name):
        return getattr(self._env, name)


def _atomic_write_json(path, payload):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(str(tmp), str(target))


def _load_official_evaluator(workspace):
    path = Path(workspace) / "openpi/examples/libero/main.py"
    spec = importlib.util.spec_from_file_location("_pipeline_libero_evaluator", path)
    official = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = official
    spec.loader.exec_module(official)
    return official


_LIBC_MALLOC_TRIM = None


def _trim_process_heap():
    """Return freed glibc heap arenas to the OS on Linux; safe no-op elsewhere."""
    global _LIBC_MALLOC_TRIM
    if _LIBC_MALLOC_TRIM is False or not sys.platform.startswith("linux"):
        return False
    if _LIBC_MALLOC_TRIM is None:
        try:
            import ctypes

            libc = ctypes.CDLL("libc.so.6")
            trim_fn = getattr(libc, "malloc_trim", None)
            _LIBC_MALLOC_TRIM = trim_fn if callable(trim_fn) else False
        except Exception:
            _LIBC_MALLOC_TRIM = False
            return False
    if not _LIBC_MALLOC_TRIM:
        return False
    try:
        _LIBC_MALLOC_TRIM(0)
        return True
    except Exception:
        return False


def _run_shard(
    task,
    official,
    client,
    evaluation_log_cls,
    default_benchmark="libero",
    default_prompt_mode="raw",
    stderr_log_path=None,
):
    shard_id = task["shard_id"]
    suite_name = task["suite"]
    task_id = int(task["task_id"])
    trial_indices = [int(i) for i in task["trial_indices"]]
    seed = int(task["seed"])
    replan_steps = int(task.get("replan_steps", 5))
    no_videos = bool(task.get("no_videos", False))
    benchmark = task.get("benchmark") or default_benchmark
    prompt_mode = task.get("prompt_mode") or default_prompt_mode
    video_dir = Path(task["video_dir"])
    shard_result_path = Path(task["shard_result_path"])

    client.rpc_samples = []
    client.client_pack_s = 0.0
    client.rpc_wait_s = 0.0
    client.prompt_truncations = 0
    timers = {
        "env_init_s": 0.0,
        "reset_s": 0.0,
        "sim_step_render_s": 0.0,
        "client_image_preproc_s": 0.0,
        "step_count": 0,
    }
    capture = evaluation_log_cls()
    logging.getLogger().addHandler(capture)
    started = time.monotonic()
    created_envs = []
    stderr_offset = 0
    if stderr_log_path is not None:
        log_target = Path(stderr_log_path)
        if log_target.is_file():
            try:
                sys.stderr.flush()
            except Exception:
                pass
            stderr_offset = log_target.stat().st_size

    report = {
        "status": "FAIL",
        "shard_id": shard_id,
        "suite": suite_name,
        "task_id": task_id,
        "trial_indices": trial_indices,
        "seed": seed,
        "replan_steps": replan_steps,
        "no_videos": no_videos,
        "episodes_completed": 0,
        "episodes_succeeded": 0,
        "task_success_rate": None,
        "elapsed_seconds": 0.0,
        "prompt_truncations": 0,
        "rpc_samples": [],
        "rpc_timing": None,
        "stage_timing": None,
        "runtime_errors": [],
    }
    if benchmark == "libero_plus":
        report.update({
            "benchmark": benchmark,
            "prompt_mode": prompt_mode,
            "perturbation": task.get("perturbation"),
            "difficulty_level": task.get("difficulty_level"),
            "task_name": task.get("task_name"),
        })
    try:
        if replan_steps < 1:
            raise ValueError("replan_steps must be >= 1, got {}".format(replan_steps))
        eval_args = official.Args(
            host=client._host,
            port=client._port,
            replan_steps=replan_steps,
            task_suite_name=suite_name,
            num_trials_per_task=len(trial_indices),
            seed=seed,
            video_out_path=str(video_dir),
        )
        with contextlib.ExitStack() as stack:
            real_get_benchmark_dict = official.benchmark.get_benchmark_dict

            def filtered_benchmark_dict():
                original = real_get_benchmark_dict()
                factory = original[suite_name]
                return {**original, suite_name: lambda: _TrialSliceSuite(factory(), task_id, trial_indices)}

            stack.enter_context(patch.object(official.benchmark, "get_benchmark_dict", filtered_benchmark_dict))
            if benchmark == "libero_plus":
                install_numba_noise_kernels()
            if benchmark == "libero_plus" and hasattr(official, "OffScreenRenderEnv"):
                real_offscreen_env = official.OffScreenRenderEnv

                def compatible_offscreen_env(*env_args, **env_kwargs):
                    clean_args, clean_kwargs = patch_libero_plus_env_args(env_args, env_kwargs)
                    return real_offscreen_env(*clean_args, **clean_kwargs)

                stack.enter_context(patch.object(official, "OffScreenRenderEnv", compatible_offscreen_env))
            if no_videos and hasattr(official, "imageio"):
                stack.enter_context(patch.object(official.imageio, "mimwrite", lambda *a, **kw: None))
            elif benchmark == "libero_plus" and hasattr(official, "imageio") and hasattr(official.imageio, "mimwrite"):
                real_mimwrite = official.imageio.mimwrite

                def bounded_mimwrite(uri, *m_args, **m_kwargs):
                    return real_mimwrite(clamp_video_path(uri), *m_args, **m_kwargs)

                stack.enter_context(patch.object(official.imageio, "mimwrite", bounded_mimwrite))
            if hasattr(official, "image_tools") and hasattr(official.image_tools, "resize_with_pad"):
                real_resize_with_pad = official.image_tools.resize_with_pad

                def timed_resize_with_pad(*r_args, **r_kwargs):
                    r_started = time.perf_counter()
                    out = real_resize_with_pad(*r_args, **r_kwargs)
                    timers["client_image_preproc_s"] += time.perf_counter() - r_started
                    return out

                stack.enter_context(patch.object(official.image_tools, "resize_with_pad", timed_resize_with_pad))
            if hasattr(official, "_get_libero_env"):
                real_get_env = official._get_libero_env

                def tracked_get_env(*env_args, **env_kwargs):
                    e_started = time.perf_counter()
                    env, desc = real_get_env(*env_args, **env_kwargs)
                    timers["env_init_s"] += time.perf_counter() - e_started
                    if benchmark == "libero_plus" and prompt_mode == "clean":
                        desc = extract_clean_prompt(env, desc)
                    timed_env = _TimedEnv(env, timers)
                    created_envs.append(timed_env)
                    return timed_env, desc

                stack.enter_context(patch.object(official, "_get_libero_env", tracked_get_env))
            if (hasattr(official, "_websocket_client_policy")
                    and hasattr(official._websocket_client_policy, "WebsocketClientPolicy")):
                stack.enter_context(
                    patch.object(
                        official._websocket_client_policy,
                        "WebsocketClientPolicy",
                        lambda *_args, **_kwargs: client,
                    )
                )
            official.eval_libero(eval_args)
        instability = _scan_stderr_for_instability(stderr_log_path, stderr_offset)
        if instability is not None:
            raise RuntimeError("MuJoCo simulation instability detected: {}".format(instability))
        if capture.errors:
            raise RuntimeError("Official evaluator logged runtime errors: {}".format(capture.errors[0]))
        if capture.total_episodes != len(trial_indices) or capture.success_rate is None:
            raise RuntimeError(
                "Expected {} episodes in shard {}, got {}".format(
                    len(trial_indices), shard_id, capture.total_episodes
                )
            )
        episodes_succeeded = (
            capture.total_successes
            if capture.total_successes is not None
            else round(capture.success_rate * capture.total_episodes)
        )
        raw_elapsed = time.monotonic() - started
        elapsed = round(raw_elapsed, 3)
        samples = list(client.rpc_samples)
        accounted = (
            timers["env_init_s"]
            + timers["reset_s"]
            + timers["sim_step_render_s"]
            + timers["client_image_preproc_s"]
            + client.client_pack_s
            + client.rpc_wait_s
        )
        stage_timing = {
            "env_init_s": round(timers["env_init_s"], 3),
            "reset_s": round(timers["reset_s"], 3),
            "sim_step_render_s": round(timers["sim_step_render_s"], 3),
            "client_image_preproc_s": round(timers["client_image_preproc_s"], 3),
            "client_pack_s": round(client.client_pack_s, 3),
            "rpc_wait_s": round(client.rpc_wait_s, 3),
            "unaccounted_s": round(max(0.0, raw_elapsed - accounted), 3),
        }
        report.update(
            status="PASS",
            episodes_completed=capture.total_episodes,
            episodes_succeeded=episodes_succeeded,
            task_success_rate=capture.success_rate,
            elapsed_seconds=elapsed,
            rpc_samples=samples,
            rpc_timing=summarize_rpc_samples(samples),
            stage_timing=stage_timing,
        )
        if benchmark == "libero_plus":
            report["step_count"] = timers["step_count"]
    except (Exception, FatalPolicyConnectionError, FatalNonFiniteActionError) as error:
        raw_elapsed = time.monotonic() - started
        accounted = (
            timers["env_init_s"]
            + timers["reset_s"]
            + timers["sim_step_render_s"]
            + timers["client_image_preproc_s"]
            + client.client_pack_s
            + client.rpc_wait_s
        )
        report["elapsed_seconds"] = round(raw_elapsed, 3)
        report["rpc_samples"] = list(client.rpc_samples)
        report["rpc_timing"] = summarize_rpc_samples(report["rpc_samples"])
        report["stage_timing"] = {
            "env_init_s": round(timers["env_init_s"], 3),
            "reset_s": round(timers["reset_s"], 3),
            "sim_step_render_s": round(timers["sim_step_render_s"], 3),
            "client_image_preproc_s": round(timers["client_image_preproc_s"], 3),
            "client_pack_s": round(client.client_pack_s, 3),
            "rpc_wait_s": round(client.rpc_wait_s, 3),
            "unaccounted_s": round(max(0.0, raw_elapsed - accounted), 3),
        }
        report["error"] = "{}: {}".format(type(error).__name__, error)
    finally:
        logging.getLogger().removeHandler(capture)
        report["runtime_errors"] = capture.errors
        report["prompt_truncations"] = int(getattr(client, "prompt_truncations", 0) or 0)
        for env in created_envs:
            close_fn = getattr(env, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        created_envs.clear()
        gc.collect()
        _trim_process_heap()
        if no_videos and video_dir.is_dir():
            shutil.rmtree(str(video_dir), ignore_errors=True)
        _atomic_write_json(shard_result_path, report)

    return {
        "shard_id": shard_id,
        "status": report["status"],
        "episodes_completed": report["episodes_completed"],
        "episodes_succeeded": report["episodes_succeeded"],
        "prompt_truncations": report["prompt_truncations"],
        "elapsed_seconds": report["elapsed_seconds"],
        "error": report.get("error"),
    }


def _setup_ipc_and_logging(log_file):
    ipc_out = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fd = os.open(str(log_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        os.dup2(log_fd, 1)
        os.dup2(log_fd, 2)
        os.close(log_fd)
        sys.stdout = open(1, "w", buffering=1, encoding="utf-8", closefd=False)
        sys.stderr = open(2, "w", buffering=1, encoding="utf-8", closefd=False)
    else:
        os.dup2(2, 1)
        sys.stdout = sys.stderr
    os.environ["TQDM_DISABLE"] = "1"
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, force=True)
    return ipc_out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--benchmark", choices=list(BENCHMARK_CHOICES), default="libero")
    parser.add_argument("--prompt-mode", choices=list(PROMPT_MODE_CHOICES), default="raw")
    parser.add_argument("--render-backend", choices=["osmesa", "egl"], default="osmesa")
    parser.add_argument("--log-file", type=Path)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--open-timeout", type=float, default=10.0)
    parser.add_argument("--recv-timeout", type=float, default=60.0)
    args = parser.parse_args(argv)
    if (
        not 1 <= args.port <= 65535
        or args.max_retries < 0
        or args.open_timeout <= 0
        or args.recv_timeout <= 0
    ):
        parser.error("--port must be in 1..65535, --max-retries >= 0, and timeouts > 0")
    return args


def main(argv=None):
    args = parse_args(argv)
    ipc_out = _setup_ipc_and_logging(args.log_file)
    from pipeline.eval.eval_libero import EvaluationLog, prepare_simulation

    prepare_client(args.host)
    if args.benchmark == "libero":
        prepare_simulation(args.render_backend)
    else:
        prepare_simulation(args.render_backend, benchmark=args.benchmark)
    official = _load_official_evaluator(WORKSPACE)
    if args.benchmark == "libero_plus":
        install_numba_noise_kernels()
    real_client_cls = official._websocket_client_policy.WebsocketClientPolicy
    client = _ReconnectingTimedClient(
        real_client_cls,
        args.host,
        args.port,
        max_retries=args.max_retries,
        open_timeout=args.open_timeout,
        recv_timeout=args.recv_timeout,
    )
    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            task = json.loads(line)
            if args.benchmark == "libero" and args.prompt_mode == "raw" and "benchmark" not in task:
                ack = _run_shard(
                    task,
                    official,
                    client,
                    EvaluationLog,
                    stderr_log_path=args.log_file,
                )
            else:
                ack = _run_shard(
                    task,
                    official,
                    client,
                    EvaluationLog,
                    default_benchmark=args.benchmark,
                    default_prompt_mode=args.prompt_mode,
                    stderr_log_path=args.log_file,
                )
            ipc_out.write(json.dumps(ack) + "\n")
            ipc_out.flush()
    finally:
        client.close()
        ipc_out.close()


if __name__ == "__main__":
    main()
