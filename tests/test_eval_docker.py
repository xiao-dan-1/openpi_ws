"""Unit tests for native LIBERO simulation entrypoints."""
import contextlib
import io
import json
import logging
import os
from pathlib import Path
import socket
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

from pipeline.eval import check_simulation, eval_libero, runtime


class EvalEntrypointTests(unittest.TestCase):
    def test_check_simulation_uses_local_osmesa_by_default(self):
        class LocalSimulationStarted(Exception):
            pass

        with mock.patch.object(sys, "argv", ["check_simulation"]), \
             mock.patch.object(runtime, "_ensure_local_runtime") as local, \
             mock.patch.object(check_simulation, "prepare_simulation", side_effect=LocalSimulationStarted) as prepare, \
             self.assertRaises(LocalSimulationStarted):
            check_simulation.main()
        self.assertEqual(local.call_args.args[1:],
                         ("pipeline.eval.check_simulation", check_simulation.WORKSPACE, "osmesa"))
        prepare.assert_called_once_with("osmesa")

    def test_legacy_and_docker_arguments_rejected(self):
        for bad in [["--exp-name", "demo", "--step", "119"], ["--port", "0"], ["--trials", "0"], ["--task-id", "-1"],
                    ["--task-id", "10"], ["--workers", "0"], ["--shard-trials", "0"], ["--resume"],
                    ["--docker"], ["--image", "libero:latest"],
                    ["--suite", "libero_spatial", "--suites", "libero_10"],
                    ["--suites", "libero_10", "--task-id", "0"],
                    ["--suites", "libero_10", "libero_10"]]:
            with self.subTest(bad=bad), \
                 mock.patch.object(sys, "argv", ["eval_libero", *bad]), \
                 mock.patch.object(eval_libero, "dispatch_simulation") as dispatch, \
                 contextlib.redirect_stderr(io.StringIO()), \
                 self.assertRaises(SystemExit):
                eval_libero.main()
            dispatch.assert_not_called()

    def test_single_task_eval_records_server_metadata_without_runs_dir(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            suite_obj = SimpleNamespace(
                n_tasks=10,
                get_task=lambda i: f"task_{i}",
                get_task_init_states=lambda i: [f"init_{i}"],
            )
            benchmark = SimpleNamespace(get_benchmark_dict=lambda: {"libero_spatial": lambda: suite_obj})
            seen = {}

            def evaluate(args):
                suite = benchmark.get_benchmark_dict()[args.task_suite_name]()
                seen["n_tasks"] = suite.n_tasks
                seen["task"] = suite.get_task(0)
                seen["init"] = suite.get_task_init_states(0)
                logging.info("Total episodes: 1")
                logging.info("Total success rate: 1.0")

            official = SimpleNamespace(Args=SimpleNamespace, benchmark=benchmark, eval_libero=evaluate)
            spec = SimpleNamespace(name="_pipeline_libero_evaluator", loader=SimpleNamespace(exec_module=lambda m: None))
            console = io.StringIO()
            server_meta = {"pipeline": {"config": "pi05_libero", "experiment": "202611131535", "checkpoint_step": 29999}}
            argv = ["eval_libero", "--host", "10.110.230.112", "--port", "28126", "--task-id", "3", "--trials", "1"]
            with mock.patch.object(sys, "argv", argv), \
                 contextlib.redirect_stdout(console), \
                 mock.patch.object(eval_libero, "WORKSPACE", root), \
                 mock.patch.object(runtime, "_ensure_local_runtime") as local, \
                 mock.patch.object(eval_libero, "prepare_simulation"), \
                 mock.patch.object(eval_libero, "read_server_metadata", return_value=server_meta), \
                 mock.patch("importlib.util.spec_from_file_location", return_value=spec), \
                 mock.patch("importlib.util.module_from_spec", return_value=official):
                eval_libero.main()
            local.assert_called_once()
            report = json.loads(console.getvalue())
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["host"], "10.110.230.112")
            self.assertEqual(report["port"], 28126)
            self.assertEqual(report["task_id"], 3)
            self.assertEqual(report["trials_per_task"], 1)
            self.assertEqual(report["episodes_completed"], 1)
            self.assertEqual(report["task_success_rate"], 1.0)
            self.assertEqual(report["server_metadata"], server_meta)
            self.assertEqual(seen, {"n_tasks": 1, "task": "task_3", "init": ["init_3"]})

    def test_prepare_simulation_does_not_require_datasets_and_preserves_gpu_for_egl(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            libero_base = root / "openpi/third_party/libero/libero/libero"
            for sub in ("bddl_files", "init_files", "assets"):
                (libero_base / sub).mkdir(parents=True)
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}, clear=False), \
                 mock.patch.object(eval_libero, "WORKSPACE", root), \
                 mock.patch.object(sys, "version_info", (3, 8, 20)), \
                 mock.patch.object(sys, "path", sys.path.copy()):
                eval_libero.prepare_simulation("egl")
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0")
                self.assertEqual(os.environ["MUJOCO_GL"], "egl")
                config = Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml"
                self.assertEqual(json.loads(config.read_text())["benchmark_root"], str(libero_base))
                eval_libero.prepare_simulation("osmesa")
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")

    def test_local_launcher_uses_workspace_python_and_osmesa_library(self):
        with tempfile.TemporaryDirectory() as temp:
            workspace = Path(temp)
            python = workspace / "tools/libero-env/bin/python"
            python.parent.mkdir(parents=True)
            python.touch(mode=0o755)
            library_dir = workspace / "tools/osmesa/usr/lib/x86_64-linux-gnu"
            library_dir.mkdir(parents=True)
            (library_dir / "libOSMesa.so.8").touch()
            module = "pipeline.eval.eval_libero"
            argv = ["eval_libero", "--host", "127.0.0.1", "--task-id", "3"]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(sys, "version_info", (3, 11, 0)), \
                 mock.patch.object(runtime.sysconfig, "get_config_var", return_value="x86_64-linux-gnu"), \
                 mock.patch.dict(os.environ, {"LD_LIBRARY_PATH": "/custom/lib"}), \
                 mock.patch.object(os, "execve") as exec_python:
                runtime._ensure_local_runtime(None, module, workspace, "osmesa")
            executable, command, env = exec_python.call_args.args
            self.assertEqual(executable, python)
            self.assertEqual(command, [str(python), "-B", "-u", "-m", module, *argv[1:]])
            self.assertEqual(env["LD_LIBRARY_PATH"].split(os.pathsep), ["/custom/lib", str(library_dir)])

    def test_no_videos_skips_imageio_mimwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            called = []
            fake_imageio = SimpleNamespace(mimwrite=lambda *a, **kw: called.append(a))

            def evaluate(args):
                fake_imageio.mimwrite("ignored.mp4", [])
                logging.info("# successes: 7 (70.0%%)")
                logging.info("Total episodes: 10")
                logging.info("Total success rate: 0.7")

            official = SimpleNamespace(Args=SimpleNamespace, imageio=fake_imageio, eval_libero=evaluate)
            spec = SimpleNamespace(name="_pipeline_libero_evaluator", loader=SimpleNamespace(exec_module=lambda m: None))
            console = io.StringIO()
            argv = ["eval_libero", "--host", "127.0.0.1", "--port", "8000", "--trials", "1", "--no-videos"]
            with mock.patch.object(sys, "argv", argv), \
                 contextlib.redirect_stdout(console), \
                 mock.patch.object(eval_libero, "WORKSPACE", root), \
                 mock.patch.object(runtime, "_ensure_local_runtime"), \
                 mock.patch.object(eval_libero, "prepare_simulation"), \
                 mock.patch.object(eval_libero, "read_server_metadata", return_value={"ok": True}), \
                 mock.patch("importlib.util.spec_from_file_location", return_value=spec), \
                 mock.patch("importlib.util.module_from_spec", return_value=official):
                eval_libero.main()
            self.assertEqual(called, [])
            report = json.loads(console.getvalue())
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["episodes_succeeded"], 7)
            self.assertTrue(report["no_videos"])

    def _fake_worker_popen(self, seen_envs, seen_cmds, *, fail_shard_id=None, seen_tasks=None):
        def factory(cmd, **kwargs):
            seen_envs.append(kwargs["env"])
            seen_cmds.append(cmd)
            ack_lines = []
            closed = {"stdin": False}

            class _Stdin:
                def write(self, text):
                    for raw in text.splitlines():
                        raw = raw.strip()
                        if not raw:
                            continue
                        task = json.loads(raw)
                        if seen_tasks is not None:
                            seen_tasks.append((task["suite"], task["task_id"]))
                        shard_id = task["shard_id"]
                        tid = task["task_id"]
                        indices = task["trial_indices"]
                        shard_path = Path(task["shard_result_path"])
                        shard_path.parent.mkdir(parents=True, exist_ok=True)
                        video_dir = Path(task["video_dir"])
                        if not task.get("no_videos", False):
                            video_dir.mkdir(parents=True, exist_ok=True)
                            (video_dir / "rollout.mp4").write_bytes(b"mp4")
                        if fail_shard_id is not None and shard_id == fail_shard_id:
                            payload = {
                                "status": "FAIL",
                                "shard_id": shard_id,
                                "suite": task["suite"],
                                "task_id": tid,
                                "trial_indices": indices,
                                "seed": task["seed"],
                                "episodes_completed": 0,
                                "episodes_succeeded": 0,
                                "elapsed_seconds": 0.1,
                                "rpc_samples": [],
                                "error": "Simulated shard failure",
                            }
                        else:
                            succeeded = len(indices) // 2 if len(indices) > 1 else (1 if tid % 2 == 0 else 0)
                            samples = [[20.0 + tid, 10.0] for _ in indices]
                            payload = {
                                "status": "PASS",
                                "shard_id": shard_id,
                                "suite": task["suite"],
                                "task_id": tid,
                                "trial_indices": indices,
                                "seed": task["seed"],
                                "episodes_completed": len(indices),
                                "episodes_succeeded": succeeded,
                                "task_success_rate": succeeded / len(indices),
                                "elapsed_seconds": 0.25,
                                "rpc_samples": samples,
                            }
                        shard_path.write_text(json.dumps(payload), encoding="utf-8")
                        ack_lines.append(json.dumps({
                            "shard_id": shard_id,
                            "status": payload["status"],
                            "episodes_completed": payload["episodes_completed"],
                            "episodes_succeeded": payload["episodes_succeeded"],
                            "elapsed_seconds": payload["elapsed_seconds"],
                            "error": payload.get("error"),
                        }) + "\n")

                def flush(self):
                    return None

                def close(self):
                    closed["stdin"] = True

                @property
                def closed(self):
                    return closed["stdin"]

            class _Stdout:
                def readline(self):
                    return ack_lines.pop(0) if ack_lines else ""

            return SimpleNamespace(
                stdin=_Stdin(),
                stdout=_Stdout(),
                poll=lambda: 0 if closed["stdin"] else None,
                wait=lambda timeout=None: 0,
                terminate=lambda: None,
                kill=lambda: None,
            )

        return factory

    def test_parallel_workers_fan_out_and_aggregate(self):
        for save in (False, True):
            with self.subTest(save=save), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                output = root / "parallel_eval"
                seen_envs = []
                seen_cmds = []

                argv = ["eval_libero", "--host", "127.0.0.1", "--port", "8000", "--trials", "2", "--workers", "4"]
                if save:
                    argv += ["--output-dir", str(output)]
                console = io.StringIO()
                with mock.patch.object(sys, "argv", argv), \
                     contextlib.redirect_stdout(console), \
                     mock.patch.object(runtime, "_ensure_local_runtime"), \
                     mock.patch.object(eval_libero, "read_server_metadata", return_value={"pipeline": {"variant": "official"}}), \
                     mock.patch.object(eval_libero.subprocess, "Popen", side_effect=self._fake_worker_popen(seen_envs, seen_cmds)):
                    eval_libero.main()

                report = json.loads(console.getvalue())
                self.assertEqual(report["status"], "PASS")
                self.assertEqual(report["workers"], 4)
                self.assertEqual(len(seen_cmds), 4)
                self.assertTrue(all("pipeline.eval.eval_worker" in cmd for cmd in seen_cmds))
                self.assertEqual(report["episodes_completed"], 20)
                self.assertEqual(report["episodes_succeeded"], 10)
                self.assertAlmostEqual(report["task_success_rate"], 0.5)
                self.assertEqual(report["rpc_timing"]["requests"], 20)
                self.assertEqual(report["rpc_timing"]["server_infer_ms"]["p50"], 10.0)
                self.assertIsNotNone(report["episodes_per_min"])
                self.assertEqual([item["task_id"] for item in report["tasks"]], list(range(10)))
                self.assertTrue(all(
                    env["OMP_NUM_THREADS"] == "1"
                    and env["LP_NUM_THREADS"] == "1"
                    and env["OPENBLAS_NUM_THREADS"] == "1"
                    and env["MKL_NUM_THREADS"] == "1"
                    and env["NUMEXPR_NUM_THREADS"] == "1"
                    and env["TORCH_NUM_THREADS"] == "1"
                    and env["MALLOC_ARENA_MAX"] == "2"
                    for env in seen_envs
                ))
                if save:
                    self.assertEqual(json.loads((output / "result.json").read_text()), report)
                    self.assertEqual(len(list((output / "videos").glob("*.mp4"))), 10)
                else:
                    self.assertEqual(list(root.iterdir()), [])

    def test_parallel_workers_reports_failure_when_shard_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "parallel_fail"
            seen_envs = []
            seen_cmds = []

            argv = ["eval_libero", "--host", "127.0.0.1", "--port", "8000", "--trials", "1", "--workers", "3",
                    "--no-videos", "--output-dir", str(output)]
            with mock.patch.object(sys, "argv", argv), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 mock.patch.object(runtime, "_ensure_local_runtime"), \
                 mock.patch.object(eval_libero, "read_server_metadata", return_value={"ok": True}), \
                 mock.patch.object(eval_libero.subprocess, "Popen",
                                   side_effect=self._fake_worker_popen(seen_envs, seen_cmds, fail_shard_id="task_03_trials_00_00")), \
                 self.assertRaisesRegex(RuntimeError, "Pooled LIBERO evaluation failed"):
                eval_libero.main()
            saved = json.loads((output / "result.json").read_text())
            self.assertEqual(saved["status"], "FAIL")
            self.assertEqual(saved["tasks"][3]["status"], "FAIL")

    def test_single_task_parallel_sharding_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "single_task_resume"
            seen_envs = []
            seen_cmds = []
            argv = [
                "eval_libero", "--host", "127.0.0.1", "--port", "8000",
                "--suite", "libero_10", "--task-id", "8", "--trials", "4",
                "--workers", "2", "--shard-trials", "2", "--no-videos", "--output-dir", str(output),
            ]
            with mock.patch.object(sys, "argv", argv), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 mock.patch.object(runtime, "_ensure_local_runtime"), \
                 mock.patch.object(eval_libero, "read_server_metadata", return_value={"pipeline": {"step": 29999}}), \
                 mock.patch.object(eval_libero.subprocess, "Popen", side_effect=self._fake_worker_popen(seen_envs, seen_cmds)):
                eval_libero.main()

            first = json.loads((output / "result.json").read_text())
            self.assertEqual(first["status"], "PASS")
            self.assertEqual(first["shards_summary"]["total"], 2)
            self.assertEqual(first["shards_summary"]["executed"], 2)
            self.assertEqual(first["episodes_completed"], 4)
            self.assertEqual(first["rpc_timing"]["requests"], 4)

            # Delete 1 shard and resume: only 1 shard should re-run.
            (output / "shards/task_08_trials_02_03.json").unlink()
            seen_cmds.clear()
            console = io.StringIO()
            with mock.patch.object(sys, "argv", [*argv, "--resume"]), \
                 contextlib.redirect_stdout(console), \
                 mock.patch.object(runtime, "_ensure_local_runtime"), \
                 mock.patch.object(eval_libero, "read_server_metadata", return_value={"pipeline": {"step": 29999}}), \
                 mock.patch.object(eval_libero.subprocess, "Popen", side_effect=self._fake_worker_popen(seen_envs, seen_cmds)):
                eval_libero.main()

            resumed = json.loads(console.getvalue())
            self.assertEqual(resumed["status"], "PASS")
            self.assertEqual(len(seen_cmds), 1)
            self.assertEqual(resumed["shards_summary"]["resumed"], 1)
            self.assertEqual(resumed["shards_summary"]["executed"], 1)
            self.assertEqual(resumed["episodes_completed"], 4)
            self.assertEqual(resumed["rpc_timing"]["requests"], 4)

    def test_reconnecting_timed_client_retries_and_fails_fast(self):
        from pipeline.eval import eval_worker

        attempts = {"count": 0}

        class _FlakyClient:
            def __init__(self, host, port):
                self.host = host
                self.port = port

            def infer(self, obs):
                attempts["count"] += 1
                if attempts["count"] == 1:
                    raise ConnectionResetError("dropped")
                return {"actions": [[0.0] * 7] * 10, "server_timing": {"infer_ms": 9.5}}

            def close(self):
                return None

        client = eval_worker._ReconnectingTimedClient(
            _FlakyClient, "127.0.0.1", 8000, max_retries=2, retry_backoff_base=0.0
        )
        resp = client.infer({"observation/state": [0.0] * 8})
        self.assertEqual(attempts["count"], 2)
        self.assertEqual(len(client.rpc_samples), 1)
        self.assertEqual(client.rpc_samples[0][1], 9.5)
        self.assertIn("actions", resp)

        class _DeadClient:
            def __init__(self, host, port):
                pass

            def infer(self, obs):
                raise ConnectionResetError("still down")

        dead = eval_worker._ReconnectingTimedClient(
            _DeadClient, "127.0.0.1", 8000, max_retries=2, retry_backoff_base=0.0
        )
        with self.assertRaises(eval_worker.FatalPolicyConnectionError):
            dead.infer({})

    def test_real_bounded_client_fails_fast_on_closed_port_without_infinite_wait(self):
        from pipeline.eval import eval_worker

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            closed_port = sock.getsockname()[1]

        client = eval_worker._ReconnectingTimedClient(
            None,
            "127.0.0.1",
            closed_port,
            max_retries=1,
            retry_backoff_base=0.05,
            open_timeout=1.0,
            recv_timeout=1.0,
        )
        started = time.monotonic()
        with self.assertRaises(eval_worker.FatalPolicyConnectionError):
            client.infer({"observation/state": [0.0] * 8})
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 2.0)

    def test_resume_rejects_one_sided_missing_pipeline_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "resume_mismatch"
            output.mkdir(parents=True)
            (output / "shards_manifest.json").write_text(json.dumps({
                "suite": "libero_spatial",
                "task_id": None,
                "trials_per_task": 1,
                "seed": 7,
                "shard_trials": 1,
                "pipeline_identity": {"checkpoint_step": 29999},
            }))
            argv = [
                "eval_libero", "--host", "127.0.0.1", "--port", "8000",
                "--trials", "1", "--resume", "--no-videos", "--output-dir", str(output),
            ]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(runtime, "_ensure_local_runtime"), \
                 mock.patch.object(eval_libero, "read_server_metadata", return_value={}), \
                 self.assertRaisesRegex(ValueError, "Resume server metadata differs"):
                eval_libero.main()

    def test_run_evaluation_records_rpc_timing_and_episodes_per_min(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            class FakeClient:
                def __init__(self, host, port):
                    self.host = host
                    self.port = port

                def infer(self, obs):
                    return {"actions": [[0.0] * 7] * 10, "server_timing": {"infer_ms": 12.5}}

            fake_ws_mod = SimpleNamespace(WebsocketClientPolicy=FakeClient)

            def evaluate(args):
                client = fake_ws_mod.WebsocketClientPolicy(args.host, args.port)
                for _ in range(3):
                    client.infer({"observation/state": [0.0] * 8})
                logging.info("# successes: 10 (100.0%%)")
                logging.info("Total episodes: 10")
                logging.info("Total success rate: 1.0")

            official = SimpleNamespace(
                Args=SimpleNamespace,
                _websocket_client_policy=fake_ws_mod,
                eval_libero=evaluate,
            )
            spec = SimpleNamespace(name="_pipeline_libero_evaluator", loader=SimpleNamespace(exec_module=lambda m: None))
            console = io.StringIO()
            argv = ["eval_libero", "--host", "127.0.0.1", "--port", "8000", "--trials", "1"]
            with mock.patch.object(sys, "argv", argv), \
                 contextlib.redirect_stdout(console), \
                 mock.patch.object(eval_libero, "WORKSPACE", root), \
                 mock.patch.object(runtime, "_ensure_local_runtime"), \
                 mock.patch.object(eval_libero, "prepare_simulation"), \
                 mock.patch.object(eval_libero, "read_server_metadata", return_value={"ok": True}), \
                 mock.patch("importlib.util.spec_from_file_location", return_value=spec), \
                 mock.patch("importlib.util.module_from_spec", return_value=official):
                eval_libero.main()

            report = json.loads(console.getvalue())
            self.assertEqual(report["status"], "PASS")
            self.assertIsNotNone(report["episodes_per_min"])
            self.assertEqual(report["rpc_timing"]["requests"], 3)
            self.assertEqual(report["rpc_timing"]["server_infer_ms"]["p50"], 12.5)
            self.assertEqual(report["rpc_timing"]["client_rtt_ms"]["count"], 3)
            self.assertEqual(report["rpc_timing"]["network_overhead_ms"]["count"], 3)

    def test_multi_suite_shared_pool_lpt_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "multi_suite"
            seen_envs = []
            seen_cmds = []
            seen_tasks = []
            argv = [
                "eval_libero", "--host", "127.0.0.1", "--port", "8000",
                "--suites", "libero_spatial", "libero_object", "libero_goal", "libero_10",
                "--trials", "1", "--workers", "4", "--no-videos", "--output-dir", str(output),
            ]
            console = io.StringIO()
            with mock.patch.object(sys, "argv", argv), \
                 contextlib.redirect_stdout(console), \
                 mock.patch.object(runtime, "_ensure_local_runtime"), \
                 mock.patch.object(eval_libero, "read_server_metadata", return_value={"pipeline": {"step": 29999}}), \
                 mock.patch.object(
                     eval_libero.subprocess,
                     "Popen",
                     side_effect=self._fake_worker_popen(seen_envs, seen_cmds, seen_tasks=seen_tasks),
                 ):
                eval_libero.main()

            root = json.loads(console.getvalue())
            self.assertEqual(root["status"], "PASS")
            self.assertEqual(root["schedule"], "lpt")
            self.assertEqual(root["workers"], 4)
            self.assertEqual(len(seen_cmds), 4)
            self.assertEqual(len(seen_tasks), 40)
            self.assertTrue(all(suite == "libero_10" for suite, _ in seen_tasks[:4]))
            self.assertEqual(root["episodes_completed"], 40)
            self.assertEqual(root["episodes_succeeded"], 20)
            self.assertEqual(root["shards_summary"], {
                "total": 40,
                "resumed": 0,
                "executed": 40,
                "failed": 0,
                "shard_trials": 1,
            })
            self.assertEqual(json.loads((output / "result.json").read_text()), root)
            for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
                suite_report = json.loads((output / suite / "result.json").read_text())
                self.assertEqual(suite_report["status"], "PASS")
                self.assertEqual(suite_report["suite"], suite)
                self.assertEqual(suite_report["episodes_completed"], 10)
                self.assertEqual(suite_report["shared_pool_elapsed_seconds"], root["elapsed_seconds"])

            # Delete 2 shards across 2 suites and resume: only 2 shards should run, LPT order preserved.
            (output / "libero_spatial/shards/task_09_trials_00_00.json").unlink()
            (output / "libero_10/shards/task_09_trials_00_00.json").unlink()
            seen_cmds.clear()
            seen_tasks.clear()
            console = io.StringIO()
            with mock.patch.object(sys, "argv", [*argv, "--resume"]), \
                 contextlib.redirect_stdout(console), \
                 mock.patch.object(runtime, "_ensure_local_runtime"), \
                 mock.patch.object(eval_libero, "read_server_metadata", return_value={"pipeline": {"step": 29999}}), \
                 mock.patch.object(
                     eval_libero.subprocess,
                     "Popen",
                     side_effect=self._fake_worker_popen(seen_envs, seen_cmds, seen_tasks=seen_tasks),
                 ):
                eval_libero.main()

            resumed = json.loads(console.getvalue())
            self.assertEqual(resumed["status"], "PASS")
            self.assertEqual(len(seen_cmds), 2)
            self.assertEqual(seen_tasks[0], ("libero_10", 9))
            self.assertEqual(set(seen_tasks), {("libero_10", 9), ("libero_spatial", 9)})
            self.assertEqual(resumed["shards_summary"], {
                "total": 40,
                "resumed": 38,
                "executed": 2,
                "failed": 0,
                "shard_trials": 1,
            })
            self.assertEqual(resumed["episodes_completed"], 40)

    def test_eval_worker_trim_process_heap_is_safe(self):
        import ctypes
        from pipeline.eval import eval_worker

        old_cached = eval_worker._LIBC_MALLOC_TRIM
        try:
            eval_worker._LIBC_MALLOC_TRIM = None
            result = eval_worker._trim_process_heap()
            self.assertIsInstance(result, bool)

            eval_worker._LIBC_MALLOC_TRIM = None
            with mock.patch.object(ctypes, "CDLL", side_effect=OSError("no libc")):
                self.assertFalse(eval_worker._trim_process_heap())
        finally:
            eval_worker._LIBC_MALLOC_TRIM = old_cached

    def test_reconnecting_client_and_single_worker_reject_non_finite_actions(self):
        from pipeline.eval import eval_worker

        class _NanClient:
            def __init__(self, host, port):
                self.calls = 0

            def infer(self, obs):
                self.calls += 1
                if self.calls == 1:
                    return {"server_timing": {"infer_ms": 5.0}}
                return {"actions": [[0.0, float("nan")]]}

        client = eval_worker._ReconnectingTimedClient(_NanClient, "127.0.0.1", 8000, max_retries=2, retry_backoff_base=0.0)
        client.infer({})
        with self.assertRaises(eval_worker.FatalNonFiniteActionError):
            client.infer({})
        # FatalNonFiniteActionError must abort immediately without retry backoff.
        self.assertEqual(client._client.calls, 2)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fake_ws_mod = SimpleNamespace(WebsocketClientPolicy=_NanClient)

            def evaluate(args):
                c = fake_ws_mod.WebsocketClientPolicy(args.host, args.port)
                c.infer({})
                c.infer({})

            official = SimpleNamespace(Args=SimpleNamespace, _websocket_client_policy=fake_ws_mod, eval_libero=evaluate)
            spec = SimpleNamespace(name="_pipeline_libero_evaluator", loader=SimpleNamespace(exec_module=lambda m: None))
            output = root / "nan_eval"
            argv = ["eval_libero", "--host", "127.0.0.1", "--port", "8000", "--trials", "1", "--output-dir", str(output)]
            with mock.patch.object(sys, "argv", argv), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 mock.patch.object(eval_libero, "WORKSPACE", root), \
                 mock.patch.object(runtime, "_ensure_local_runtime"), \
                 mock.patch.object(eval_libero, "prepare_simulation"), \
                 mock.patch.object(eval_libero, "read_server_metadata", return_value={"ok": True}), \
                 mock.patch("importlib.util.spec_from_file_location", return_value=spec), \
                 mock.patch("importlib.util.module_from_spec", return_value=official), \
                 self.assertRaises(eval_worker.FatalNonFiniteActionError):
                eval_libero.main()
            saved = json.loads((output / "result.json").read_text())
            self.assertEqual(saved["status"], "FAIL")
            self.assertIn("FatalNonFiniteActionError", saved["error"])

    def test_replan_steps_validation_forwarding_and_resume_mismatch(self):
        with mock.patch.object(sys, "argv", ["eval_libero", "--replan-steps", "0"]), \
             mock.patch.object(eval_libero, "dispatch_simulation") as dispatch, \
             contextlib.redirect_stderr(io.StringIO()), \
             self.assertRaises(SystemExit) as ctx:
            eval_libero.main()
        self.assertEqual(ctx.exception.code, 2)
        dispatch.assert_not_called()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            seen_replan = []

            def evaluate(args):
                seen_replan.append(args.replan_steps)
                logging.info("# successes: 1 (100.0%%)")
                logging.info("Total episodes: 1")
                logging.info("Total success rate: 1.0")

            suite_obj = SimpleNamespace(
                n_tasks=10,
                get_task=lambda i: f"task_{i}",
                get_task_init_states=lambda i: [f"init_{i}"],
            )
            benchmark = SimpleNamespace(get_benchmark_dict=lambda: {"libero_spatial": lambda: suite_obj})
            official = SimpleNamespace(Args=SimpleNamespace, benchmark=benchmark, eval_libero=evaluate)
            spec = SimpleNamespace(name="_pipeline_libero_evaluator", loader=SimpleNamespace(exec_module=lambda m: None))
            out_single = root / "single"
            argv_single = [
                "eval_libero", "--host", "127.0.0.1", "--port", "8000", "--task-id", "0",
                "--trials", "1", "--replan-steps", "10", "--no-videos", "--output-dir", str(out_single),
            ]
            with mock.patch.object(sys, "argv", argv_single), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 mock.patch.object(eval_libero, "WORKSPACE", root), \
                 mock.patch.object(runtime, "_ensure_local_runtime"), \
                 mock.patch.object(eval_libero, "prepare_simulation"), \
                 mock.patch.object(eval_libero, "read_server_metadata", return_value={"ok": True}), \
                 mock.patch("importlib.util.spec_from_file_location", return_value=spec), \
                 mock.patch("importlib.util.module_from_spec", return_value=official):
                eval_libero.main()
            self.assertEqual(seen_replan, [10])
            self.assertEqual(json.loads((out_single / "result.json").read_text())["replan_steps"], 10)

            out_pooled = root / "pooled"
            seen_envs = []
            seen_cmds = []
            argv_pooled = [
                "eval_libero", "--host", "127.0.0.1", "--port", "8000", "--suite", "libero_spatial",
                "--task-id", "0", "--trials", "2", "--workers", "2", "--replan-steps", "10",
                "--no-videos", "--output-dir", str(out_pooled),
            ]
            with mock.patch.object(sys, "argv", argv_pooled), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 mock.patch.object(runtime, "_ensure_local_runtime"), \
                 mock.patch.object(eval_libero, "read_server_metadata", return_value={"pipeline": {"step": 29999}}), \
                 mock.patch.object(eval_libero.subprocess, "Popen", side_effect=self._fake_worker_popen(seen_envs, seen_cmds)):
                eval_libero.main()
            manifest = json.loads((out_pooled / "shards_manifest.json").read_text())
            self.assertEqual(manifest["replan_steps"], 10)

            argv_mismatch = [
                "eval_libero", "--host", "127.0.0.1", "--port", "8000", "--suite", "libero_spatial",
                "--task-id", "0", "--trials", "2", "--workers", "2", "--replan-steps", "5",
                "--resume", "--no-videos", "--output-dir", str(out_pooled),
            ]
            with mock.patch.object(sys, "argv", argv_mismatch), \
                 mock.patch.object(runtime, "_ensure_local_runtime"), \
                 mock.patch.object(eval_libero, "read_server_metadata", return_value={"pipeline": {"step": 29999}}), \
                 self.assertRaisesRegex(ValueError, "replan_steps"):
                eval_libero.main()

            # Legacy manifest without replan_steps resumes cleanly with default replan_steps=5.
            manifest.pop("replan_steps")
            (out_pooled / "shards_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with mock.patch.object(sys, "argv", argv_mismatch), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 mock.patch.object(runtime, "_ensure_local_runtime"), \
                 mock.patch.object(eval_libero, "read_server_metadata", return_value={"pipeline": {"step": 29999}}), \
                 mock.patch.object(eval_libero.subprocess, "Popen", side_effect=self._fake_worker_popen(seen_envs, seen_cmds)):
                eval_libero.main()

    def test_preflight_warnings_logged_for_short_token_len_and_high_egl_memory(self):
        with self.assertLogs(level="WARNING") as captured:
            warnings = eval_libero._check_server_preflight_warnings(
                {
                    "fast_prefix": {"enabled": True, "max_token_len": 48},
                    "server_runtime": {"memory_fraction": 0.75, "max_batch_size": 8},
                },
                benchmark="libero_plus",
                prompt_mode="raw",
                render_backend="egl",
                workers=8,
            )
        self.assertEqual(len(warnings), 2)
        self.assertTrue(any("max_token_len=48" in line for line in captured.output))
        self.assertTrue(any("memory_fraction=0.75" in line for line in captured.output))


if __name__ == "__main__":
    unittest.main()
