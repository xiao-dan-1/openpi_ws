"""Unit tests for local and Docker LIBERO simulation entrypoints."""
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

from pipeline.eval import check_simulation, docker_runtime, eval_libero, runtime


class DockerRuntimeTests(unittest.TestCase):
    def test_build_docker_command_egl_and_output_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            ws = root / "ws"
            ws.mkdir()
            output_dir = root / "reports/eval_run_1"
            cmd = docker_runtime.build_docker_command(
                module="pipeline.eval.eval_libero",
                inner_args=["--host", "10.110.230.112", "--port", "8000", "--trials", "1"],
                workspace=ws,
                image="libero:latest",
                render_backend="egl",
                host="10.110.230.112",
                output_dir=output_dir,
            )
            self.assertEqual(cmd[:5], ["docker", "run", "--rm", "--network", "host"])
            self.assertIn("--gpus", cmd)
            self.assertIn("all", cmd)
            self.assertIn(f"{ws}:/workspace:ro", cmd)
            self.assertIn(f"{output_dir.parent}:/output_parent", cmd)
            self.assertIn("MUJOCO_GL=egl", cmd)
            self.assertIn("PYOPENGL_PLATFORM=egl", cmd)
            self.assertTrue(any(item.startswith("NO_PROXY=") and "10.110.230.112" in item for item in cmd))
            self.assertIn("libero:latest", cmd)
            shell_cmd = cmd[-1]
            self.assertIn("source /.venv/bin/activate && python -B -u -m pipeline.eval.eval_libero", shell_cmd)
            self.assertIn("--output-dir /output_parent/eval_run_1", shell_cmd)
            self.assertIn("chown -R", shell_cmd)
            self.assertNotIn("-u", cmd)
            self.assertTrue(output_dir.parent.is_dir())
            self.assertFalse(output_dir.exists())

    def test_build_docker_command_osmesa_omits_gpu_and_rejects_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            cmd = docker_runtime.build_docker_command(
                module="pipeline.eval.check_simulation",
                inner_args=["--suite", "libero_spatial"],
                workspace=root,
                render_backend="osmesa",
            )
            self.assertNotIn("--gpus", cmd)
            self.assertIn("CUDA_VISIBLE_DEVICES=", cmd)
            self.assertIn("MUJOCO_GL=osmesa", cmd)

            existing = root / "already_exists"
            existing.mkdir()
            with self.assertRaises(FileExistsError):
                docker_runtime.build_docker_command(
                    module="pipeline.eval.eval_libero",
                    inner_args=[],
                    workspace=root,
                    output_dir=existing,
                )


class EvalEntrypointTests(unittest.TestCase):
    def test_docker_eval_libero_dispatches_without_exp_name_or_step(self):
        argv = [
            "eval_libero",
            "--docker",
            "--host", "10.110.230.112",
            "--port", "28126",
            "--suite", "libero_spatial",
            "--task-id", "0",
        ]
        with mock.patch.object(sys, "argv", argv), \
             mock.patch.object(runtime, "in_container", return_value=False), \
             mock.patch.object(runtime, "run_in_docker", return_value=0) as runner:
            eval_libero.main()
        runner.assert_called_once()
        kwargs = runner.call_args.kwargs
        self.assertEqual(kwargs["module"], "pipeline.eval.eval_libero")
        self.assertEqual(kwargs["host"], "10.110.230.112")
        self.assertEqual(kwargs["render_backend"], "egl")
        self.assertEqual(kwargs["image"], "libero:latest")
        self.assertIn("--task-id", kwargs["inner_args"])
        self.assertIn("0", kwargs["inner_args"])
        trials_index = kwargs["inner_args"].index("--trials")
        self.assertEqual(kwargs["inner_args"][trials_index + 1], "50")

    def test_docker_forwards_workers_and_no_videos(self):
        argv = [
            "eval_libero",
            "--docker",
            "--host", "10.110.230.112",
            "--port", "28126",
            "--workers", "4",
            "--no-videos",
        ]
        with mock.patch.object(sys, "argv", argv), \
             mock.patch.object(runtime, "in_container", return_value=False), \
             mock.patch.object(runtime, "run_in_docker", return_value=0) as runner:
            eval_libero.main()
        inner = runner.call_args.kwargs["inner_args"]
        workers_index = inner.index("--workers")
        self.assertEqual(inner[workers_index + 1], "4")
        self.assertIn("--no-videos", inner)

    def test_check_simulation_selects_docker_for_explicit_image(self):
        argv = ["check_simulation", "--image", "libero:custom", "--render-backend", "osmesa"]
        with mock.patch.object(sys, "argv", argv), \
             mock.patch.object(runtime, "in_container", return_value=False), \
             mock.patch.object(runtime, "run_in_docker", return_value=0) as runner:
            check_simulation.main()
        runner.assert_called_once()
        kwargs = runner.call_args.kwargs
        self.assertEqual(kwargs["module"], "pipeline.eval.check_simulation")
        self.assertEqual(kwargs["image"], "libero:custom")
        self.assertEqual(kwargs["render_backend"], "osmesa")

    def test_check_simulation_uses_local_osmesa_by_default(self):
        class LocalSimulationStarted(Exception):
            pass

        with mock.patch.object(sys, "argv", ["check_simulation"]), \
             mock.patch.object(runtime, "in_container", return_value=False), \
             mock.patch.object(runtime, "run_in_docker") as docker, \
             mock.patch.object(runtime, "_ensure_local_runtime") as local, \
             mock.patch.object(check_simulation, "prepare_simulation", side_effect=LocalSimulationStarted) as prepare, \
             self.assertRaises(LocalSimulationStarted):
            check_simulation.main()
        docker.assert_not_called()
        self.assertEqual(local.call_args.args[1:],
                         ("pipeline.eval.check_simulation", check_simulation.WORKSPACE, "osmesa"))
        prepare.assert_called_once_with("osmesa")

    def test_legacy_exp_name_and_step_rejected(self):
        for bad in [["--exp-name", "demo", "--step", "119"], ["--port", "0"], ["--trials", "0"], ["--task-id", "-1"],
                    ["--task-id", "10"], ["--workers", "0"], ["--shard-trials", "0"], ["--resume"]]:
            with self.subTest(bad=bad), \
                 mock.patch.object(sys, "argv", ["eval_libero", *bad]), \
                 mock.patch.object(eval_libero, "dispatch_simulation") as dispatch, \
                 contextlib.redirect_stderr(io.StringIO()), \
                 self.assertRaises(SystemExit):
                eval_libero.main()
            dispatch.assert_not_called()

    def test_in_container_single_task_eval_records_server_metadata_without_runs_dir(self):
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
                 mock.patch.object(runtime, "in_container", return_value=True), \
                 mock.patch.object(runtime, "_ensure_local_runtime") as local, \
                 mock.patch.object(eval_libero, "prepare_simulation"), \
                 mock.patch.object(eval_libero, "read_server_metadata", return_value=server_meta), \
                 mock.patch("importlib.util.spec_from_file_location", return_value=spec), \
                 mock.patch("importlib.util.module_from_spec", return_value=official):
                eval_libero.main()
            local.assert_not_called()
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
                 mock.patch.object(runtime, "in_container", return_value=True), \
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

    def _fake_worker_popen(self, seen_envs, seen_cmds, *, fail_shard_id=None):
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
                     mock.patch.object(runtime, "in_container", return_value=True), \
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
                 mock.patch.object(runtime, "in_container", return_value=True), \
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
                 mock.patch.object(runtime, "in_container", return_value=True), \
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
                 mock.patch.object(runtime, "in_container", return_value=True), \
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

    def test_docker_resume_allows_existing_output_dir(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            ws = root / "ws"
            ws.mkdir()
            existing_out = root / "eval_resume"
            existing_out.mkdir()
            cmd = docker_runtime.build_docker_command(
                module="pipeline.eval.eval_libero",
                inner_args=["--host", "127.0.0.1", "--port", "8000", "--resume"],
                workspace=ws,
                output_dir=existing_out,
                allow_existing_output=True,
            )
            self.assertIn(f"{existing_out.parent}:/output_parent", cmd)
            self.assertIn("--resume", cmd[-1])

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
                 mock.patch.object(runtime, "in_container", return_value=True), \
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
                 mock.patch.object(runtime, "in_container", return_value=True), \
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


if __name__ == "__main__":
    unittest.main()
