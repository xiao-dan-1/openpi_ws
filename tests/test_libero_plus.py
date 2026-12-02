import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from pipeline.common.config import WORKSPACE
from pipeline.common.metrics import make_rpc_sample
from pipeline.eval import eval_libero, eval_worker, runtime
from pipeline.eval.libero_plus import (
    NUMBA_NOISE_DISABLE_ENV,
    PERTURBATION_CATEGORIES,
    clamp_video_path,
    install_numba_noise_kernels,
    load_task_classification,
    magick_runtime_env,
    normalize_perturbations,
    patch_libero_plus_env_args,
    select_libero_plus_tasks,
    summarize_by_perturbation,
)

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def _make_synthetic_classification(per_category=12):
    classification = {}
    for suite in SUITES:
        entries = []
        idx = 0
        for cat in PERTURBATION_CATEGORIES:
            for item_idx in range(per_category):
                name = f"{suite}_task_{idx}"
                if cat == "Sensor Noise":
                    level = (item_idx % 5) * 10 + 5  # covers 5, 15, 25 (zoom), 35, 45 (glass)
                    name = f"{suite}_task_{idx}_noise_{level}"
                difficulty = None if (suite == "libero_goal" and item_idx == 0) else ((item_idx % 3) + 1)
                entries.append({
                    "name": name,
                    "category": cat,
                    "difficulty_level": difficulty,
                })
                idx += 1
        classification[suite] = entries
    return classification


def _write_fake_libero_plus_workspace(root, per_category=12):
    lp_root = Path(root) / "tools/libero-plus"
    cls_path = lp_root / "libero/libero/benchmark/task_classification.json"
    cls_path.parent.mkdir(parents=True, exist_ok=True)
    for sub in ("bddl_files", "init_files", "assets"):
        (lp_root / "libero/libero" / sub).mkdir(parents=True, exist_ok=True)
    (Path(root) / "openpi/packages/openpi-client/src").mkdir(parents=True, exist_ok=True)
    cls_path.write_text(json.dumps(_make_synthetic_classification(per_category=per_category)), encoding="utf-8")
    return cls_path


def _create_fake_magick(root):
    magick_usr = Path(root) / "tools/magick/usr"
    (magick_usr / "lib/x86_64-linux-gnu/ImageMagick-6.9.10/modules-Q16/coders").mkdir(parents=True, exist_ok=True)
    (magick_usr / "lib/x86_64-linux-gnu/ImageMagick-6.9.10/modules-Q16/filters").mkdir(parents=True, exist_ok=True)
    (magick_usr / "lib/x86_64-linux-gnu/ImageMagick-6.9.10/config-Q16").mkdir(parents=True, exist_ok=True)
    return magick_usr


def _make_fake_evaluator(mode_log):
    module = types.ModuleType("_fake_libero_plus_evaluator")
    module.__file__ = "/tmp/fake_eval_main.py"

    class Args:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

    class _FakeTask:
        def __init__(self, name):
            self.language = f"{name} view 1"
            self.problem_folder = "libero_spatial"
            self.bddl_file = f"{name}.bddl"

    class _FakeSuite:
        def __init__(self, n_tasks=15, n_inits=1):
            self.n_tasks = n_tasks
            self._n_inits = n_inits

        def get_task(self, idx):
            return _FakeTask(f"task_{idx}")

        def get_task_init_states(self, _idx):
            return [[0.0] for _ in range(self._n_inits)]

    class _FakeEnv:
        def __init__(self, bddl_file_name):
            assert isinstance(bddl_file_name, str), f"Expected str, got {type(bddl_file_name)}"
            assert "_view_" not in bddl_file_name or isinstance(bddl_file_name, str)
            self.language_instruction = "pick up the black bowl"

        def reset(self):
            return {}

        def set_init_state(self, state):
            return state

        def step(self, action):
            return {}, 1.0, True, {}

    def OffScreenRenderEnv(*args, **kwargs):
        clean_args, clean_kwargs = args, kwargs
        mode_log["env_calls"].append((clean_args, clean_kwargs))
        bddl_arg = clean_kwargs.get("bddl_file_name") if "bddl_file_name" in clean_kwargs else clean_args[0]
        return _FakeEnv(bddl_arg)

    def _get_libero_env(task, resolution, seed):
        del resolution, seed
        env = module.OffScreenRenderEnv(bddl_file_name=Path("/tmp") / task.problem_folder / task.bddl_file)
        return env, task.language

    def _eval_libero(args):
        suite = module.benchmark.get_benchmark_dict()[args.task_suite_name]()
        env, desc = module._get_libero_env(suite.get_task(0), 256, args.seed)
        mode_log["prompts"].append(desc)
        inits = suite.get_task_init_states(0)
        for state in inits[: args.num_trials_per_task]:
            env.reset()
            env.set_init_state(state)
            env.step([0.0] * 7)
        if hasattr(module, "imageio"):
            module.imageio.mimwrite(
                Path(args.video_out_path) / ("x_" * 140 + ".mp4"),
                [],
                fps=30,
            )
        import logging

        logging.info("# successes: %d (100.0%%)", args.num_trials_per_task)
        logging.info("Total episodes: %d", args.num_trials_per_task)
        logging.info("Total success rate: 1.0")

    module.Args = Args
    module.OffScreenRenderEnv = OffScreenRenderEnv
    module._get_libero_env = _get_libero_env
    module.benchmark = types.SimpleNamespace(
        get_benchmark_dict=lambda: {"libero_spatial": lambda: _FakeSuite(n_tasks=20, n_inits=1)}
    )
    module._websocket_client_policy = types.SimpleNamespace(WebsocketClientPolicy=object)
    module.imageio = types.SimpleNamespace(mimwrite=lambda uri, *_a, **_kw: mode_log["videos"].append(str(uri)))
    module.eval_libero = _eval_libero
    return module


class LiberoPlusTests(unittest.TestCase):
    def test_eval_modules_python38_ast_compatible(self):
        checked = []
        for folder in (WORKSPACE / "pipeline/eval", WORKSPACE / "pipeline/common"):
            for path in sorted(folder.glob("*.py")):
                source = path.read_text(encoding="utf-8")
                ast.parse(source, filename=str(path), feature_version=(3, 8))
                checked.append(path.name)
        self.assertIn("libero_plus.py", checked)

    def test_cli_help_and_argument_validation(self):
        for module in ("pipeline.eval.eval_libero", "pipeline.eval.eval_worker"):
            proc = subprocess.run(
                [sys.executable, "-B", "-S", "-m", module, "--help"],
                cwd=str(WORKSPACE),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("--benchmark", proc.stdout)
            self.assertIn("--prompt-mode", proc.stdout)

        invalid_invocations = (
            ["eval_libero.py", "--benchmark", "libero", "--perturbations", "Sensor Noise"],
            ["eval_libero.py", "--benchmark", "libero", "--sample-per-category", "5"],
            ["eval_libero.py", "--benchmark", "libero_plus", "--perturbations", "not_a_real_dim"],
            ["eval_libero.py", "--benchmark", "libero_plus", "--sample-per-category", "0"],
            ["eval_libero.py", "--benchmark", "libero_plus", "--task-id", "2", "--sample-per-category", "1"],
        )
        for argv in invalid_invocations:
            with patch.object(sys, "argv", argv), self.assertRaises(SystemExit) as ctx:
                eval_libero.main()
            self.assertEqual(ctx.exception.code, 2, msg=argv)

    def test_default_trials_depend_on_benchmark(self):
        recorded = []

        def fake_dispatch(_parser, args, **_kwargs):
            recorded.append((args.benchmark, args.trials))
            raise RuntimeError("stop-after-dispatch")

        with patch.object(eval_libero, "dispatch_simulation", side_effect=fake_dispatch):
            with patch.object(sys, "argv", ["eval_libero.py", "--suite", "libero_spatial"]):
                with self.assertRaises(RuntimeError):
                    eval_libero.main()
            with patch.object(sys, "argv", ["eval_libero.py", "--benchmark", "libero_plus", "--suite", "libero_spatial"]):
                with self.assertRaises(RuntimeError):
                    eval_libero.main()
        self.assertEqual(recorded, [("libero", 50), ("libero_plus", 1)])

    def test_runtime_dispatch_switches_interpreter_and_magick_env(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            plus_py = ws / "tools/libero-plus-env/bin/python"
            libero_py = ws / "tools/libero-env/bin/python"
            for py_path in (plus_py, libero_py):
                py_path.parent.mkdir(parents=True, exist_ok=True)
                py_path.write_text("#!/bin/sh\n", encoding="utf-8")
                py_path.chmod(0o755)
            _create_fake_magick(ws)

            parser = argparse.ArgumentParser()
            args = argparse.Namespace(render_backend="egl", benchmark="libero_plus")
            with patch.object(sys, "argv", ["eval_libero.py", "--benchmark", "libero_plus", "--render-backend", "egl"]), \
                 patch.object(sys, "version_info", (3, 8, 20, "final", 0)), \
                 patch.object(sys, "prefix", str(ws / "tools/libero-env")), \
                 patch.object(sys, "base_prefix", "/usr"), \
                 patch.object(os, "execve") as mock_execve:
                runtime.dispatch_simulation(parser, args, module="pipeline.eval.eval_libero", workspace=ws)
            exec_target, exec_argv, exec_env = mock_execve.call_args.args
            self.assertEqual(Path(exec_target), plus_py)
            self.assertIn("-m", exec_argv)
            self.assertIn("MAGICK_HOME", exec_env)
            self.assertIn("MAGICK_CODER_MODULE_PATH", exec_env)
            self.assertIn("tools/magick/usr/lib", exec_env["LD_LIBRARY_PATH"])

            # Default --benchmark libero preserves 4-arg _ensure_local_runtime contract.
            args_std = argparse.Namespace(render_backend="osmesa", benchmark="libero")
            with patch.object(runtime, "_ensure_local_runtime") as mock_ensure:
                runtime.dispatch_simulation(parser, args_std, module="pipeline.eval.eval_libero", workspace=ws)
            self.assertEqual(
                mock_ensure.call_args.args,
                (parser, "pipeline.eval.eval_libero", ws, "osmesa"),
            )
            self.assertEqual(mock_ensure.call_args.kwargs, {})

    def test_prepare_simulation_libero_plus_sets_sys_path_zero_and_magick(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            _write_fake_libero_plus_workspace(ws)
            _create_fake_magick(ws)
            clean_env = {"PATH": os.environ.get("PATH", ""), "CUDA_VISIBLE_DEVICES": "0"}
            with patch.object(eval_libero, "WORKSPACE", ws), \
                 patch.object(sys, "version_info", (3, 8, 20, "final", 0)), \
                 patch.object(sys, "path", [str(ws / "openpi/third_party/libero")]), \
                 patch.dict(os.environ, clean_env, clear=True):
                eval_libero.prepare_simulation("egl", benchmark="libero_plus")
                self.assertEqual(sys.path[0], str(ws / "tools/libero-plus"))
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0")
                self.assertEqual(os.environ["MUJOCO_GL"], "egl")
                self.assertTrue((Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml").is_file())
                self.assertIn("MAGICK_HOME", os.environ)

    def test_stratified_sampling_determinism_and_null_difficulty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cls_path = _write_fake_libero_plus_workspace(tmpdir, per_category=10)
            loaded = load_task_classification(tmpdir, cls_path)
            self.assertIsNone(loaded["libero_goal"][0]["difficulty_level"])

            s28 = select_libero_plus_tasks(loaded, SUITES, sample_per_category=1, seed=7)
            self.assertEqual(sum(len(v) for v in s28.values()), 28)

            s280 = select_libero_plus_tasks(loaded, SUITES, sample_per_category=10, seed=7)
            self.assertEqual(sum(len(v) for v in s280.values()), 280)

            s28_repeat = select_libero_plus_tasks(loaded, SUITES, sample_per_category=1, seed=7)
            self.assertEqual(s28, s28_repeat)

            # Selecting only a subset preserves exact same per-(suite, category) sample.
            perts = normalize_perturbations(["noise", "Background Textures"])
            self.assertEqual(perts, ["Sensor Noise", "Background Textures"])
            subset = select_libero_plus_tasks(loaded, ["libero_spatial"], perturbations=perts, sample_per_category=1, seed=7)
            expected_subset = [item for item in s28["libero_spatial"] if item["category"] in perts]
            self.assertEqual(subset["libero_spatial"], expected_subset)

    def test_worker_handles_path_coercion_prompt_modes_and_init_bounds(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mode_log = {"env_calls": [], "prompts": [], "videos": []}
            official = _make_fake_evaluator(mode_log)
            client = types.SimpleNamespace(_host="127.0.0.1", _port=8000, rpc_samples=[], client_pack_s=0.0, rpc_wait_s=0.0)

            for pmode in ("raw", "clean"):
                shard_json = Path(tmpdir) / f"shard_{pmode}.json"
                task = {
                    "shard_id": f"task_14_trials_00_00",
                    "suite": "libero_spatial",
                    "task_id": 14,
                    "trial_indices": [0],
                    "seed": 7,
                    "no_videos": False,
                    "video_dir": str(Path(tmpdir) / f"videos_{pmode}"),
                    "shard_result_path": str(shard_json),
                    "benchmark": "libero_plus",
                    "prompt_mode": pmode,
                    "perturbation": "Sensor Noise",
                    "difficulty_level": 2,
                    "task_name": "task_14_noise_45",
                }
                ack = eval_worker._run_shard(task, official, client, eval_libero.EvaluationLog)
                self.assertEqual(ack["status"], "PASS")
                saved = json.loads(shard_json.read_text(encoding="utf-8"))
                self.assertEqual(saved["benchmark"], "libero_plus")
                self.assertEqual(saved["perturbation"], "Sensor Noise")
                self.assertEqual(saved["step_count"], 1)

            self.assertEqual(mode_log["prompts"], ["task_14 view 1", "pick up the black bowl"])
            self.assertLessEqual(len(Path(mode_log["videos"][0]).name), 180)

            # Bounds check when trial_indices exceeds Objects Layout n_inits=1
            oob_shard = Path(tmpdir) / "shard_oob.json"
            oob_task = {
                "shard_id": "task_00_trials_00_01",
                "suite": "libero_spatial",
                "task_id": 0,
                "trial_indices": [0, 1],
                "seed": 7,
                "no_videos": True,
                "video_dir": str(Path(tmpdir) / "videos_oob"),
                "shard_result_path": str(oob_shard),
                "benchmark": "libero_plus",
            }
            ack_oob = eval_worker._run_shard(oob_task, official, client, eval_libero.EvaluationLog)
            self.assertEqual(ack_oob["status"], "FAIL")
            self.assertIn("out of range", ack_oob["error"])

    def test_lpt_prioritizes_glass_blur_then_zoom_blur(self):
        selected = {
            "libero_spatial": [
                {"task_id": 0, "name": "t0_base", "category": "Objects Layout", "difficulty_level": 1},
                {"task_id": 1, "name": "t1_noise_5", "category": "Sensor Noise", "difficulty_level": 1},
                {"task_id": 2, "name": "t2_noise_25", "category": "Sensor Noise", "difficulty_level": 3},
                {"task_id": 3, "name": "t3_noise_45", "category": "Sensor Noise", "difficulty_level": 5},
            ]
        }
        shards, _step = eval_libero.build_multi_suite_shards(
            ["libero_spatial"],
            trials=1,
            workers=4,
            shard_trials=1,
            schedule="lpt",
            selected_tasks_by_suite=selected,
            benchmark="libero_plus",
        )
        self.assertEqual([item["task_id"] for item in shards], [3, 2, 1, 0])

    def test_multi_suite_libero_plus_aggregation_and_resume_validation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            _write_fake_libero_plus_workspace(ws, per_category=2)
            out_dir = ws / "run_out"

            def fake_popen(cmd, **_kwargs):
                class FakeProc:
                    def __init__(self):
                        self._lines = []
                        self.stdin = self
                        self.stdout = self
                        self._closed = False

                    def write(self, data):
                        payload = json.loads(data)
                        shard_path = Path(payload["shard_result_path"])
                        shard_path.parent.mkdir(parents=True, exist_ok=True)
                        succeeded = 1 if payload["perturbation"] != "Sensor Noise" else 0
                        report = {
                            "status": "PASS",
                            "shard_id": payload["shard_id"],
                            "suite": payload["suite"],
                            "task_id": payload["task_id"],
                            "trial_indices": payload["trial_indices"],
                            "seed": payload["seed"],
                            "benchmark": "libero_plus",
                            "prompt_mode": payload["prompt_mode"],
                            "perturbation": payload["perturbation"],
                            "episodes_completed": 1,
                            "episodes_succeeded": succeeded,
                            "elapsed_seconds": 0.1,
                            "rpc_samples": [make_rpc_sample(5.0, {})],
                            "stage_timing": {"env_init_s": 0.02, "sim_step_render_s": 0.05, "rpc_wait_s": 0.03},
                            "step_count": 10,
                        }
                        shard_path.write_text(json.dumps(report), encoding="utf-8")
                        self._lines.append(
                            json.dumps({
                                "shard_id": payload["shard_id"],
                                "status": "PASS",
                                "episodes_completed": 1,
                                "episodes_succeeded": succeeded,
                                "elapsed_seconds": 0.1,
                            }) + "\n"
                        )

                    def flush(self):
                        pass

                    def close(self):
                        self._closed = True

                    @property
                    def closed(self):
                        return self._closed

                    def readline(self):
                        return self._lines.pop(0) if self._lines else ""

                    def poll(self):
                        return 0 if not self._lines else None

                    def wait(self, timeout=None):
                        del timeout
                        return 0

                return FakeProc()

            args = argparse.Namespace(
                host="127.0.0.1",
                port=8000,
                benchmark="libero_plus",
                suites=["libero_spatial", "libero_goal"],
                suite=None,
                perturbations=None,
                sample_per_category=1,
                prompt_mode="raw",
                schedule="lpt",
                trials=1,
                task_id=None,
                workers=2,
                shard_trials=1,
                resume=False,
                no_videos=True,
                shard_timeout_s=60.0,
                seed=7,
                render_backend="egl",
                output_dir=out_dir,
            )
            with patch.object(eval_libero, "WORKSPACE", ws), \
                 patch.object(eval_libero, "read_server_metadata", return_value={"pipeline": "pi05_libero"}), \
                 patch.object(eval_libero.subprocess, "Popen", side_effect=fake_popen):
                eval_libero.run_multi_suite_evaluation(args, out_dir)

            root_res = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(root_res["status"], "PASS")
            self.assertEqual(root_res["benchmark"], "libero_plus")
            self.assertEqual(root_res["episodes_completed"], 14)
            self.assertEqual(root_res["perturbation_results"]["Sensor Noise"]["success_rate"], 0.0)
            self.assertEqual(root_res["perturbation_results"]["Objects Layout"]["success_rate"], 1.0)
            self.assertIn("libero_spatial", root_res["suite_results"])
            self.assertIn("libero_goal", root_res["suite_results"])

            # Delete 2 shards and resume: should resume 12 and execute 2.
            spatial_shards = sorted((out_dir / "libero_spatial/shards").glob("*.json"))
            goal_shards = sorted((out_dir / "libero_goal/shards").glob("*.json"))
            spatial_shards[0].unlink()
            goal_shards[0].unlink()
            args.resume = True
            with patch.object(eval_libero, "WORKSPACE", ws), \
                 patch.object(eval_libero, "read_server_metadata", return_value={"pipeline": "pi05_libero"}), \
                 patch.object(eval_libero.subprocess, "Popen", side_effect=fake_popen):
                eval_libero.run_multi_suite_evaluation(args, out_dir)
            resumed_res = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(resumed_res["shards_summary"]["resumed"], 12)
            self.assertEqual(resumed_res["shards_summary"]["executed"], 2)

            # Changing prompt_mode during --resume must fail cleanly.
            args.prompt_mode = "clean"
            with patch.object(eval_libero, "WORKSPACE", ws), \
                 patch.object(eval_libero, "read_server_metadata", return_value={"pipeline": "pi05_libero"}):
                with self.assertRaises(ValueError):
                    eval_libero.run_multi_suite_evaluation(args, out_dir)

    def test_install_numba_noise_kernels_patch_idempotent_and_disable_env(self):
        import numpy as np

        fake_mod = types.ModuleType("_fake_env_wrapper")
        fake_mod.gaussian = lambda arr, sigma=1.0, channel_axis=-1: np.asarray(arr, dtype=np.float64)
        orig_glass = lambda x, severity=1: x
        orig_zoom = lambda x, severity=1: x
        fake_mod.glass_blur = orig_glass
        fake_mod.zoom_blur = orig_zoom

        with patch.dict(os.environ, {NUMBA_NOISE_DISABLE_ENV: "1"}, clear=False):
            self.assertFalse(install_numba_noise_kernels(fake_mod))
        self.assertIs(fake_mod.glass_blur, orig_glass)

        real_import = __import__

        def fail_numba_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "numba":
                raise ImportError("no numba")
            return real_import(name, globals, locals, fromlist, level)

        with patch("pipeline.eval.libero_plus._NUMBA_NOISE_KERNELS", {}), \
             patch("builtins.__import__", side_effect=fail_numba_import):
            self.assertFalse(install_numba_noise_kernels(fake_mod))
        self.assertIs(fake_mod.glass_blur, orig_glass)

        with patch.dict(os.environ, {NUMBA_NOISE_DISABLE_ENV: "0"}, clear=False):
            self.assertTrue(install_numba_noise_kernels(fake_mod))
            patched_glass = fake_mod.glass_blur
            patched_zoom = fake_mod.zoom_blur
            self.assertIsNot(patched_glass, orig_glass)
            self.assertIsNot(patched_zoom, orig_zoom)
            self.assertIs(fake_mod._openpi_orig_glass_blur, orig_glass)
            self.assertIs(fake_mod._openpi_orig_zoom_blur, orig_zoom)
            self.assertTrue(install_numba_noise_kernels(fake_mod))
            self.assertIs(fake_mod.glass_blur, patched_glass)

    def test_numba_noise_kernels_bitwise_equivalence(self):
        import numpy as np
        from scipy.ndimage import gaussian_filter, zoom as scizoom

        def gaussian_fn(arr, sigma=1.0, channel_axis=-1):
            del channel_axis
            return gaussian_filter(arr, sigma=(sigma, sigma, 0))

        def upstream_glass_blur(x, severity=1):
            c = [
                (0.5, 1, 3), (0.7, 1, 3), (0.9, 2, 3), (1.0, 2, 2), (1.1, 3, 2),
                (1.3, 3, 2), (1.5, 4, 2), (1.8, 4, 2), (2.2, 5, 1), (2.5, 5, 1),
            ][severity - 1]
            arr = np.uint8(gaussian_fn(np.array(x) / 255.0, sigma=c[0], channel_axis=-1) * 255)
            height_x, weight_x = arr.shape[0], arr.shape[1]
            for _ in range(c[2]):
                for h in range(height_x - c[1], c[1], -1):
                    for w in range(weight_x - c[1], c[1], -1):
                        dx, dy = np.random.randint(-c[1], c[1], size=(2,))
                        h_prime, w_prime = h + dy, w + dx
                        arr[h, w], arr[h_prime, w_prime] = arr[h_prime, w_prime], arr[h, w]
            return np.clip(gaussian_fn(arr / 255.0, sigma=c[0], channel_axis=-1), 0, 1) * 255

        def upstream_zoom_blur(x, severity=1):
            c = [
                np.arange(1, 1.11, 0.01),
                np.arange(1, 1.16, 0.01),
                np.arange(1, 1.21, 0.02),
                np.arange(1, 1.26, 0.02),
                np.arange(1, 1.31, 0.03),
                np.arange(1, 1.36, 0.01),
                np.arange(1, 1.41, 0.01),
                np.arange(1, 1.46, 0.02),
                np.arange(1, 1.51, 0.02),
                np.arange(1, 1.56, 0.03),
            ][severity - 1]
            arr = (np.array(x) / 255.0).astype(np.float32)
            out = np.zeros_like(arr)
            h = arr.shape[0]
            for zf in c:
                ch = int(np.ceil(h / float(zf)))
                top = (h - ch) // 2
                zoomed = scizoom(arr[top:top + ch, top:top + ch], (zf, zf, 1), order=1)
                trim_top = (zoomed.shape[0] - h) // 2
                out += zoomed[trim_top:trim_top + h, trim_top:trim_top + h]
            arr = (arr + out) / (len(c) + 1)
            return np.clip(arr, 0, 1) * 255

        fake_mod = types.ModuleType("_fake_equiv_wrapper")
        fake_mod.gaussian = gaussian_fn
        fake_mod.glass_blur = upstream_glass_blur
        fake_mod.zoom_blur = upstream_zoom_blur
        self.assertTrue(install_numba_noise_kernels(fake_mod))

        rng = np.random.default_rng(7)
        img64 = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        for sev in range(1, 11):
            np.random.seed(2000 + sev)
            ref_g = upstream_glass_blur(img64, severity=sev)
            st_ref = np.random.get_state()

            np.random.seed(2000 + sev)
            got_g = fake_mod.glass_blur(img64, severity=sev)
            st_got = np.random.get_state()

            self.assertTrue(np.array_equal(ref_g, got_g), msg=f"glass_blur mismatch at severity={sev}")
            self.assertEqual(st_ref[0], st_got[0])
            self.assertTrue(np.array_equal(st_ref[1], st_got[1]))
            self.assertEqual(st_ref[2:], st_got[2:])

            ref_z = upstream_zoom_blur(img64, severity=sev)
            got_z = fake_mod.zoom_blur(img64, severity=sev)
            self.assertLessEqual(float(np.max(np.abs(ref_z - got_z))), 1e-4, msg=f"zoom_blur 64 mismatch sev={sev}")
            self.assertTrue(
                np.array_equal(np.uint8(ref_z), np.uint8(got_z)),
                msg=f"zoom_blur 64 uint8 mismatch sev={sev}",
            )

        img256 = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
        for sev in range(1, 11):
            ref_z256 = upstream_zoom_blur(img256, severity=sev)
            got_z256 = fake_mod.zoom_blur(img256, severity=sev)
            self.assertEqual(float(np.max(np.abs(ref_z256 - got_z256))), 0.0, msg=f"zoom_blur 256 mismatch sev={sev}")

    def test_worker_detects_mujoco_instability_stderr_and_truncation_counts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            stderr_log = root / "worker_0.log"
            stderr_log.write_text("earlier benign line\n", encoding="utf-8")

            mode_log = {"env_calls": [], "prompts": [], "videos": []}
            official = _make_fake_evaluator(mode_log)
            orig_eval = official.eval_libero

            def unstable_eval(args):
                with open(stderr_log, "a", encoding="utf-8") as fh:
                    fh.write("WARNING: Nan, Inf or huge value in CTRL at ACTUATOR 0. The simulation is unstable.\n")
                return orig_eval(args)

            official.eval_libero = unstable_eval
            client = types.SimpleNamespace(
                _host="127.0.0.1",
                _port=8000,
                rpc_samples=[],
                client_pack_s=0.0,
                rpc_wait_s=0.0,
                prompt_truncations=2,
            )
            shard_json = root / "shard_unstable.json"
            task = {
                "shard_id": "task_00_trials_00_00",
                "suite": "libero_spatial",
                "task_id": 0,
                "trial_indices": [0],
                "seed": 7,
                "replan_steps": 10,
                "no_videos": True,
                "video_dir": str(root / "videos_u"),
                "shard_result_path": str(shard_json),
                "benchmark": "libero_plus",
                "prompt_mode": "raw",
            }
            ack = eval_worker._run_shard(
                task,
                official,
                client,
                eval_libero.EvaluationLog,
                stderr_log_path=stderr_log,
            )
            self.assertEqual(ack["status"], "FAIL")
            self.assertIn("MuJoCo simulation instability detected", ack["error"])
            saved = json.loads(shard_json.read_text(encoding="utf-8"))
            self.assertEqual(saved["replan_steps"], 10)
            self.assertEqual(saved["status"], "FAIL")

            # Verify truncation telemetry counts from _ReconnectingTimedClient flow into shard report.
            class _TruncatingInner:
                def __init__(self, _h, _p):
                    pass

                def infer(self, _obs):
                    return {
                        "actions": [[0.0] * 7] * 10,
                        "server_timing": {"infer_ms": 8.0, "prompt_truncated": True, "prompt_token_len": 60},
                    }

            recon = eval_worker._ReconnectingTimedClient(_TruncatingInner, "127.0.0.1", 8000)

            def eval_with_client(args):
                recon.infer({})
                return orig_eval(args)

            official.eval_libero = eval_with_client
            stderr_clean = root / "worker_clean.log"
            stderr_clean.write_text("", encoding="utf-8")
            shard_clean = root / "shard_clean.json"
            task_clean = {**task, "shard_result_path": str(shard_clean)}
            ack_clean = eval_worker._run_shard(
                task_clean,
                official,
                recon,
                eval_libero.EvaluationLog,
                stderr_log_path=stderr_clean,
            )
            self.assertEqual(ack_clean["status"], "PASS")
            self.assertEqual(ack_clean["prompt_truncations"], 1)
            self.assertEqual(json.loads(shard_clean.read_text(encoding="utf-8"))["prompt_truncations"], 1)

    def test_single_gpu_runner_syntax_and_dry_run_presets(self):
        script = WORKSPACE / "scripts/run_eval_single_gpu.sh"
        self.assertTrue(script.is_file())
        syntax = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        self.assertEqual(syntax.returncode, 0, msg=syntax.stderr)

        for preset, expected_fragments in (
            ("l1-libero", ["--benchmark libero", "--suite libero_spatial", "--trials 5", "--replan-steps 5"]),
            ("l1-plus", ["--benchmark libero_plus", "--sample-per-category 1", "--replan-steps 10"]),
            ("l2-dev", ["--benchmark libero_plus", "--sample-per-category 5", "--replan-steps 10"]),
            ("l3-libero", ["--benchmark libero", "--suites libero_spatial libero_object libero_goal libero_10", "--trials 50"]),
        ):
            with self.subTest(preset=preset):
                proc = subprocess.run(
                    [
                        "bash",
                        str(script),
                        "--preset",
                        preset,
                        "--checkpoint",
                        "openpi_cache/openpi-assets/checkpoints/pi05_libero",
                        "--output-dir",
                        "/tmp/test_dry_out",
                        "--dry-run",
                    ],
                    cwd=str(WORKSPACE),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertIn(f"XDG_CACHE_HOME={WORKSPACE / '.cache'}", proc.stdout)
                self.assertIn(f"CUDA_CACHE_PATH={WORKSPACE / '.cache/nv/ComputeCache'}", proc.stdout)
                self.assertIn("--memory-fraction 0.60", proc.stdout)
                self.assertNotIn("--merge-lora", proc.stdout)
                self.assertIn("--max-batch-size 4", proc.stdout)
                self.assertIn("--fast-max-token-len 80", proc.stdout)
                self.assertIn("--render-backend egl", proc.stdout)
                for fragment in expected_fragments:
                    self.assertIn(fragment, proc.stdout)

        with_merge = subprocess.run(
            [
                "bash",
                str(script),
                "--preset",
                "l1-libero",
                "--merge-lora",
                "--checkpoint",
                "openpi_cache/openpi-assets/checkpoints/pi05_libero",
                "--output-dir",
                "/tmp/test_dry_out_merge",
                "--dry-run",
            ],
            cwd=str(WORKSPACE),
            capture_output=True,
            text=True,
        )
        self.assertEqual(with_merge.returncode, 0, msg=with_merge.stderr)
        self.assertIn("--merge-lora", with_merge.stdout)

        no_merge = subprocess.run(
            [
                "bash",
                str(script),
                "--preset",
                "l1-libero",
                "--merge-lora",
                "--no-merge-lora",
                "--checkpoint",
                "openpi_cache/openpi-assets/checkpoints/pi05_libero",
                "--output-dir",
                "/tmp/test_dry_out_nomerge",
                "--dry-run",
            ],
            cwd=str(WORKSPACE),
            capture_output=True,
            text=True,
        )
        self.assertEqual(no_merge.returncode, 0, msg=no_merge.stderr)
        self.assertNotIn("--merge-lora", no_merge.stdout)


if __name__ == "__main__":
    unittest.main()
