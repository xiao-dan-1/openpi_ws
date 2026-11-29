"""Unit tests for LIBERO L0/L1 benchmark tools and shared RPC metrics."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from pipeline.common import metrics
from pipeline.eval import benchmark_l1
from pipeline.inference import benchmark_policy


class MetricsTests(unittest.TestCase):
    def test_summarize_latencies_empty_and_populated(self):
        self.assertIsNone(metrics.summarize_latencies([]))
        summary = metrics.summarize_latencies([10.0, 20.0, 30.0, 40.0])
        self.assertEqual(summary["count"], 4)
        self.assertEqual(summary["mean"], 25.0)
        self.assertEqual(summary["p50"], 25.0)
        self.assertEqual(summary["max"], 40.0)
        self.assertGreater(summary["p95"], 35.0)
        self.assertGreaterEqual(summary["p99"], summary["p95"])

    def test_summarize_rpc_samples_handles_missing_and_clamps_overhead(self):
        summary = metrics.summarize_rpc_samples([
            [30.0, 10.0],
            [8.0, 12.0],
            [25.0, None],
        ])
        self.assertEqual(summary["requests"], 3)
        self.assertEqual(summary["client_rtt_ms"]["count"], 3)
        self.assertEqual(summary["server_infer_ms"]["count"], 2)
        self.assertIsNone(summary["queue_wait_ms"])
        self.assertIsNone(summary["server_non_model_ms"])
        self.assertEqual(summary["wire_overhead_ms"]["count"], 2)
        self.assertEqual(summary["network_overhead_ms"]["p50"], 10.0)
        self.assertEqual(summary["network_overhead_ms"]["max"], 20.0)
        self.assertNotIn("batch_stats", summary)

    def test_summarize_rpc_samples_computes_unbiased_per_batch_and_5seg_stats(self):
        # Simulate two GPU forward passes:
        # Batch 1: bucket=2, actual=2 (2 request samples)
        # Batch 2: bucket=1, actual=1 (1 request sample)
        # True per-batch averages across 2 batches: avg_batch_size=1.5, avg_padded=1.5, fill_rate=1.0
        # Add 1 more Batch 3: bucket=4, actual=2 (2 request samples)
        # Across 3 forward calls: avg_batch_size=(2+1+2)/3=1.667, avg_padded=(2+1+4)/3=2.333, fill_rate=5/7=0.714
        samples = [
            metrics.make_rpc_sample(100.0, {"server_timing": {
                "infer_ms": 80.0, "preprocess_h2d_ms": 4.0, "postprocess_ms": 1.0,
                "queue_wait_ms": 2.0, "batch_id": 1, "batch_size": 2, "padded_batch_size": 2,
            }}),
            metrics.make_rpc_sample(102.0, {"server_timing": {
                "infer_ms": 80.0, "preprocess_h2d_ms": 4.0, "postprocess_ms": 1.0,
                "queue_wait_ms": 4.0, "batch_id": 1, "batch_size": 2, "padded_batch_size": 2,
            }}),
            metrics.make_rpc_sample(90.0, {"server_timing": {
                "infer_ms": 70.0, "preprocess_h2d_ms": 3.0, "postprocess_ms": 1.0,
                "queue_wait_ms": 1.0, "batch_id": 2, "batch_size": 1, "padded_batch_size": 1,
            }}),
            metrics.make_rpc_sample(140.0, {"server_timing": {
                "infer_ms": 110.0, "preprocess_h2d_ms": 5.0, "postprocess_ms": 1.0,
                "queue_wait_ms": 3.0, "batch_id": 3, "batch_size": 2, "padded_batch_size": 4,
            }}),
            metrics.make_rpc_sample(141.0, {"server_timing": {
                "infer_ms": 110.0, "preprocess_h2d_ms": 5.0, "postprocess_ms": 1.0,
                "queue_wait_ms": 4.0, "batch_id": 3, "batch_size": 2, "padded_batch_size": 4,
            }}),
        ]
        summary = metrics.summarize_rpc_samples(samples)
        self.assertEqual(summary["requests"], 5)
        self.assertEqual(summary["queue_wait_ms"]["p50"], 3.0)
        self.assertEqual(summary["server_non_model_ms"]["p50"], 5.0)
        # Sorted wire overheads: [13.0, 13.0, 15.0, 21.0, 21.0] -> p50=15.0
        self.assertEqual(summary["wire_overhead_ms"]["p50"], 15.0)
        self.assertEqual(summary["batch_stats"], {
            "samples": 5,
            "est_forward_calls": 3.0,
            "avg_batch_size": 1.667,
            "avg_padded_batch_size": 2.333,
            "fill_rate": 0.714,
            "bucket_forward_calls": {"1": 1.0, "2": 1.0, "4": 1.0},
            "bucket_request_counts": {"1": 1, "2": 2, "4": 2},
            "bucket_counts": {"1": 1, "2": 2, "4": 2},
        })


class BenchmarkPolicyTests(unittest.TestCase):
    def test_synthetic_concurrency_sweep_and_equivalence_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ref_path = root / "ref.json"
            report_path = root / "bench.json"

            class FakeClient:
                def __init__(self, host, port):
                    self.host = host
                    self.port = port

                def infer(self, obs):
                    val = float(obs["observation/state"][0])
                    return {
                        "actions": np.full((10, 7), val, dtype=np.float32),
                        "server_timing": {"infer_ms": 5.0},
                    }

                def close(self):
                    return None

            class ShiftedClient(FakeClient):
                def infer(self, obs):
                    val = float(obs["observation/state"][0]) + 0.05
                    return {
                        "actions": np.full((10, 7), val, dtype=np.float32),
                        "server_timing": {"infer_ms": 5.0},
                    }

            with mock.patch("openpi_client.websocket_client_policy.WebsocketClientPolicy", FakeClient), \
                 mock.patch.object(benchmark_policy, "read_server_metadata", return_value={"pipeline": {"step": 29999}}), \
                 contextlib.redirect_stdout(io.StringIO()):
                benchmark_policy.main([
                    "--synthetic", "--concurrency", "1", "2", "--requests-per-level", "4",
                    "--warmup", "1", "--save-reference", str(ref_path), "--output", str(report_path),
                ])

            saved = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "PASS")
            self.assertEqual(saved["sample_source"], "synthetic")
            self.assertGreater(saved["payload_bytes"], 0)
            self.assertEqual([lvl["concurrency"] for lvl in saved["levels"]], [1, 2])
            self.assertEqual(saved["levels"][0]["rpc_timing"]["requests"], 4)
            self.assertEqual(saved["equivalence"]["mode"], "save")
            self.assertEqual(saved["equivalence"]["status"], "PASS")

            compare_ok = root / "compare_ok.json"
            with mock.patch("openpi_client.websocket_client_policy.WebsocketClientPolicy", FakeClient), \
                 mock.patch.object(benchmark_policy, "read_server_metadata", return_value={"pipeline": {"step": 29999}}), \
                 contextlib.redirect_stdout(io.StringIO()):
                benchmark_policy.main([
                    "--synthetic", "--concurrency", "1", "--requests-per-level", "2",
                    "--warmup", "0", "--compare-reference", str(ref_path), "--output", str(compare_ok),
                ])
            ok_report = json.loads(compare_ok.read_text(encoding="utf-8"))
            self.assertEqual(ok_report["equivalence"]["status"], "PASS")
            self.assertEqual(ok_report["equivalence"]["max_abs_diff"], 0.0)

            compare_fail = root / "compare_fail.json"
            with mock.patch("openpi_client.websocket_client_policy.WebsocketClientPolicy", ShiftedClient), \
                 mock.patch.object(benchmark_policy, "read_server_metadata", return_value={"pipeline": {"step": 29999}}), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 self.assertRaisesRegex(RuntimeError, "Equivalence check failed"):
                benchmark_policy.main([
                    "--synthetic", "--concurrency", "1", "--requests-per-level", "2",
                    "--warmup", "0", "--compare-reference", str(ref_path),
                    "--equiv-tolerance", "1e-4", "--output", str(compare_fail),
                ])
            fail_report = json.loads(compare_fail.read_text(encoding="utf-8"))
            self.assertEqual(fail_report["status"], "FAIL")
            self.assertEqual(fail_report["equivalence"]["status"], "FAIL")
            self.assertAlmostEqual(fail_report["equivalence"]["max_abs_diff"], 0.05, places=5)


class BenchmarkL1Tests(unittest.TestCase):
    def test_full_run_and_compare_speedup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline_path = root / "baseline.json"
            baseline_path.write_text(json.dumps({
                "label": "baseline_v0",
                "total_wall_seconds": 100.0,
                "slices": {
                    "l1_main": {
                        "elapsed_seconds": 60.0,
                        "rpc_timing": {
                            "client_rtt_ms": {"p50": 400.0},
                            "server_infer_ms": {"p50": 150.0},
                            "network_overhead_ms": {"p50": 250.0},
                        },
                    },
                    "l1_long": {
                        "elapsed_seconds": 40.0,
                        "rpc_timing": {
                            "client_rtt_ms": {"p50": 420.0},
                            "server_infer_ms": {"p50": 155.0},
                            "network_overhead_ms": {"p50": 265.0},
                        },
                    },
                },
            }), encoding="utf-8")

            out_dir = root / "l1_run"
            seen_cmds = []

            def fake_run(cmd, cwd=None, check=False):
                seen_cmds.append(cmd)
                slice_dir = Path(cmd[cmd.index("--output-dir") + 1])
                self.assertFalse(slice_dir.exists())
                slice_dir.mkdir(parents=True)
                is_long = "--task-id" in cmd
                payload = {
                    "status": "PASS",
                    "server_metadata": {"pipeline": {"checkpoint_step": 29999}},
                    "episodes_completed": 2 if is_long else 10,
                    "episodes_succeeded": 2 if is_long else 9,
                    "task_success_rate": 1.0 if is_long else 0.9,
                    "elapsed_seconds": 20.0 if is_long else 30.0,
                    "rpc_timing": {
                        "requests": 180 if is_long else 240,
                        "client_rtt_ms": {"p50": 200.0},
                        "server_infer_ms": {"p50": 140.0},
                        "network_overhead_ms": {"p50": 60.0},
                    },
                }
                (slice_dir / "result.json").write_text(json.dumps(payload), encoding="utf-8")
                return SimpleNamespace(returncode=0)

            with mock.patch.object(benchmark_l1.subprocess, "run", side_effect=fake_run), \
                 contextlib.redirect_stdout(io.StringIO()):
                benchmark_l1.main([
                    "--host", "10.110.230.112", "--port", "8000",
                    "--workers", "4", "--no-videos", "--docker", "--render-backend", "egl",
                    "--label", "egl_w4", "--compare", str(baseline_path),
                    "--output-dir", str(out_dir),
                ])

            self.assertEqual(len(seen_cmds), 2)
            self.assertIn("--workers", seen_cmds[0])
            self.assertEqual(seen_cmds[1][seen_cmds[1].index("--workers") + 1], "2")
            self.assertIn("--docker", seen_cmds[0])
            self.assertIn("--no-videos", seen_cmds[0])

            report = json.loads((out_dir / "l1_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["total_episodes"], 12)
            self.assertEqual(report["total_rpc_requests"], 420)
            self.assertEqual(report["slices"]["l1_main"]["elapsed_seconds"], 30.0)
            self.assertEqual(report["slices"]["l1_long"]["elapsed_seconds"], 20.0)
            self.assertEqual(report["comparison"]["baseline_label"], "baseline_v0")
            self.assertEqual(report["comparison"]["slices"]["l1_main"]["speedup"], 2.0)
            self.assertEqual(report["comparison"]["slices"]["l1_main"]["rpc_rtt_p50_delta_ms"], -200.0)
            self.assertEqual(report["comparison"]["slices"]["l1_main"]["network_overhead_p50_delta_ms"], -190.0)

    def test_main_only_and_slice_failure_propagation(self):
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "l1_fail"

            def fake_fail(cmd, cwd=None, check=False):
                return SimpleNamespace(returncode=1)

            with mock.patch.object(benchmark_l1.subprocess, "run", side_effect=fake_fail), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 self.assertRaisesRegex(RuntimeError, "L1 slice l1_main failed"):
                benchmark_l1.main(["--main-only", "--output-dir", str(out_dir)])

            report = json.loads((out_dir / "l1_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(list(report["slices"].keys()), ["l1_main"])
            self.assertEqual(report["slices"]["l1_main"]["returncode"], 1)


if __name__ == "__main__":
    unittest.main()
