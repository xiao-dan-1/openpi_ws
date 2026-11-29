"""Run the fixed L1 golden proxy LIBERO baseline and report speed/latency deltas."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from pipeline.common.config import WORKSPACE
from pipeline.common.reporting import artifact_directory, emit_report
from pipeline.eval.runtime import add_runtime_arguments


def _build_slices(args):
    slices = [
        {
            "name": "l1_main",
            "suite": "libero_spatial",
            "task_id": None,
            "trials": 1,
            "workers": args.workers,
        }
    ]
    if not args.main_only:
        slices.append(
            {
                "name": "l1_long",
                "suite": "libero_10",
                "task_id": 8,
                "trials": 2,
                "workers": min(args.workers, 2),
            }
        )
    return slices


def _build_eval_command(args, slice_spec, slice_dir):
    cmd = [
        sys.executable, "-B", "-u", "-m", "pipeline.eval.eval_libero",
        "--host", args.host,
        "--port", str(args.port),
        "--suite", slice_spec["suite"],
        "--trials", str(slice_spec["trials"]),
        "--seed", str(args.seed),
        "--output-dir", str(slice_dir),
    ]
    if slice_spec["task_id"] is not None:
        cmd += ["--task-id", str(slice_spec["task_id"])]
    if slice_spec["workers"] > 1:
        cmd += ["--workers", str(slice_spec["workers"])]
    if args.no_videos:
        cmd.append("--no-videos")
    if args.render_backend is not None:
        cmd += ["--render-backend", args.render_backend]
    if args.docker:
        cmd.append("--docker")
    if args.image is not None:
        cmd += ["--image", args.image]
    return cmd


def _metric_p50(slice_entry, metric_name):
    rpc = slice_entry.get("rpc_timing")
    if not isinstance(rpc, dict):
        return None
    bucket = rpc.get(metric_name)
    if not isinstance(bucket, dict):
        return None
    return bucket.get("p50")


def _compute_comparison(baseline, current):
    base_wall = baseline.get("total_wall_seconds")
    curr_wall = current.get("total_wall_seconds")
    wall_speedup = None
    if isinstance(base_wall, (int, float)) and isinstance(curr_wall, (int, float)) and curr_wall > 0:
        wall_speedup = round(float(base_wall) / float(curr_wall), 3)

    slice_diffs = {}
    base_slices = baseline.get("slices", {})
    curr_slices = current.get("slices", {})
    for name, curr_slice in curr_slices.items():
        base_slice = base_slices.get(name)
        if not isinstance(base_slice, dict):
            continue
        base_sec = base_slice.get("elapsed_seconds")
        curr_sec = curr_slice.get("elapsed_seconds")
        speedup = None
        if isinstance(base_sec, (int, float)) and isinstance(curr_sec, (int, float)) and curr_sec > 0:
            speedup = round(float(base_sec) / float(curr_sec), 3)
        entry = {
            "baseline_seconds": base_sec,
            "current_seconds": curr_sec,
            "speedup": speedup,
        }
        for field, delta_key in (
            ("client_rtt_ms", "rpc_rtt_p50_delta_ms"),
            ("server_infer_ms", "server_infer_p50_delta_ms"),
            ("network_overhead_ms", "network_overhead_p50_delta_ms"),
        ):
            b_val = _metric_p50(base_slice, field)
            c_val = _metric_p50(curr_slice, field)
            if isinstance(b_val, (int, float)) and isinstance(c_val, (int, float)):
                entry[delta_key] = round(float(c_val) - float(b_val), 3)
        slice_diffs[name] = entry

    return {
        "baseline_label": baseline.get("label"),
        "baseline_wall_seconds": base_wall,
        "current_wall_seconds": curr_wall,
        "wall_speedup": wall_speedup,
        "slices": slice_diffs,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--workers", type=int, default=1,
                        help="Task worker processes for l1_main (default: %(default)s)")
    parser.add_argument("--no-videos", action="store_true",
                        help="Skip MP4 rollout video encoding")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--main-only", action="store_true",
                        help="Only run l1_main (libero_spatial, 10 tasks x 1 trial)")
    parser.add_argument("--label", default="baseline",
                        help="Label recorded in the report (e.g. baseline_v0, egl_w8)")
    parser.add_argument("--compare", type=Path,
                        help="Optional previous L1 report JSON to compute speedups")
    add_runtime_arguments(parser)
    parser.add_argument("--output-dir", type=Path,
                        help="Optionally persist slice artifacts and l1_report.json")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535 or args.workers < 1:
        parser.error("--port must be in 1..65535 and --workers must be >= 1")
    if args.compare is not None and not args.compare.is_file():
        parser.error(f"Baseline report not found: {args.compare}")
    return args


def main(argv=None):
    args = parse_args(argv)
    baseline = json.loads(args.compare.read_text(encoding="utf-8")) if args.compare is not None else None
    slices_spec = _build_slices(args)

    with artifact_directory(args.output_dir) as output:
        started = time.monotonic()
        report = {
            "status": "FAIL",
            "label": args.label,
            "host": args.host,
            "port": args.port,
            "seed": args.seed,
            "workers": args.workers,
            "no_videos": args.no_videos,
            "main_only": args.main_only,
            "render_backend": args.render_backend,
            "docker": bool(args.docker or args.image is not None),
            "output_dir": str(output) if args.output_dir is not None else None,
            "server_metadata": None,
            "slices": {},
        }
        try:
            for spec in slices_spec:
                slice_dir = output / spec["name"]
                cmd = _build_eval_command(args, spec, slice_dir)
                slice_started = time.monotonic()
                completed = subprocess.run(cmd, cwd=str(WORKSPACE), check=False)
                wall_elapsed = round(time.monotonic() - slice_started, 3)
                result_path = slice_dir / "result.json"
                if result_path.is_file():
                    slice_report = json.loads(result_path.read_text(encoding="utf-8"))
                else:
                    slice_report = {"status": "FAIL", "error": f"Missing result.json (returncode={completed.returncode})"}

                slice_elapsed = slice_report.get("elapsed_seconds")
                if not isinstance(slice_elapsed, (int, float)):
                    slice_elapsed = wall_elapsed
                episodes_completed = slice_report.get("episodes_completed", 0) or 0
                episodes_per_min = slice_report.get("episodes_per_min")
                if episodes_per_min is None and isinstance(slice_elapsed, (int, float)) and slice_elapsed > 0:
                    episodes_per_min = round(episodes_completed / (slice_elapsed / 60.0), 3)

                entry = {
                    "status": slice_report.get("status", "FAIL"),
                    "returncode": completed.returncode,
                    "suite": spec["suite"],
                    "task_id": spec["task_id"],
                    "trials_per_task": spec["trials"],
                    "workers": spec["workers"],
                    "episodes_completed": episodes_completed,
                    "episodes_succeeded": slice_report.get("episodes_succeeded"),
                    "task_success_rate": slice_report.get("task_success_rate"),
                    "elapsed_seconds": slice_elapsed,
                    "wall_seconds": wall_elapsed,
                    "episodes_per_min": episodes_per_min,
                    "rpc_timing": slice_report.get("rpc_timing"),
                }
                if slice_report.get("stage_timing") is not None:
                    entry["stage_timing"] = slice_report.get("stage_timing")
                if slice_report.get("error"):
                    entry["error"] = slice_report["error"]
                report["slices"][spec["name"]] = entry
                if report["server_metadata"] is None and slice_report.get("server_metadata") is not None:
                    report["server_metadata"] = slice_report["server_metadata"]
                if completed.returncode != 0 or entry["status"] != "PASS":
                    raise RuntimeError(f"L1 slice {spec['name']} failed (returncode={completed.returncode})")

            total_wall = round(time.monotonic() - started, 3)
            total_episodes = sum(item["episodes_completed"] for item in report["slices"].values())
            total_rpc_requests = sum(
                (item.get("rpc_timing") or {}).get("requests", 0)
                for item in report["slices"].values()
            )
            report.update(
                status="PASS",
                total_wall_seconds=total_wall,
                total_episodes=total_episodes,
                episodes_per_min=round(total_episodes / (total_wall / 60.0), 3) if total_wall > 0 else None,
                total_rpc_requests=total_rpc_requests,
            )
            if baseline is not None:
                report["comparison"] = _compute_comparison(baseline, report)
        except Exception as error:
            report["total_wall_seconds"] = round(time.monotonic() - started, 3)
            report["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            emit_report(report, output / "l1_report.json" if args.output_dir is not None else None)


if __name__ == "__main__":
    main()
