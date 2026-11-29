"""L0 policy-server concurrency micro-benchmark and numerical equivalence gate."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import time

from pipeline.common.metrics import extract_server_infer_ms, summarize_rpc_samples
from pipeline.common.reporting import emit_report
from pipeline.inference.policy_rpc import prepare_client, read_server_metadata

EXPECTED_ACTION_SHAPE = (10, 7)


def _synthetic_observations(count=3):
    import numpy as np

    rng = np.random.default_rng(7)
    prompts = (
        "pick up the black bowl between the plate and the ramekin and place it on the plate",
        "put both moka pots on the stove",
        "open the middle drawer of the cabinet",
    )
    items = []
    for index in range(count):
        items.append({
            "episode": index,
            "frame": 0,
            "request": {
                "observation/state": rng.uniform(-1.0, 1.0, size=(8,)).astype(np.float32),
                "observation/image": rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8),
                "observation/wrist_image": rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8),
                "prompt": prompts[index % len(prompts)],
            },
        })
    return items


def _load_observations(episodes, synthetic):
    if synthetic:
        return _synthetic_observations(max(1, len(episodes)))
    from pipeline.inference.check_policy import sample_requests

    return [
        {"episode": episode, "frame": frame, "request": request}
        for episode, frame, request in sample_requests(episodes)
    ]


def _validate_actions(response):
    import numpy as np

    actions = np.asarray(response["actions"], dtype=np.float32)
    if actions.shape != EXPECTED_ACTION_SHAPE or not np.isfinite(actions).all():
        raise ValueError(f"Invalid policy actions: shape={actions.shape}, expected={EXPECTED_ACTION_SHAPE}")
    return actions


def _close_client(client):
    close_fn = getattr(client, "close", None)
    if callable(close_fn):
        close_fn()
        return
    ws = getattr(client, "_ws", None)
    ws_close = getattr(ws, "close", None)
    if callable(ws_close):
        ws_close()


def _run_equivalence_pass(host, port, observations, save_path, compare_path, tolerance, server_metadata, sample_source):
    import numpy as np
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    client = WebsocketClientPolicy(host, port)
    outputs = []
    try:
        for item in observations:
            response = client.infer(item["request"])
            actions = _validate_actions(response)
            outputs.append({
                "episode": item["episode"],
                "frame": item["frame"],
                "actions": actions,
            })
    finally:
        _close_client(client)

    note = "Live WebSocket equivalence requires a freshly started server (identical RNG trajectory) for exact matching."
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "server_metadata": server_metadata,
            "sample_source": sample_source,
            "num_samples": len(outputs),
            "samples": [
                {"episode": item["episode"], "frame": item["frame"], "actions": item["actions"].tolist()}
                for item in outputs
            ],
        }
        save_path.write_text(json.dumps(payload), encoding="utf-8")
        return {
            "mode": "save",
            "status": "PASS",
            "reference_path": str(save_path),
            "samples_checked": len(outputs),
            "note": note,
        }

    reference = json.loads(compare_path.read_text(encoding="utf-8"))
    ref_samples = reference.get("samples", [])
    if len(ref_samples) != len(outputs):
        raise ValueError(f"Reference sample count mismatch: expected {len(ref_samples)}, got {len(outputs)}")
    diffs = []
    for current, ref in zip(outputs, ref_samples):
        if (current["episode"], current["frame"]) != (ref.get("episode"), ref.get("frame")):
            raise ValueError("Reference sample ordering mismatch")
        ref_actions = np.asarray(ref["actions"], dtype=np.float32)
        if ref_actions.shape != EXPECTED_ACTION_SHAPE:
            raise ValueError(f"Invalid reference action shape: {ref_actions.shape}")
        diffs.append(np.abs(current["actions"] - ref_actions))
    stacked = np.stack(diffs, axis=0)
    max_abs_diff = float(stacked.max())
    mean_abs_diff = float(stacked.mean())
    passed = max_abs_diff <= tolerance
    return {
        "mode": "compare",
        "status": "PASS" if passed else "FAIL",
        "reference_path": str(compare_path),
        "samples_checked": len(outputs),
        "tolerance": tolerance,
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "note": note,
    }


def _run_warmup(host, port, observations, warmup_count):
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    if warmup_count <= 0:
        return
    client = WebsocketClientPolicy(host, port)
    try:
        for index in range(warmup_count):
            response = client.infer(observations[index % len(observations)]["request"])
            _validate_actions(response)
    finally:
        _close_client(client)


def _run_concurrency_level(host, port, observations, concurrency, requests_per_level):
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    clients = [WebsocketClientPolicy(host, port) for _ in range(concurrency)]

    def worker(worker_id):
        client = clients[worker_id]
        samples = []
        for req_index in range(worker_id, requests_per_level, concurrency):
            obs = observations[req_index % len(observations)]["request"]
            started = time.perf_counter()
            response = client.infer(obs)
            client_rtt_ms = (time.perf_counter() - started) * 1000.0
            _validate_actions(response)
            samples.append([client_rtt_ms, extract_server_infer_ms(response)])
        return samples

    all_samples = []
    try:
        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [executor.submit(worker, worker_id) for worker_id in range(concurrency)]
            for future in futures:
                all_samples.extend(future.result())
        wall_seconds = time.perf_counter() - started
    finally:
        for client in clients:
            _close_client(client)

    qps = round(requests_per_level / wall_seconds, 3) if wall_seconds > 0 else None
    return {
        "concurrency": concurrency,
        "requests": requests_per_level,
        "wall_seconds": round(wall_seconds, 3),
        "qps": qps,
        "rpc_timing": summarize_rpc_samples(all_samples),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--requests-per-level", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--episodes", type=int, nargs="+", default=[0, 846, 1692])
    parser.add_argument("--synthetic", action="store_true",
                        help="Use deterministic synthetic LIBERO observations instead of dataset frames")
    parser.add_argument("--save-reference", type=Path,
                        help="Save sequential reference action outputs to JSON for equivalence checks")
    parser.add_argument("--compare-reference", type=Path,
                        help="Compare sequential action outputs against a saved reference JSON")
    parser.add_argument("--equiv-tolerance", type=float, default=1e-5)
    parser.add_argument("--output", type=Path, help="Optionally save the benchmark JSON report")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in 1..65535")
    if any(value < 1 for value in args.concurrency):
        parser.error("--concurrency values must be >= 1")
    if args.requests_per_level < 1 or args.warmup < 0:
        parser.error("--requests-per-level must be >= 1 and --warmup >= 0")
    if args.equiv_tolerance < 0:
        parser.error("--equiv-tolerance must be >= 0")
    if any(episode < 0 for episode in args.episodes):
        parser.error("--episodes values must be >= 0")
    if args.save_reference is not None and args.compare_reference is not None:
        parser.error("--save-reference and --compare-reference cannot be used together")
    if args.compare_reference is not None and not args.compare_reference.is_file():
        parser.error(f"Reference file not found: {args.compare_reference}")
    return args


def main(argv=None):
    args = parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    prepare_client(args.host)
    metadata = read_server_metadata(args.host, args.port)

    from openpi_client import msgpack_numpy

    sample_source = "synthetic" if args.synthetic else "dataset"
    observations = _load_observations(args.episodes, args.synthetic)
    payload_bytes = len(msgpack_numpy.packb(observations[0]["request"]))

    report = {
        "status": "PASS",
        "host": args.host,
        "port": args.port,
        "server_metadata": metadata,
        "sample_source": sample_source,
        "num_samples": len(observations),
        "payload_bytes": payload_bytes,
        "warmup": args.warmup,
        "requests_per_level": args.requests_per_level,
        "levels": [],
    }

    if args.save_reference is not None or args.compare_reference is not None:
        equiv = _run_equivalence_pass(
            args.host,
            args.port,
            observations,
            args.save_reference,
            args.compare_reference,
            args.equiv_tolerance,
            metadata,
            sample_source,
        )
        report["equivalence"] = equiv
        if equiv["status"] != "PASS":
            report["status"] = "FAIL"
            emit_report(report, args.output)
            raise RuntimeError(
                f"Equivalence check failed: max_abs_diff={equiv['max_abs_diff']} > {args.equiv_tolerance}"
            )

    _run_warmup(args.host, args.port, observations, args.warmup)
    for level in args.concurrency:
        report["levels"].append(
            _run_concurrency_level(args.host, args.port, observations, level, args.requests_per_level)
        )
    emit_report(report, args.output)


if __name__ == "__main__":
    main()
