"""Pure-stdlib RPC latency summary helpers; Python 3.8+ compatible."""
import math


def percentile(sorted_values, pct):
    """Compute a linearly interpolated percentile on a non-empty sorted sequence."""
    if not sorted_values:
        raise ValueError("sorted_values must be non-empty")
    pos = (len(sorted_values) - 1) * (pct / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def summarize_latencies(values):
    """Summarize latency values in milliseconds, returning None when empty."""
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    mean = sum(ordered) / len(ordered)
    return {
        "count": len(ordered),
        "mean": round(mean, 3),
        "p50": round(percentile(ordered, 50), 3),
        "p95": round(percentile(ordered, 95), 3),
        "p99": round(percentile(ordered, 99), 3),
        "max": round(ordered[-1], 3),
    }


def _finite_number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def extract_server_infer_ms(response):
    """Extract numeric finite server infer_ms from a policy response dict."""
    if not isinstance(response, dict):
        return None
    timing = response.get("server_timing")
    if not isinstance(timing, dict):
        return None
    return _finite_number(timing.get("infer_ms"))


def extract_server_queue_wait_ms(response):
    """Extract numeric finite server queue_wait_ms from a policy response dict."""
    if not isinstance(response, dict):
        return None
    timing = response.get("server_timing")
    if not isinstance(timing, dict):
        return None
    return _finite_number(timing.get("queue_wait_ms"))


def extract_server_non_model_ms(response):
    """Extract server CPU/H2D/D2H time (preprocess_h2d_ms + postprocess_ms) when available."""
    if not isinstance(response, dict):
        return None
    timing = response.get("server_timing")
    if not isinstance(timing, dict):
        return None
    prep = _finite_number(timing.get("preprocess_h2d_ms"))
    post = _finite_number(timing.get("postprocess_ms"))
    if prep is None or post is None:
        return None
    return prep + post


def extract_server_batch_id(response):
    """Extract positive integer batch_id from a policy response dict."""
    if not isinstance(response, dict):
        return None
    timing = response.get("server_timing")
    if not isinstance(timing, dict):
        return None
    batch_id = timing.get("batch_id")
    if isinstance(batch_id, int) and not isinstance(batch_id, bool) and batch_id >= 1:
        return batch_id
    return None


def extract_server_batch_info(response):
    """Extract positive integer (batch_size, padded_batch_size) from a policy response dict."""
    if not isinstance(response, dict):
        return None, None
    timing = response.get("server_timing")
    if not isinstance(timing, dict):
        return None, None
    batch_size = timing.get("batch_size")
    padded_size = timing.get("padded_batch_size")
    if (
        isinstance(batch_size, int)
        and not isinstance(batch_size, bool)
        and batch_size >= 1
        and isinstance(padded_size, int)
        and not isinstance(padded_size, bool)
        and padded_size >= batch_size
    ):
        return batch_size, padded_size
    return None, None


def make_rpc_sample(client_rtt_ms, response):
    """Build a compact RPC sample list from client RTT and optional server timing."""
    infer_ms = extract_server_infer_ms(response)
    batch_size, padded_size = extract_server_batch_info(response)
    queue_wait_ms = extract_server_queue_wait_ms(response)
    non_model_ms = extract_server_non_model_ms(response)
    batch_id = extract_server_batch_id(response)
    if batch_size is None and queue_wait_ms is None and non_model_ms is None:
        return [client_rtt_ms, infer_ms]
    return [client_rtt_ms, infer_ms, batch_size, padded_size, queue_wait_ms, non_model_ms, batch_id]


def summarize_rpc_samples(samples):
    """Aggregate [client_rtt_ms, server_infer_ms(, batch_size, padded_batch_size, queue_wait_ms, non_model_ms, batch_id)]."""
    client_rtts = []
    server_infers = []
    queue_waits = []
    non_model_times = []
    wire_overheads = []
    batch_sizes = []
    padded_sizes = []
    bucket_req_counts = {}
    bucket_fwd_weights = {}
    for sample in samples:
        client_ms = sample[0]
        server_ms = sample[1] if len(sample) > 1 else None
        q_ms = sample[4] if len(sample) > 4 else None
        nm_ms = sample[5] if len(sample) > 5 else None
        client_val = float(client_ms)
        client_rtts.append(client_val)
        if q_ms is not None:
            queue_waits.append(float(q_ms))
        if nm_ms is not None:
            non_model_times.append(float(nm_ms))
        if server_ms is not None:
            server_val = float(server_ms)
            server_infers.append(server_val)
            q_val = float(q_ms) if q_ms is not None else 0.0
            nm_val = float(nm_ms) if nm_ms is not None else 0.0
            wire_overheads.append(max(0.0, client_val - server_val - q_val - nm_val))
        if len(sample) >= 4 and sample[2] is not None and sample[3] is not None:
            k = int(sample[2])
            b = int(sample[3])
            batch_sizes.append(k)
            padded_sizes.append(b)
            key = str(b)
            bucket_req_counts[key] = bucket_req_counts.get(key, 0) + 1
            bucket_fwd_weights[key] = bucket_fwd_weights.get(key, 0.0) + (1.0 / k)
    wire_summary = summarize_latencies(wire_overheads)
    result = {
        "requests": len(samples),
        "client_rtt_ms": summarize_latencies(client_rtts),
        "server_infer_ms": summarize_latencies(server_infers),
        "queue_wait_ms": summarize_latencies(queue_waits),
        "server_non_model_ms": summarize_latencies(non_model_times),
        "wire_overhead_ms": wire_summary,
        "network_overhead_ms": wire_summary,
    }
    if batch_sizes:
        est_batches = sum(1.0 / k for k in batch_sizes)
        total_padded_slots = sum(b / k for k, b in zip(batch_sizes, padded_sizes))
        ordered_req = {k: bucket_req_counts[k] for k in sorted(bucket_req_counts, key=int)}
        ordered_fwd = {k: round(bucket_fwd_weights[k], 2) for k in sorted(bucket_fwd_weights, key=int)}
        result["batch_stats"] = {
            "samples": len(batch_sizes),
            "est_forward_calls": round(est_batches, 2),
            "avg_batch_size": round(len(batch_sizes) / est_batches, 3) if est_batches > 0 else None,
            "avg_padded_batch_size": round(total_padded_slots / est_batches, 3) if est_batches > 0 else None,
            "fill_rate": round(len(batch_sizes) / total_padded_slots, 3) if total_padded_slots > 0 else None,
            "bucket_forward_calls": ordered_fwd,
            "bucket_request_counts": ordered_req,
            "bucket_counts": ordered_req,
        }
    return result
