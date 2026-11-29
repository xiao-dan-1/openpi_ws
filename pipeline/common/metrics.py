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
        "max": round(ordered[-1], 3),
    }


def extract_server_infer_ms(response):
    """Extract numeric finite server infer_ms from a policy response dict."""
    if not isinstance(response, dict):
        return None
    timing = response.get("server_timing")
    if not isinstance(timing, dict):
        return None
    value = timing.get("infer_ms")
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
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
    if batch_size is not None:
        return [client_rtt_ms, infer_ms, batch_size, padded_size]
    return [client_rtt_ms, infer_ms]


def summarize_rpc_samples(samples):
    """Aggregate [client_rtt_ms, server_infer_ms(, batch_size, padded_batch_size)] entries."""
    client_rtts = []
    server_infers = []
    net_overheads = []
    batch_sizes = []
    padded_sizes = []
    bucket_counts = {}
    for sample in samples:
        client_ms = sample[0]
        server_ms = sample[1] if len(sample) > 1 else None
        client_val = float(client_ms)
        client_rtts.append(client_val)
        if server_ms is not None:
            server_val = float(server_ms)
            server_infers.append(server_val)
            net_overheads.append(max(0.0, client_val - server_val))
        if len(sample) >= 4 and sample[2] is not None and sample[3] is not None:
            k = int(sample[2])
            b = int(sample[3])
            batch_sizes.append(k)
            padded_sizes.append(b)
            key = str(b)
            bucket_counts[key] = bucket_counts.get(key, 0) + 1
    result = {
        "requests": len(samples),
        "client_rtt_ms": summarize_latencies(client_rtts),
        "server_infer_ms": summarize_latencies(server_infers),
        "network_overhead_ms": summarize_latencies(net_overheads),
    }
    if batch_sizes:
        total_k = sum(batch_sizes)
        total_b = sum(padded_sizes)
        ordered_buckets = {k: bucket_counts[k] for k in sorted(bucket_counts, key=int)}
        result["batch_stats"] = {
            "samples": len(batch_sizes),
            "avg_batch_size": round(total_k / len(batch_sizes), 3),
            "avg_padded_batch_size": round(total_b / len(padded_sizes), 3),
            "fill_rate": round(total_k / total_b, 3) if total_b > 0 else None,
            "bucket_counts": ordered_buckets,
        }
    return result
