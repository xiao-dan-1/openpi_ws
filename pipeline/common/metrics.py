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


def summarize_rpc_samples(samples):
    """Aggregate [client_rtt_ms, server_infer_ms] pairs into RTT, infer, and network overhead stats."""
    client_rtts = []
    server_infers = []
    net_overheads = []
    for client_ms, server_ms in samples:
        client_val = float(client_ms)
        client_rtts.append(client_val)
        if server_ms is not None:
            server_val = float(server_ms)
            server_infers.append(server_val)
            net_overheads.append(max(0.0, client_val - server_val))
    return {
        "requests": len(samples),
        "client_rtt_ms": summarize_latencies(client_rtts),
        "server_infer_ms": summarize_latencies(server_infers),
        "network_overhead_ms": summarize_latencies(net_overheads),
    }
