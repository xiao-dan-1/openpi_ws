"""Dynamic micro-batching wrapper and WebSocket server for JAX OpenPI policies."""
import asyncio
import concurrent.futures
from dataclasses import dataclass
import http
import logging
import time
import traceback

logger = logging.getLogger(__name__)
_NOISE_SAMPLER_CACHE = {}


def _get_noise_sampler():
    sampler = _NOISE_SAMPLER_CACHE.get("fn")
    if sampler is not None:
        return sampler
    import jax
    import jax.numpy as jnp

    def _split_and_sample_noise(rng, k, bucket, action_horizon, action_dim):
        cur = rng
        keys = []
        for _ in range(k):
            cur, sub = jax.random.split(cur)
            keys.append(sub)
        stacked_keys = jnp.stack(keys, axis=0)
        batched = jax.vmap(lambda r: jax.random.normal(r, (action_horizon, action_dim)))(stacked_keys)
        if bucket > k:
            pad = jnp.zeros((bucket - k, action_horizon, action_dim), dtype=jnp.float32)
            batched = jnp.concatenate([batched, pad], axis=0)
        return cur, keys[-1], batched

    compiled = jax.jit(_split_and_sample_noise, static_argnums=(1, 2, 3, 4))
    _NOISE_SAMPLER_CACHE["fn"] = compiled
    return compiled


def compiled_buckets(max_batch_size):
    """Return sorted power-of-two compiled batch-size buckets up to max_batch_size."""
    if max_batch_size < 1:
        raise ValueError("max_batch_size must be >= 1")
    buckets = []
    size = 1
    while size <= max_batch_size:
        buckets.append(size)
        size *= 2
    if buckets[-1] != max_batch_size:
        buckets.append(max_batch_size)
    return buckets


def select_bucket(actual_size, buckets):
    """Return the smallest compiled bucket >= actual_size."""
    if actual_size < 1:
        raise ValueError("actual_size must be >= 1")
    for bucket in buckets:
        if bucket >= actual_size:
            return bucket
    raise ValueError(f"actual_size={actual_size} exceeds max bucket {buckets[-1]}")


class BatchedPolicyRunner:
    """Coalesce multiple observation dicts into bucketed JAX sample_actions calls."""

    def __init__(self, policy, max_batch_size=4):
        if getattr(policy, "_is_pytorch_model", False):
            raise NotImplementedError("Dynamic batching is currently supported for JAX policies only")
        self._policy = policy
        self.max_batch_size = int(max_batch_size)
        self.buckets = compiled_buckets(self.max_batch_size)
        self._batch_seq = 0

    def infer_batch_isolated(self, obs_list):
        """Run batched inference with per-item transform isolation, returning [(result, error), ...]."""
        import jax
        import jax.numpy as jnp
        import numpy as np
        from openpi.models import model as _model

        total = len(obs_list)
        if not 1 <= total <= self.max_batch_size:
            raise ValueError(f"Expected 1..{self.max_batch_size} observations, got {total}")

        t_prep0 = time.monotonic()
        valid_indices = []
        transformed = []
        raw_states = []
        truncation_info = {}
        tokenizer = getattr(self._policy, "_fast_prefix_tokenizer", None)
        errors = [None] * total
        for idx, obs in enumerate(obs_list):
            try:
                copied = jax.tree.map(lambda x: x, obs)
                item = self._policy._input_transform(copied)
                raw_states.append(item["state"])
                transformed.append(item)
                valid_indices.append(idx)
                if tokenizer is not None:
                    truncation_info[idx] = (
                        bool(getattr(tokenizer, "last_truncated", False)),
                        int(getattr(tokenizer, "last_token_len", 0)),
                    )
            except Exception as exc:
                errors[idx] = exc

        if not valid_indices:
            return [(None, err) for err in errors]

        self._batch_seq += 1
        batch_id = self._batch_seq
        k = len(valid_indices)
        bucket = select_bucket(k, self.buckets)

        padded = transformed + [transformed[-1]] * (bucket - k)
        batched_inputs = jax.tree.map(lambda *xs: jnp.asarray(np.stack(xs, axis=0)), *padded)
        fused_fn = getattr(self._policy, "_sample_actions_from_dict", None)
        if callable(fused_fn):
            sample_input = batched_inputs
            sample_fn = fused_fn
        else:
            sample_input = _model.Observation.from_dict(batched_inputs)
            sample_fn = self._policy._sample_actions

        model = self._policy._model
        action_horizon = int(model.action_horizon)
        action_dim = int(model.action_dim)

        noise_sampler = _get_noise_sampler()
        self._policy._rng, dummy_rng, batched_noise = noise_sampler(
            self._policy._rng, k, bucket, action_horizon, action_dim
        )

        sample_kwargs = dict(getattr(self._policy, "_sample_kwargs", {}) or {})
        sample_kwargs["noise"] = batched_noise
        preprocess_h2d_ms = (time.monotonic() - t_prep0) * 1000.0

        started = time.monotonic()
        batched_actions = sample_fn(dummy_rng, sample_input, **sample_kwargs)
        if hasattr(batched_actions, "block_until_ready"):
            batched_actions.block_until_ready()
        gpu_infer_ms = (time.monotonic() - started) * 1000.0

        t_post0 = time.monotonic()
        host_actions = np.asarray(batched_actions)[:k]
        outputs = [None] * total
        for pos, orig_idx in enumerate(valid_indices):
            try:
                item_out = self._policy._output_transform({
                    "state": raw_states[pos],
                    "actions": host_actions[pos],
                })
                if isinstance(item_out, dict) and "actions" in item_out:
                    action_arr = np.asarray(item_out["actions"])
                    if action_arr.size == 0 or not bool(np.all(np.isfinite(action_arr))):
                        raise ValueError("Policy inference returned empty or non-finite actions")
                outputs[orig_idx] = item_out
            except Exception as exc:
                errors[orig_idx] = exc
        postprocess_ms = (time.monotonic() - t_post0) * 1000.0
        server_total_ms = preprocess_h2d_ms + gpu_infer_ms + postprocess_ms

        for orig_idx in valid_indices:
            item_out = outputs[orig_idx]
            if item_out is not None:
                item_out["policy_timing"] = {"infer_ms": gpu_infer_ms}
                timing = {
                    "infer_ms": gpu_infer_ms,
                    "preprocess_h2d_ms": preprocess_h2d_ms,
                    "postprocess_ms": postprocess_ms,
                    "server_total_ms": server_total_ms,
                    "batch_id": batch_id,
                    "batch_size": k,
                    "padded_batch_size": bucket,
                }
                was_truncated, token_len = truncation_info.get(orig_idx, (False, 0))
                if was_truncated:
                    timing["prompt_truncated"] = True
                    timing["prompt_token_len"] = token_len
                item_out["server_timing"] = timing
        return [(outputs[idx], errors[idx]) for idx in range(total)]

    def infer_batch(self, obs_list):
        """Run batched inference for 1..max_batch_size observations, preserving single-item RNG semantics."""
        pairs = self.infer_batch_isolated(obs_list)
        for _, err in pairs:
            if err is not None:
                raise err
        return [res for res, _ in pairs]

    def warmup(self, sample_obs):
        """Warm up every compiled bucket shape and return per-bucket elapsed seconds."""
        import numpy as np

        timings = {}
        for bucket in self.buckets:
            started = time.monotonic()
            outputs = self.infer_batch([sample_obs] * bucket)
            actions = np.asarray(outputs[0]["actions"])
            if actions.size == 0 or not bool(np.all(np.isfinite(actions))):
                raise ValueError(f"Warmup bucket={bucket} returned empty or non-finite actions")
            timings[str(bucket)] = round(time.monotonic() - started, 3)

        model = getattr(self._policy, "_model", None)
        rng = getattr(self._policy, "_rng", None)
        if model is not None and rng is not None:
            action_horizon = int(model.action_horizon)
            action_dim = int(model.action_dim)
            bucket_set = set(self.buckets)
            noise_sampler = _get_noise_sampler()
            for k in range(1, self.max_batch_size + 1):
                if k in bucket_set:
                    continue
                bucket = select_bucket(k, self.buckets)
                _, _, batched_noise = noise_sampler(rng, k, bucket, action_horizon, action_dim)
                if hasattr(batched_noise, "block_until_ready"):
                    batched_noise.block_until_ready()
        return timings


@dataclass
class _BatchRequest:
    obs: dict
    enqueued_at: float
    future: asyncio.Future
    cancelled: bool = False


class DynamicBatchPolicyServer:
    """Wire-compatible WebSocket policy server that coalesces concurrent requests into batches."""

    def __init__(
        self,
        policy,
        host="0.0.0.0",
        port=None,
        metadata=None,
        max_batch_size=4,
        batch_timeout_ms=10.0,
        max_queue_size=64,
        runner=None,
    ):
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata or {}
        self._max_batch_size = int(max_batch_size)
        self._batch_timeout_s = max(0.0, float(batch_timeout_ms) / 1000.0)
        self._max_queue_size = int(max_queue_size)
        self._runner = runner if runner is not None else BatchedPolicyRunner(policy, max_batch_size=self._max_batch_size)
        self._queue = None
        self._executor = None

    def serve_forever(self):
        asyncio.run(self.run())

    async def run(self):
        import websockets.asyncio.server as _server

        self._queue = asyncio.Queue(maxsize=max(0, self._max_queue_size))
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy-batch")
        batch_task = asyncio.create_task(self._batch_loop())
        try:
            async with _server.serve(
                self._handler,
                self._host,
                self._port,
                compression=None,
                max_size=None,
                process_request=_health_check,
            ) as server:
                await server.serve_forever()
        finally:
            batch_task.cancel()
            try:
                await batch_task
            except asyncio.CancelledError:
                pass
            self._executor.shutdown(wait=False)

    async def _collect_batch(self):
        while True:
            first = await self._queue.get()
            if not (first.cancelled or first.future.done()):
                break
        batch = [first]
        if self._max_batch_size <= 1:
            return batch
        deadline = time.monotonic() + self._batch_timeout_s
        while len(batch) < self._max_batch_size:
            while len(batch) < self._max_batch_size and not self._queue.empty():
                nxt = self._queue.get_nowait()
                if not (nxt.cancelled or nxt.future.done()):
                    batch.append(nxt)
            if len(batch) >= self._max_batch_size:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                nxt = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                if not (nxt.cancelled or nxt.future.done()):
                    batch.append(nxt)
            except asyncio.TimeoutError:
                break
        return batch

    async def _batch_loop(self):
        loop = asyncio.get_running_loop()
        while True:
            batch = await self._collect_batch()
            live_batch = [req for req in batch if not (req.cancelled or req.future.done())]
            if not live_batch:
                continue
            dispatched_at = time.monotonic()
            obs_list = [req.obs for req in live_batch]
            try:
                if "infer_batch" in getattr(self._runner, "__dict__", {}):
                    results = await loop.run_in_executor(self._executor, self._runner.infer_batch, obs_list)
                    pairs = [(res, None) for res in results]
                else:
                    pairs = await loop.run_in_executor(self._executor, self._runner.infer_batch_isolated, obs_list)
                for req, (res, err) in zip(live_batch, pairs):
                    if req.future.done():
                        continue
                    if err is not None:
                        req.future.set_exception(err)
                    else:
                        out = dict(res)
                        timing = dict(out.get("server_timing", {}))
                        timing["queue_wait_ms"] = (dispatched_at - req.enqueued_at) * 1000.0
                        out["server_timing"] = timing
                        req.future.set_result(out)
            except Exception as exc:
                for req in live_batch:
                    if not req.future.done():
                        req.future.set_exception(exc)

    async def _handler(self, websocket):
        from openpi_client import msgpack_numpy
        import websockets
        import websockets.frames

        logger.info("Connection from %s opened", websocket.remote_address)
        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(self._metadata))

        prev_total_time = None
        loop = asyncio.get_running_loop()
        active_req = None
        while True:
            try:
                start_time = time.monotonic()
                obs = msgpack_numpy.unpackb(await websocket.recv())
                future = loop.create_future()
                req = _BatchRequest(obs=obs, enqueued_at=time.monotonic(), future=future)
                try:
                    self._queue.put_nowait(req)
                except asyncio.QueueFull:
                    await websocket.send("Policy server queue is full (backpressure limit reached)")
                    await websocket.close(
                        code=websockets.frames.CloseCode.TRY_AGAIN_LATER,
                        reason="Policy server queue is full.",
                    )
                    break
                active_req = req
                action = await future
                active_req = None
                if prev_total_time is not None:
                    action["server_timing"]["prev_total_ms"] = prev_total_time * 1000.0
                await websocket.send(packer.pack(action))
                prev_total_time = time.monotonic() - start_time
            except websockets.ConnectionClosed:
                if active_req is not None:
                    active_req.cancelled = True
                logger.info("Connection from %s closed", websocket.remote_address)
                break
            except Exception:
                if active_req is not None:
                    active_req.cancelled = True
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                raise


def _health_check(connection, request):
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    return None
