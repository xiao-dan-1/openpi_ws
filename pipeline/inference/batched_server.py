"""Dynamic micro-batching wrapper and WebSocket server for JAX OpenPI policies."""
import asyncio
import concurrent.futures
from dataclasses import dataclass
import http
import logging
import time
import traceback

logger = logging.getLogger(__name__)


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

    def infer_batch(self, obs_list):
        """Run batched inference for 1..max_batch_size observations, preserving single-item RNG semantics."""
        import jax
        import jax.numpy as jnp
        import numpy as np
        from openpi.models import model as _model

        k = len(obs_list)
        if not 1 <= k <= self.max_batch_size:
            raise ValueError(f"Expected 1..{self.max_batch_size} observations, got {k}")
        bucket = select_bucket(k, self.buckets)

        transformed = []
        raw_states = []
        for obs in obs_list:
            copied = jax.tree.map(lambda x: x, obs)
            item = self._policy._input_transform(copied)
            raw_states.append(item["state"])
            transformed.append(item)

        padded = transformed + [transformed[-1]] * (bucket - k)
        batched_inputs = jax.tree.map(lambda *xs: jnp.asarray(np.stack(xs, axis=0)), *padded)
        observation = _model.Observation.from_dict(batched_inputs)

        model = self._policy._model
        action_horizon = int(model.action_horizon)
        action_dim = int(model.action_dim)

        noise_chunks = []
        dummy_rng = self._policy._rng
        for _ in range(k):
            self._policy._rng, sample_rng = jax.random.split(self._policy._rng)
            dummy_rng = sample_rng
            noise_chunks.append(jax.random.normal(sample_rng, (action_horizon, action_dim)))
        for _ in range(bucket - k):
            noise_chunks.append(jnp.zeros((action_horizon, action_dim), dtype=jnp.float32))
        batched_noise = jnp.stack(noise_chunks, axis=0)

        sample_kwargs = dict(getattr(self._policy, "_sample_kwargs", {}) or {})
        sample_kwargs["noise"] = batched_noise

        started = time.monotonic()
        batched_actions = self._policy._sample_actions(dummy_rng, observation, **sample_kwargs)
        if hasattr(batched_actions, "block_until_ready"):
            batched_actions.block_until_ready()
        infer_ms = (time.monotonic() - started) * 1000.0

        host_actions = np.asarray(batched_actions[:k])
        results = []
        for idx in range(k):
            item_out = self._policy._output_transform({
                "state": raw_states[idx],
                "actions": host_actions[idx],
            })
            item_out["policy_timing"] = {"infer_ms": infer_ms}
            item_out["server_timing"] = {
                "infer_ms": infer_ms,
                "batch_size": k,
                "padded_batch_size": bucket,
            }
            results.append(item_out)
        return results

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
        return timings


@dataclass
class _BatchRequest:
    obs: dict
    enqueued_at: float
    future: asyncio.Future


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
        runner=None,
    ):
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata or {}
        self._max_batch_size = int(max_batch_size)
        self._batch_timeout_s = max(0.0, float(batch_timeout_ms) / 1000.0)
        self._runner = runner if runner is not None else BatchedPolicyRunner(policy, max_batch_size=self._max_batch_size)
        self._queue = None
        self._executor = None

    def serve_forever(self):
        asyncio.run(self.run())

    async def run(self):
        import websockets.asyncio.server as _server

        self._queue = asyncio.Queue()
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
        first = await self._queue.get()
        batch = [first]
        if self._max_batch_size <= 1:
            return batch
        deadline = time.monotonic() + self._batch_timeout_s
        while len(batch) < self._max_batch_size:
            while len(batch) < self._max_batch_size and not self._queue.empty():
                batch.append(self._queue.get_nowait())
            if len(batch) >= self._max_batch_size:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                nxt = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                batch.append(nxt)
            except asyncio.TimeoutError:
                break
        return batch

    async def _batch_loop(self):
        loop = asyncio.get_running_loop()
        while True:
            batch = await self._collect_batch()
            dispatched_at = time.monotonic()
            obs_list = [req.obs for req in batch]
            try:
                results = await loop.run_in_executor(self._executor, self._runner.infer_batch, obs_list)
                for req, res in zip(batch, results):
                    if not req.future.done():
                        out = dict(res)
                        timing = dict(out.get("server_timing", {}))
                        timing["queue_wait_ms"] = (dispatched_at - req.enqueued_at) * 1000.0
                        out["server_timing"] = timing
                        req.future.set_result(out)
            except Exception as exc:
                for req in batch:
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
        while True:
            try:
                start_time = time.monotonic()
                obs = msgpack_numpy.unpackb(await websocket.recv())
                future = loop.create_future()
                await self._queue.put(_BatchRequest(obs=obs, enqueued_at=time.monotonic(), future=future))
                action = await future
                if prev_total_time is not None:
                    action["server_timing"]["prev_total_ms"] = prev_total_time * 1000.0
                await websocket.send(packer.pack(action))
                prev_total_time = time.monotonic() - start_time
            except websockets.ConnectionClosed:
                logger.info("Connection from %s closed", websocket.remote_address)
                break
            except Exception:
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
