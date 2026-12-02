"""Unit tests for DynamicBatchPolicyServer and BatchedPolicyRunner."""
import asyncio
import concurrent.futures
import threading
import time
import types
import unittest
import urllib.request

import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import msgpack_numpy
from openpi_client.websocket_client_policy import WebsocketClientPolicy

from pipeline.inference import batched_server


class _FakeModel:
    action_horizon = 10
    action_dim = 7

    @staticmethod
    def sample_actions(rng, observation, *, num_steps=10, noise=None):
        del rng, num_steps
        # Deterministic linear combination of state + base_0_rgb mean + noise so batch=1 and batch=4 match exactly.
        img_mean = jnp.mean(observation.images["base_0_rgb"], axis=(1, 2, 3))[:, None, None]
        state_term = observation.state[:, None, :7]
        return noise + state_term * 0.5 + img_mean


def _make_fake_policy(seed=0):
    def input_transform(obs):
        return {
            "state": np.asarray(obs["observation/state"], dtype=np.float32),
            "image": {
                "base_0_rgb": np.asarray(obs["observation/image"], dtype=np.uint8),
                "left_wrist_0_rgb": np.asarray(obs["observation/wrist_image"], dtype=np.uint8),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
            },
        }

    def output_transform(out):
        return {"actions": np.asarray(out["actions"], dtype=np.float32)}

    return types.SimpleNamespace(
        _model=_FakeModel(),
        _input_transform=input_transform,
        _output_transform=output_transform,
        _sample_actions=_FakeModel.sample_actions,
        _sample_kwargs={"num_steps": 10},
        _rng=jax.random.key(seed),
        _is_pytorch_model=False,
        metadata={"test": True},
    )


def _sample_obs(val):
    return {
        "observation/state": np.full((8,), val, dtype=np.float32),
        "observation/image": np.full((8, 8, 3), int(val * 10) % 256, dtype=np.uint8),
        "observation/wrist_image": np.zeros((8, 8, 3), dtype=np.uint8),
        "prompt": f"obs_{val}",
    }


class BatchedServerTests(unittest.TestCase):
    def test_compiled_buckets_and_select_bucket(self):
        self.assertEqual(batched_server.compiled_buckets(1), [1])
        self.assertEqual(batched_server.compiled_buckets(2), [1, 2])
        self.assertEqual(batched_server.compiled_buckets(3), [1, 2, 3])
        self.assertEqual(batched_server.compiled_buckets(4), [1, 2, 4])
        self.assertEqual(batched_server.compiled_buckets(8), [1, 2, 4, 8])
        self.assertEqual(batched_server.select_bucket(1, [1, 2, 4, 8]), 1)
        self.assertEqual(batched_server.select_bucket(2, [1, 2, 4, 8]), 2)
        self.assertEqual(batched_server.select_bucket(3, [1, 2, 4, 8]), 4)
        self.assertEqual(batched_server.select_bucket(5, [1, 2, 4, 8]), 8)
        with self.assertRaises(ValueError):
            batched_server.select_bucket(9, [1, 2, 4, 8])

    def test_batched_runner_matches_sequential_rng_outputs_and_pads_to_bucket(self):
        seq_policy = _make_fake_policy(seed=42)
        bat_policy = _make_fake_policy(seed=42)
        seq_runner = batched_server.BatchedPolicyRunner(seq_policy, max_batch_size=1)
        bat_runner = batched_server.BatchedPolicyRunner(bat_policy, max_batch_size=4)

        obs_pair = [_sample_obs(1.0), _sample_obs(2.5)]
        seq_pair = [seq_runner.infer_batch([obs])[0] for obs in obs_pair]
        bat_pair = bat_runner.infer_batch(obs_pair)

        self.assertEqual(len(bat_pair), 2)
        for seq_out, bat_out in zip(seq_pair, bat_pair):
            max_diff = float(np.max(np.abs(seq_out["actions"] - bat_out["actions"])))
            self.assertEqual(max_diff, 0.0)
            self.assertEqual(bat_out["server_timing"]["batch_size"], 2)
            self.assertEqual(bat_out["server_timing"]["padded_batch_size"], 2)
            self.assertIn("infer_ms", bat_out["server_timing"])

        obs_triple = [_sample_obs(0.5), _sample_obs(1.5), _sample_obs(3.0)]
        seq_triple = [seq_runner.infer_batch([obs])[0] for obs in obs_triple]
        bat_triple = bat_runner.infer_batch(obs_triple)

        self.assertEqual(len(bat_triple), 3)
        for seq_out, bat_out in zip(seq_triple, bat_triple):
            max_diff = float(np.max(np.abs(seq_out["actions"] - bat_out["actions"])))
            self.assertEqual(max_diff, 0.0)
            self.assertEqual(bat_out["server_timing"]["batch_size"], 3)
            self.assertEqual(bat_out["server_timing"]["padded_batch_size"], 4)

    def test_live_dynamic_batch_server_coalesces_concurrent_requests(self):
        policy = _make_fake_policy(seed=7)
        runner = batched_server.BatchedPolicyRunner(policy, max_batch_size=4)
        runner.warmup(_sample_obs(0.5))

        # Add a tiny deterministic sleep in infer_batch so concurrent requests queue together reliably.
        orig_infer = runner.infer_batch

        def delayed_infer(obs_list):
            time.sleep(0.03)
            return orig_infer(obs_list)

        runner.infer_batch = delayed_infer
        server = batched_server.DynamicBatchPolicyServer(
            policy,
            host="127.0.0.1",
            port=0,
            metadata={"pipeline": {"checkpoint_step": 29999}},
            max_batch_size=4,
            batch_timeout_ms=50.0,
            runner=runner,
        )

        ready = threading.Event()
        port_holder = {}
        loop_holder = {}
        stop_event = {}

        async def serve_until_stopped():
            import websockets.asyncio.server as _ws_server

            server._queue = asyncio.Queue()
            server._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            batch_task = asyncio.create_task(server._batch_loop())
            stopper = asyncio.Event()
            stop_event["event"] = stopper
            loop_holder["loop"] = asyncio.get_running_loop()
            try:
                async with _ws_server.serve(
                    server._handler,
                    "127.0.0.1",
                    0,
                    compression=None,
                    max_size=None,
                    process_request=batched_server._health_check,
                ) as ws_srv:
                    port_holder["port"] = ws_srv.sockets[0].getsockname()[1]
                    ready.set()
                    await stopper.wait()
            finally:
                batch_task.cancel()
                try:
                    await batch_task
                except asyncio.CancelledError:
                    pass
                server._executor.shutdown(wait=False)

        thread = threading.Thread(target=lambda: asyncio.run(serve_until_stopped()), daemon=True)
        thread.start()
        self.assertTrue(ready.wait(timeout=5.0))
        port = port_holder["port"]

        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.read().decode("utf-8"), "OK\n")

            clients = [WebsocketClientPolicy("127.0.0.1", port) for _ in range(4)]
            try:
                def call_one(idx):
                    return clients[idx].infer(_sample_obs(float(idx + 1)))

                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                    results = list(pool.map(call_one, range(4)))
            finally:
                for client in clients:
                    if hasattr(client, "_ws") and client._ws is not None:
                        client._ws.close()

            self.assertEqual(len(results), 4)
            self.assertTrue(all(np.asarray(res["actions"]).shape == (10, 7) for res in results))
            self.assertTrue(any(res["server_timing"]["batch_size"] > 1 for res in results))
            for res in results:
                timing = res["server_timing"]
                self.assertIn("queue_wait_ms", timing)
                self.assertIn("preprocess_h2d_ms", timing)
                self.assertIn("postprocess_ms", timing)
                self.assertGreaterEqual(timing["batch_id"], 1)
            self.assertEqual(results[0]["actions"].dtype, msgpack_numpy.unpackb(msgpack_numpy.packb(results[0]["actions"])).dtype)
        finally:
            loop_holder["loop"].call_soon_threadsafe(stop_event["event"].set)
            thread.join(timeout=5.0)

    def test_bad_request_isolated_from_valid_concurrent_request(self):
        policy = _make_fake_policy(seed=11)
        runner = batched_server.BatchedPolicyRunner(policy, max_batch_size=4)
        runner.warmup(_sample_obs(0.5))

        bad_obs = {"observation/state": np.zeros((8,), dtype=np.float32)}  # missing image keys
        good_obs = _sample_obs(1.25)
        pairs = runner.infer_batch_isolated([bad_obs, good_obs])
        self.assertEqual(len(pairs), 2)
        self.assertIsNone(pairs[0][0])
        self.assertIsInstance(pairs[0][1], KeyError)
        self.assertIsNotNone(pairs[1][0])
        self.assertIsNone(pairs[1][1])
        self.assertEqual(pairs[1][0]["server_timing"]["batch_size"], 1)
        self.assertEqual(pairs[1][0]["server_timing"]["padded_batch_size"], 1)

    def test_max_queue_size_enforces_backpressure(self):
        policy = _make_fake_policy(seed=19)
        runner = batched_server.BatchedPolicyRunner(policy, max_batch_size=2)
        gate = threading.Event()
        entered = threading.Event()

        def blocking_infer_isolated(obs_list):
            entered.set()
            gate.wait(timeout=5.0)
            return batched_server.BatchedPolicyRunner.infer_batch_isolated(runner, obs_list)

        server = batched_server.DynamicBatchPolicyServer(
            policy,
            host="127.0.0.1",
            port=0,
            metadata={"pipeline": {"checkpoint_step": 29999}},
            max_batch_size=2,
            batch_timeout_ms=1.0,
            max_queue_size=1,
            runner=runner,
        )
        server._runner.infer_batch_isolated = blocking_infer_isolated

        ready = threading.Event()
        port_holder = {}
        loop_holder = {}
        stop_event = {}

        async def serve_until_stopped():
            import websockets.asyncio.server as _ws_server

            server._queue = asyncio.Queue(maxsize=1)
            server._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            batch_task = asyncio.create_task(server._batch_loop())
            stopper = asyncio.Event()
            stop_event["event"] = stopper
            loop_holder["loop"] = asyncio.get_running_loop()
            try:
                async with _ws_server.serve(
                    server._handler,
                    "127.0.0.1",
                    0,
                    compression=None,
                    max_size=None,
                    process_request=batched_server._health_check,
                ) as ws_srv:
                    port_holder["port"] = ws_srv.sockets[0].getsockname()[1]
                    ready.set()
                    await stopper.wait()
            finally:
                gate.set()
                batch_task.cancel()
                try:
                    await batch_task
                except asyncio.CancelledError:
                    pass
                server._executor.shutdown(wait=False)

        thread = threading.Thread(target=lambda: asyncio.run(serve_until_stopped()), daemon=True)
        thread.start()
        self.assertTrue(ready.wait(timeout=5.0))
        port = port_holder["port"]
        try:
            clients = [WebsocketClientPolicy("127.0.0.1", port) for _ in range(3)]
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                    fut0 = pool.submit(clients[0].infer, _sample_obs(1.0))
                    self.assertTrue(entered.wait(timeout=3.0))
                    fut1 = pool.submit(clients[1].infer, _sample_obs(2.0))
                    time.sleep(0.05)
                    fut2 = pool.submit(clients[2].infer, _sample_obs(3.0))
                    time.sleep(0.05)
                    gate.set()
                    r0 = fut0.result(timeout=5.0)
                    r1 = fut1.result(timeout=5.0)
                    self.assertEqual(np.asarray(r0["actions"]).shape, (10, 7))
                    self.assertEqual(np.asarray(r1["actions"]).shape, (10, 7))
                    with self.assertRaisesRegex(RuntimeError, "queue is full"):
                        fut2.result(timeout=5.0)
            finally:
                for client in clients:
                    if hasattr(client, "_ws") and client._ws is not None:
                        client._ws.close()
        finally:
            loop_holder["loop"].call_soon_threadsafe(stop_event["event"].set)
            thread.join(timeout=5.0)

    def test_warmup_precompiles_non_bucket_noise_sampler(self):
        batched_server._NOISE_SAMPLER_CACHE.clear()
        policy = _make_fake_policy(seed=3)
        runner = batched_server.BatchedPolicyRunner(policy, max_batch_size=4)
        timings = runner.warmup(_sample_obs(0.5))
        self.assertEqual(set(timings.keys()), {"1", "2", "4"})

        sampler = batched_server._get_noise_sampler()
        cache_after_warmup = sampler._cache_size()
        self.assertEqual(cache_after_warmup, 4)

        out = runner.infer_batch([_sample_obs(0.1), _sample_obs(0.2), _sample_obs(0.3)])
        self.assertEqual(len(out), 3)
        self.assertEqual(out[0]["server_timing"]["batch_size"], 3)
        self.assertEqual(out[0]["server_timing"]["padded_batch_size"], 4)
        self.assertEqual(sampler._cache_size(), cache_after_warmup)

    def test_non_finite_output_rejected_with_per_item_isolation(self):
        policy = _make_fake_policy(seed=17)

        def flaky_output_transform(out):
            actions = np.asarray(out["actions"], dtype=np.float32)
            state_val = float(np.asarray(out["state"])[0])
            if state_val < 0:
                actions = actions.copy()
                actions[0, 0] = np.nan
            elif state_val > 5:
                actions = actions.copy()
                actions[0, 0] = np.inf
            return {"actions": actions}

        policy._output_transform = flaky_output_transform
        runner = batched_server.BatchedPolicyRunner(policy, max_batch_size=4)
        pairs = runner.infer_batch_isolated([
            _sample_obs(-1.0),
            _sample_obs(1.0),
            _sample_obs(6.0),
        ])
        self.assertIsNone(pairs[0][0])
        self.assertIsInstance(pairs[0][1], ValueError)
        self.assertIn("non-finite", str(pairs[0][1]))
        self.assertIsNone(pairs[1][1])
        self.assertTrue(np.all(np.isfinite(pairs[1][0]["actions"])))
        self.assertIsNone(pairs[2][0])
        self.assertIsInstance(pairs[2][1], ValueError)


if __name__ == "__main__":
    unittest.main()
