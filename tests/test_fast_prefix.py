"""Unit tests for fast-prefix inference, LRU prompt caching, camera pruning, and JIT noise sampling."""
import types
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from pipeline.inference import batched_server, fast_prefix


class _FakeSentencePiece:
    def encode(self, text, add_bos=False):
        base = [ord(ch) % 200 + 1 for ch in text]
        return ([1] + base) if add_bos else base


class FastPrefixTests(unittest.TestCase):
    def test_cached_tokenize_prompt_matches_padding_truncation_and_caches(self):
        tok = fast_prefix._CachedTokenizePrompt(_FakeSentencePiece(), max_len=16)
        out1 = tok({"state": np.zeros(8), "prompt": "  pick_cup \n "})
        out2 = tok({"state": np.zeros(8), "prompt": "  pick_cup \n "})

        self.assertNotIn("prompt", out1)
        self.assertEqual(out1["tokenized_prompt"].shape, (16,))
        self.assertEqual(out1["tokenized_prompt_mask"].shape, (16,))
        self.assertGreaterEqual(tok.cache_info().hits, 1)
        np.testing.assert_array_equal(out1["tokenized_prompt"], out2["tokenized_prompt"])
        np.testing.assert_array_equal(out1["tokenized_prompt_mask"], out2["tokenized_prompt_mask"])
        self.assertFalse(out1["tokenized_prompt"].flags.writeable)
        self.assertFalse(out1["tokenized_prompt_mask"].flags.writeable)

        long_out = tok({"prompt": "a" * 40})
        self.assertEqual(long_out["tokenized_prompt"].shape, (16,))
        self.assertTrue(bool(np.all(long_out["tokenized_prompt_mask"])))
        self.assertTrue(tok.last_truncated)
        self.assertEqual(tok.last_token_len, 42)
        tok({"prompt": "a" * 40})
        tok({"prompt": "b" * 30})
        stats = tok.truncation_stats()
        self.assertEqual(stats["max_len"], 16)
        self.assertEqual(stats["truncated_calls"], 3)
        self.assertEqual(stats["truncated_unique_prompts"], 2)
        self.assertEqual(stats["max_seen_token_len"], 42)

    def test_prune_masked_cameras_drops_inactive_and_rejects_active(self):
        pruner = fast_prefix._PruneMaskedCameras(("base_0_rgb", "left_wrist_0_rgb"))
        sample = {
            "state": np.zeros(32, dtype=np.float32),
            "image": {
                "base_0_rgb": np.zeros((4, 4, 3), dtype=np.uint8),
                "left_wrist_0_rgb": np.ones((4, 4, 3), dtype=np.uint8),
                "right_wrist_0_rgb": np.zeros((4, 4, 3), dtype=np.uint8),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.False_,
            },
        }
        pruned = pruner(sample)
        self.assertEqual(set(pruned["image"].keys()), {"base_0_rgb", "left_wrist_0_rgb"})
        self.assertEqual(set(pruned["image_mask"].keys()), {"base_0_rgb", "left_wrist_0_rgb"})

        bad = {
            **sample,
            "image_mask": {**sample["image_mask"], "right_wrist_0_rgb": np.True_},
        }
        with self.assertRaisesRegex(ValueError, "image_mask=True"):
            pruner(bad)

    def test_split_and_sample_noise_matches_sequential_split_exactly(self):
        sampler = batched_server._get_noise_sampler()
        for k, bucket in ((1, 1), (2, 2), (3, 4), (4, 4)):
            with self.subTest(k=k, bucket=bucket):
                seq_rng = jax.random.key(123)
                expected_chunks = []
                last_sub = None
                for _ in range(k):
                    seq_rng, sub = jax.random.split(seq_rng)
                    last_sub = sub
                    expected_chunks.append(jax.random.normal(sub, (10, 32)))
                for _ in range(bucket - k):
                    expected_chunks.append(jnp.zeros((10, 32), dtype=jnp.float32))
                expected_noise = jnp.stack(expected_chunks, axis=0)

                next_rng, dummy_rng, got_noise = sampler(jax.random.key(123), k, bucket, 10, 32)
                self.assertTrue(bool(jnp.array_equal(jax.random.key_data(next_rng), jax.random.key_data(seq_rng))))
                self.assertTrue(bool(jnp.array_equal(jax.random.key_data(dummy_rng), jax.random.key_data(last_sub))))
                self.assertEqual(float(jnp.max(jnp.abs(got_noise - expected_noise))), 0.0)

    def test_runner_prefers_fused_sample_actions_from_dict_with_uint8_inputs(self):
        seen_dtypes = []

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

        def fused_sample(rng, batched_inputs, *, num_steps=10, noise=None):
            del rng, num_steps
            seen_dtypes.append(batched_inputs["image"]["base_0_rgb"].dtype)
            return noise[:, :, :7] + 1.0

        def slow_sample(*_args, **_kwargs):
            raise AssertionError("Should use _sample_actions_from_dict when present")

        policy = types.SimpleNamespace(
            _model=types.SimpleNamespace(action_horizon=10, action_dim=7),
            _input_transform=input_transform,
            _output_transform=lambda out: {"actions": np.asarray(out["actions"], dtype=np.float32)},
            _sample_actions=slow_sample,
            _sample_actions_from_dict=fused_sample,
            _sample_kwargs={"num_steps": 10},
            _rng=jax.random.key(0),
            _is_pytorch_model=False,
        )
        runner = batched_server.BatchedPolicyRunner(policy, max_batch_size=2)
        obs = {
            "observation/state": np.zeros(8, dtype=np.float32),
            "observation/image": np.zeros((4, 4, 3), dtype=np.uint8),
            "observation/wrist_image": np.zeros((4, 4, 3), dtype=np.uint8),
            "prompt": "demo",
        }
        out = runner.infer_batch([obs])
        self.assertEqual(seen_dtypes, [jnp.uint8])
        self.assertEqual(out[0]["actions"].shape, (10, 7))

    def test_runner_flags_prompt_truncation_in_server_timing(self):
        tok = fast_prefix._CachedTokenizePrompt(_FakeSentencePiece(), max_len=16)

        def input_transform(obs):
            tokenized = tok({"prompt": obs["prompt"]})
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
                "tokenized_prompt": tokenized["tokenized_prompt"],
                "tokenized_prompt_mask": tokenized["tokenized_prompt_mask"],
            }

        def fused_sample(rng, batched_inputs, *, num_steps=10, noise=None):
            del rng, batched_inputs, num_steps
            return noise[:, :, :7]

        policy = types.SimpleNamespace(
            _model=types.SimpleNamespace(action_horizon=10, action_dim=7),
            _input_transform=input_transform,
            _output_transform=lambda out: {"actions": np.asarray(out["actions"], dtype=np.float32)},
            _sample_actions=fused_sample,
            _sample_actions_from_dict=fused_sample,
            _sample_kwargs={"num_steps": 10},
            _fast_prefix_tokenizer=tok,
            _rng=jax.random.key(0),
            _is_pytorch_model=False,
        )
        runner = batched_server.BatchedPolicyRunner(policy, max_batch_size=2)
        base_obs = {
            "observation/state": np.zeros(8, dtype=np.float32),
            "observation/image": np.zeros((4, 4, 3), dtype=np.uint8),
            "observation/wrist_image": np.zeros((4, 4, 3), dtype=np.uint8),
        }
        out = runner.infer_batch([
            {**base_obs, "prompt": "short"},
            {**base_obs, "prompt": "very_long_prompt_" + ("x" * 30)},
        ])
        self.assertNotIn("prompt_truncated", out[0]["server_timing"])
        self.assertTrue(out[1]["server_timing"]["prompt_truncated"])
        self.assertGreater(out[1]["server_timing"]["prompt_token_len"], 16)


if __name__ == "__main__":
    unittest.main()
