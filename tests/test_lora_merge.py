"""Unit tests for lossless in-memory LoRA weight merging."""
import dataclasses
import types
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import gemma as _gemma
from openpi.models import lora as _lora
from openpi.models import pi0_config as _pi0_config

from pipeline.inference import lora_merge


class LoRAMergeTests(unittest.TestCase):
    def test_has_and_strip_lora_variants(self):
        cfg = _pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        )
        self.assertTrue(lora_merge.has_lora_variants(cfg))
        stripped = lora_merge.strip_lora_variants(cfg)
        self.assertEqual(stripped.paligemma_variant, "gemma_2b")
        self.assertEqual(stripped.action_expert_variant, "gemma_300m")
        self.assertEqual(stripped.action_horizon, 10)
        self.assertFalse(lora_merge.has_lora_variants(stripped))

    def test_einsum_merge_matches_upstream_lora_einsum_across_dtypes_and_scales(self):
        rng = np.random.default_rng(7)
        for dtype, tol in ((jnp.float32, 1e-5), (jnp.bfloat16, 2e-2)):
            for rank, alpha in ((8, 8.0), (8, 24.0)):
                with self.subTest(dtype=str(dtype), rank=rank, alpha=alpha):
                    lora_cfg = _lora.LoRAConfig(rank=rank, alpha=alpha)
                    shape = (4, 32, 16)
                    w = jnp.asarray(rng.normal(0, 0.2, size=shape), dtype=dtype)
                    a = jnp.asarray(rng.normal(0, 0.1, size=(4, 32, rank)), dtype=dtype)
                    b = jnp.asarray(rng.normal(0, 0.1, size=(4, rank, 16)), dtype=dtype)
                    x = jnp.asarray(rng.normal(0, 0.5, size=(2, 5, 32)), dtype=dtype)

                    with jax.default_matmul_precision("highest" if dtype == jnp.float32 else "default"):
                        mod_lora = _lora.Einsum(shape=shape, lora_config=lora_cfg)
                        vars_lora = {"params": {"w": w, "lora_a": a, "lora_b": b}}
                        y_lora = mod_lora.apply(vars_lora, "BTD,NDH->BTNH", x)

                        w_merged = lora_merge._merge_weight_pair(w, a, b, scale=lora_cfg.scaling_value)
                        self.assertEqual(w_merged.dtype, w.dtype)
                        mod_base = _lora.Einsum(shape=shape, lora_config=None)
                        y_merged = mod_base.apply({"params": {"w": w_merged}}, "BTD,NDH->BTNH", x)

                    max_diff = float(jnp.max(jnp.abs(y_lora.astype(jnp.float32) - y_merged.astype(jnp.float32))))
                    self.assertLess(max_diff, tol)

    def test_feedforward_merge_matches_upstream_lora_feedforward(self):
        rng = np.random.default_rng(11)
        features, hidden_dim, rank = 32, 64, 8
        lora_cfg = _lora.LoRAConfig(rank=rank, alpha=16.0)
        for dtype, tol in ((jnp.float32, 1e-5), (jnp.bfloat16, 2e-2)):
            with self.subTest(dtype=str(dtype)):
                wg = jnp.asarray(rng.normal(0, 0.2, size=(2, features, hidden_dim)), dtype=dtype)
                wg_a = jnp.asarray(rng.normal(0, 0.1, size=(2, features, rank)), dtype=dtype)
                wg_b = jnp.asarray(rng.normal(0, 0.1, size=(2, rank, hidden_dim)), dtype=dtype)
                wl = jnp.asarray(rng.normal(0, 0.2, size=(hidden_dim, features)), dtype=dtype)
                wl_a = jnp.asarray(rng.normal(0, 0.1, size=(hidden_dim, rank)), dtype=dtype)
                wl_b = jnp.asarray(rng.normal(0, 0.1, size=(rank, features)), dtype=dtype)
                x = jnp.asarray(rng.normal(0, 0.5, size=(2, 5, features)), dtype=dtype)

                with jax.default_matmul_precision("highest" if dtype == jnp.float32 else "default"):
                    mod_lora = _lora.FeedForward(features=features, hidden_dim=hidden_dim, lora_config=lora_cfg)
                    vars_lora = {
                        "params": {
                            "gating_einsum": wg,
                            "gating_einsum_lora_a": wg_a,
                            "gating_einsum_lora_b": wg_b,
                            "linear": wl,
                            "linear_lora_a": wl_a,
                            "linear_lora_b": wl_b,
                        }
                    }
                    y_lora = mod_lora.apply(vars_lora, x)

                    wg_merged = lora_merge._merge_weight_pair(wg, wg_a, wg_b, scale=1.0)
                    wl_merged = lora_merge._merge_weight_pair(wl, wl_a, wl_b, scale=1.0)
                    mod_base = _gemma.FeedForward(features=features, hidden_dim=hidden_dim)
                    y_merged = mod_base.apply({"params": {"gating_einsum": wg_merged, "linear": wl_merged}}, x)

                max_diff = float(jnp.max(jnp.abs(y_lora.astype(jnp.float32) - y_merged.astype(jnp.float32))))
                self.assertLess(max_diff, tol)

    def test_merge_lora_params_strips_all_lora_keys_and_guards_leftovers(self):
        cfg = _pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        )

        def pair(shape, rank):
            w = np.ones(shape, dtype=np.float32)
            a = np.full((*shape[:-1], rank), 0.1, dtype=np.float32)
            b = np.full((*shape[:-2], rank, shape[-1]), 0.2, dtype=np.float32)
            return w, a, b

        params = {
            "PaliGemma": {
                "img": {"kernel": np.zeros((4, 4), dtype=np.float32)},
                "llm": {
                    "layers": {
                        "attn": {},
                        "mlp": {},
                        "mlp_1": {},
                    }
                },
            }
        }
        attn = params["PaliGemma"]["llm"]["layers"]["attn"]
        for suffix, rank, d in (("", 16, 20), ("_1", 32, 12)):
            for key, shape in (
                (f"q_einsum{suffix}", (2, 4, d, 8)),
                (f"kv_einsum{suffix}", (2, 2, 1, d, 8)),
                (f"attn_vec_einsum{suffix}", (2, 4, 8, d)),
            ):
                w, a, b = pair(shape, rank)
                attn[key] = {"w": w, "lora_a": a, "lora_b": b}
            mlp = params["PaliGemma"]["llm"]["layers"][f"mlp{suffix}"]
            gw, ga, gb = pair((2, 2, d, d * 2), rank)
            lw, la, lb = pair((2, d * 2, d), rank)
            mlp["gating_einsum"] = gw
            mlp["gating_einsum_lora_a"] = ga
            mlp["gating_einsum_lora_b"] = gb
            mlp["linear"] = lw
            mlp["linear_lora_a"] = la
            mlp["linear_lora_b"] = lb

        merged, info = lora_merge.merge_lora_params(params, cfg)
        self.assertTrue(info["enabled"])
        self.assertEqual(info["merged_tensors"], 10)
        self.assertEqual(info["paligemma_variant"], "gemma_2b_lora")
        self.assertEqual(info["action_expert_variant"], "gemma_300m_lora")
        # Original tree remains untouched.
        self.assertIn("lora_a", params["PaliGemma"]["llm"]["layers"]["attn"]["q_einsum"])
        self.assertNotIn("lora_a", merged["PaliGemma"]["llm"]["layers"]["attn"]["q_einsum"])
        self.assertAlmostEqual(
            float(merged["PaliGemma"]["llm"]["layers"]["attn"]["q_einsum"]["w"][0, 0, 0, 0]),
            1.0 + 16 * 0.1 * 0.2,
            places=5,
        )

        # Residual unexpected LoRA keys trigger explicit ValueError.
        params["PaliGemma"]["img"]["unexpected_lora_a"] = np.zeros((2, 2), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "Unmerged LoRA"):
            lora_merge.merge_lora_params(params, cfg)

    def test_apply_lora_merge_noop_for_non_lora_and_rejects_pytorch(self):
        non_lora_cfg = _pi0_config.Pi0Config(pi05=True, action_horizon=10)
        jax_policy = types.SimpleNamespace(_is_pytorch_model=False)
        res = lora_merge.apply_lora_merge(jax_policy, non_lora_cfg)
        self.assertEqual(res, {"enabled": False, "reason": "no_lora_variants"})

        pt_policy = types.SimpleNamespace(_is_pytorch_model=True)
        with self.assertRaises(NotImplementedError):
            lora_merge.apply_lora_merge(pt_policy, non_lora_cfg)


if __name__ == "__main__":
    unittest.main()
