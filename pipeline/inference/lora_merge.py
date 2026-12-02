"""Lossless in-memory LoRA weight merging for JAX OpenPI policies."""
import dataclasses
import gc
import numpy as np


def has_lora_variants(model_config) -> bool:
    """Return True if either PaliGemma or the action expert uses a LoRA variant."""
    paligemma = str(getattr(model_config, "paligemma_variant", "") or "")
    action_expert = str(getattr(model_config, "action_expert_variant", "") or "")
    return "lora" in paligemma or "lora" in action_expert


def _strip_lora_suffix(variant: str) -> str:
    return variant[:-5] if variant.endswith("_lora") else variant


def strip_lora_variants(model_config):
    """Return a copy of model_config with trailing '_lora' suffixes removed from expert variants."""
    paligemma = str(getattr(model_config, "paligemma_variant", "") or "")
    action_expert = str(getattr(model_config, "action_expert_variant", "") or "")
    return dataclasses.replace(
        model_config,
        paligemma_variant=_strip_lora_suffix(paligemma),
        action_expert_variant=_strip_lora_suffix(action_expert),
    )


def _merge_weight_pair(w, a, b, scale: float = 1.0, *, free_inputs: bool = False):
    """Return (w + matmul(a, b) * scale) computed in float32, cast back to w.dtype."""
    if w.ndim < 2 or a.ndim != w.ndim or b.ndim != w.ndim:
        raise ValueError(f"Mismatched dimensions for LoRA merge: w={w.shape}, a={a.shape}, b={b.shape}")
    if a.shape[:-1] != w.shape[:-1] or b.shape[:-2] != w.shape[:-2] or b.shape[-1] != w.shape[-1] or a.shape[-1] != b.shape[-2]:
        raise ValueError(f"Incompatible shapes for LoRA merge: w={w.shape}, a={a.shape}, b={b.shape}")

    scale_val = float(scale)
    is_numpy = isinstance(w, np.ndarray) and isinstance(a, np.ndarray) and isinstance(b, np.ndarray)
    if is_numpy:
        merged = w.astype(np.float32) + np.matmul(a.astype(np.float32), b.astype(np.float32)) * scale_val
        return merged.astype(w.dtype)

    import jax
    import jax.numpy as jnp

    # Compute on CPU when available so GPU VRAM is never forced to hold both unmerged and merged copies.
    cpu_devices = jax.devices("cpu")
    target_device = cpu_devices[0] if cpu_devices else None
    w_src, a_src, b_src = w, a, b
    if target_device is not None:
        w_arr = jax.device_put(w, target_device)
        a_arr = jax.device_put(a, target_device)
        b_arr = jax.device_put(b, target_device)
        if free_inputs:
            for buf in (w_src, a_src, b_src):
                if hasattr(buf, "delete") and not getattr(buf, "is_deleted", lambda: True)():
                    buf.delete()
    else:
        w_arr = jnp.asarray(w)
        a_arr = jnp.asarray(a)
        b_arr = jnp.asarray(b)

    with jax.default_device(target_device) if target_device is not None else _nullcontext():
        if w_arr.ndim >= 3 and w_arr.shape[0] > 1:
            slices = []
            for idx in range(w_arr.shape[0]):
                delta = jnp.matmul(a_arr[idx].astype(jnp.float32), b_arr[idx].astype(jnp.float32)) * scale_val
                slices.append((w_arr[idx].astype(jnp.float32) + delta).astype(w_arr.dtype))
            return jnp.stack(slices, axis=0)
        delta = jnp.matmul(a_arr.astype(jnp.float32), b_arr.astype(jnp.float32)) * scale_val
        return (w_arr.astype(jnp.float32) + delta).astype(w_arr.dtype)


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *_exc):
        return False


def _assert_no_lora_keys(tree, prefix: str = ""):
    if not isinstance(tree, dict):
        return
    for key, value in tree.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if "lora" in str(key).lower():
            raise ValueError(f"Unmerged LoRA parameter key remains: {path}")
        if isinstance(value, dict):
            _assert_no_lora_keys(value, path)


def _expert_lora_configs(model_config):
    from openpi.models import gemma as _gemma

    variants = (
        (0, "", str(getattr(model_config, "paligemma_variant", "") or "")),
        (1, "_1", str(getattr(model_config, "action_expert_variant", "") or "")),
    )
    configs = {}
    for idx, suffix, variant in variants:
        gemma_cfg = _gemma.get_config(variant)
        configs[idx] = (suffix, variant, dict(gemma_cfg.lora_configs or {}))
    return configs


def merge_lora_params(params: dict, model_config, *, free_inputs: bool = False):
    """Merge OpenPI Gemma/ActionExpert LoRA parameters into base weights without mutating params."""
    merged = dict(params)
    pali = dict(merged["PaliGemma"])
    llm = dict(pali["llm"])
    layers = dict(llm["layers"])
    merged["PaliGemma"] = pali
    pali["llm"] = llm
    llm["layers"] = layers

    expert_cfgs = _expert_lora_configs(model_config)
    merged_tensors = 0

    if "attn" in layers and isinstance(layers["attn"], dict):
        attn = dict(layers["attn"])
        layers["attn"] = attn
        for _idx, (suffix, _variant, lora_cfgs) in expert_cfgs.items():
            attn_lora = lora_cfgs.get("attn")
            if attn_lora is None:
                continue
            if tuple(attn_lora.axes) != (-2, -1):
                raise ValueError(f"Unsupported LoRA axes for attention: {attn_lora.axes}")
            scale = float(attn_lora.scaling_value)
            for base_name in ("q_einsum", "kv_einsum", "qkv_einsum", "attn_vec_einsum"):
                mod_name = f"{base_name}{suffix}"
                if mod_name not in attn:
                    continue
                mod = dict(attn[mod_name])
                if "lora_a" in mod or "lora_b" in mod:
                    if "lora_a" not in mod or "lora_b" not in mod or "w" not in mod:
                        raise ValueError(f"Incomplete attention LoRA parameters in {mod_name}: {list(mod)}")
                    mod["w"] = _merge_weight_pair(
                        mod["w"], mod.pop("lora_a"), mod.pop("lora_b"), scale=scale, free_inputs=free_inputs
                    )
                    attn[mod_name] = mod
                    merged_tensors += 1

    for idx, (suffix, _variant, lora_cfgs) in expert_cfgs.items():
        ffn_lora = lora_cfgs.get("ffn")
        if ffn_lora is None:
            continue
        if tuple(ffn_lora.axes) != (-2, -1):
            raise ValueError(f"Unsupported LoRA axes for FFN: {ffn_lora.axes}")
        mlp_name = f"mlp{suffix}"
        if mlp_name not in layers or not isinstance(layers[mlp_name], dict):
            continue
        mlp = dict(layers[mlp_name])
        layers[mlp_name] = mlp
        for weight_key in ("gating_einsum", "linear"):
            key_a = f"{weight_key}_lora_a"
            key_b = f"{weight_key}_lora_b"
            if key_a in mlp or key_b in mlp:
                if key_a not in mlp or key_b not in mlp or weight_key not in mlp:
                    raise ValueError(f"Incomplete FFN LoRA parameters in {mlp_name}.{weight_key}")
                # Upstream openpi.models.lora.FeedForward._dot adds dot(dot(x, a), b) with implicit scale 1.0.
                mlp[weight_key] = _merge_weight_pair(
                    mlp[weight_key], mlp.pop(key_a), mlp.pop(key_b), scale=1.0, free_inputs=free_inputs
                )
                merged_tensors += 1

    _assert_no_lora_keys(merged)
    info = {
        "enabled": True,
        "merged_tensors": merged_tensors,
        "paligemma_variant": expert_cfgs[0][1],
        "action_expert_variant": expert_cfgs[1][1],
    }
    return merged, info


def apply_lora_merge(policy, model_config):
    """Merge LoRA weights in-place on a loaded JAX OpenPI Policy and rebuild non-LoRA inference graph."""
    if getattr(policy, "_is_pytorch_model", False):
        raise NotImplementedError("In-memory LoRA merge is supported for JAX policies only")
    if not has_lora_variants(model_config):
        return {"enabled": False, "reason": "no_lora_variants"}

    import flax.nnx as nnx
    import jax
    from openpi.shared import nnx_utils

    _, state = nnx.split(policy._model)
    raw_params = state.to_pure_dict()
    policy._model = None
    policy._sample_actions = None
    del state
    gc.collect()

    merged_params, info = merge_lora_params(raw_params, model_config, free_inputs=True)
    del raw_params
    gc.collect()

    gpu_devices = jax.devices("gpu")
    if gpu_devices:
        merged_params = jax.device_put(merged_params, gpu_devices[0])

    merged_config = strip_lora_variants(model_config)
    merged_model = merged_config.load(merged_params, remove_extra_params=False)
    del merged_params
    gc.collect()

    policy._model = merged_model
    policy._sample_actions = nnx_utils.module_jit(merged_model.sample_actions)
    return info
