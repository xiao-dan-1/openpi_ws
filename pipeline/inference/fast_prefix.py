"""Inference-time prefix acceleration for pi05_libero without modifying upstream OpenPI."""
import functools
import logging

DEFAULT_ACTIVE_CAMERAS = ("base_0_rgb", "left_wrist_0_rgb")
DEFAULT_FAST_MAX_TOKEN_LEN = 48


class _CachedTokenizePrompt:
    """Drop-in replacement for openpi.transforms.TokenizePrompt with tight max_len and LRU cache."""

    def __init__(self, sp_processor, *, max_len=DEFAULT_FAST_MAX_TOKEN_LEN):
        import numpy as np

        self._sp = sp_processor
        self._max_len = int(max_len)
        self._truncated_calls = 0
        self._truncated_prompts = set()
        self._max_seen_token_len = 0
        self.last_truncated = False
        self.last_token_len = 0

        @functools.lru_cache(maxsize=256)
        def _encode_cached(prompt):
            cleaned_text = prompt.strip().replace("_", " ").replace("\n", " ")
            tokens = self._sp.encode(cleaned_text, add_bos=True) + self._sp.encode("\n")
            tokens_len = len(tokens)
            if tokens_len < self._max_len:
                padding = [False] * (self._max_len - tokens_len)
                mask = [True] * tokens_len + padding
                tokens = tokens + padding
            else:
                if tokens_len > self._max_len:
                    logging.warning(
                        "Token length (%d) exceeds fast max length (%d), truncating.",
                        tokens_len,
                        self._max_len,
                    )
                tokens = tokens[: self._max_len]
                mask = [True] * self._max_len
            tok_arr = np.asarray(tokens)
            mask_arr = np.asarray(mask)
            tok_arr.setflags(write=False)
            mask_arr.setflags(write=False)
            return tok_arr, mask_arr, tokens_len

        self._encode_cached = _encode_cached

    def cache_info(self):
        return self._encode_cached.cache_info()

    def truncation_stats(self):
        """Return cumulative prompt truncation statistics observed by this tokenizer."""
        return {
            "max_len": self._max_len,
            "truncated_calls": self._truncated_calls,
            "truncated_unique_prompts": len(self._truncated_prompts),
            "max_seen_token_len": self._max_seen_token_len,
        }

    def __call__(self, data):
        data = dict(data)
        prompt = data.pop("prompt", None)
        if prompt is None:
            raise ValueError("Prompt is required")
        if not isinstance(prompt, str):
            prompt = prompt.item()
        tokens, token_masks, tokens_len = self._encode_cached(prompt)
        self.last_token_len = tokens_len
        self.last_truncated = tokens_len > self._max_len
        self._max_seen_token_len = max(self._max_seen_token_len, tokens_len)
        if self.last_truncated:
            self._truncated_calls += 1
            if len(self._truncated_prompts) < 256:
                self._truncated_prompts.add(prompt)
        return {**data, "tokenized_prompt": tokens, "tokenized_prompt_mask": token_masks}


class _PruneMaskedCameras:
    """Drop cameras outside active_cameras after asserting their image_mask is False."""

    def __init__(self, active_cameras=DEFAULT_ACTIVE_CAMERAS):
        self.active_cameras = tuple(active_cameras)

    def __call__(self, data):
        images = data["image"]
        masks = data["image_mask"]
        for cam in self.active_cameras:
            if cam not in images or cam not in masks:
                raise KeyError(f"Expected active camera {cam!r} in observation images/masks")
        for key in images:
            if key not in self.active_cameras and bool(masks[key]):
                raise ValueError(f"Cannot skip active camera {key!r} with image_mask=True")
        out = dict(data)
        out["image"] = {cam: images[cam] for cam in self.active_cameras}
        out["image_mask"] = {cam: masks[cam] for cam in self.active_cameras}
        return out


def _build_fast_prefix_module(model, active_cameras):
    import einops
    import flax.nnx as nnx
    import jax
    import jax.numpy as jnp
    from openpi.models import model as _model
    from openpi.models import pi0 as _pi0
    from openpi.shared import image_tools as _image_tools

    class _FastPrefixModule(nnx.Module):
        """Executes Pi05 inference over active cameras only, with optional fused uint8->f32 norm."""

        def __init__(self, base_model, cameras):
            self.model = base_model
            self.active_cameras = tuple(cameras)

        def _prepare_observation(self, observation):
            out_images = {}
            out_masks = {}
            batch_shape = observation.state.shape[:-1]
            for name in self.active_cameras:
                image = observation.images[name]
                if image.shape[1:3] != _model.IMAGE_RESOLUTION:
                    image = _image_tools.resize_with_pad(image, *_model.IMAGE_RESOLUTION)
                out_images[name] = image
                if name in observation.image_masks:
                    out_masks[name] = jnp.asarray(observation.image_masks[name], dtype=jnp.bool_)
                else:
                    out_masks[name] = jnp.ones(batch_shape, dtype=jnp.bool_)
            return _model.Observation(
                images=out_images,
                image_masks=out_masks,
                state=observation.state,
                tokenized_prompt=observation.tokenized_prompt,
                tokenized_prompt_mask=observation.tokenized_prompt_mask,
                token_ar_mask=observation.token_ar_mask,
                token_loss_mask=observation.token_loss_mask,
            )

        def sample_actions(self, rng, observation, *, num_steps=10, noise=None):
            observation = self._prepare_observation(observation)
            dt = -1.0 / num_steps
            batch_size = observation.state.shape[0]
            if noise is None:
                noise = jax.random.normal(rng, (batch_size, self.model.action_horizon, self.model.action_dim))

            tokens = []
            input_mask = []
            ar_mask = []
            for name in self.active_cameras:
                image_tokens, _ = self.model.PaliGemma.img(observation.images[name], train=False)
                tokens.append(image_tokens)
                input_mask.append(
                    einops.repeat(observation.image_masks[name], "b -> b s", s=image_tokens.shape[1])
                )
                ar_mask += [False] * image_tokens.shape[1]

            if observation.tokenized_prompt is not None:
                tokenized_inputs = self.model.PaliGemma.llm(observation.tokenized_prompt, method="embed")
                tokens.append(tokenized_inputs)
                input_mask.append(observation.tokenized_prompt_mask)
                ar_mask += [False] * tokenized_inputs.shape[1]

            prefix_tokens = jnp.concatenate(tokens, axis=1)
            prefix_mask = jnp.concatenate(input_mask, axis=1)
            prefix_ar_mask = jnp.array(ar_mask)
            prefix_attn_mask = _pi0.make_attn_mask(prefix_mask, prefix_ar_mask)
            positions = jnp.cumsum(prefix_mask, axis=1) - 1
            _, kv_cache = self.model.PaliGemma.llm(
                [prefix_tokens, None], mask=prefix_attn_mask, positions=positions
            )

            def step(carry):
                x_t, time = carry
                suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.model.embed_suffix(
                    observation, x_t, jnp.broadcast_to(time, batch_size)
                )
                suffix_attn_mask = _pi0.make_attn_mask(suffix_mask, suffix_ar_mask)
                prefix_attn_mask_s = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
                full_attn_mask = jnp.concatenate([prefix_attn_mask_s, suffix_attn_mask], axis=-1)
                pos_s = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
                (_, suffix_out), _ = self.model.PaliGemma.llm(
                    [None, suffix_tokens],
                    mask=full_attn_mask,
                    positions=pos_s,
                    kv_cache=kv_cache,
                    adarms_cond=[None, adarms_cond],
                )
                v_t = self.model.action_out_proj(suffix_out[:, -self.model.action_horizon :])
                return x_t + dt * v_t, time + dt

            def cond(carry):
                _, time = carry
                return time >= -dt / 2

            x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
            return x_0

        def sample_actions_from_dict(self, rng, batched_inputs, *, num_steps=10, noise=None):
            images = {}
            for key in self.active_cameras:
                img = batched_inputs["image"][key]
                if img.dtype == jnp.uint8:
                    img = img.astype(jnp.float32) / 255.0 * 2.0 - 1.0
                images[key] = img
            image_masks = {
                key: jnp.asarray(batched_inputs["image_mask"][key], dtype=jnp.bool_)
                for key in self.active_cameras
            }
            observation = _model.Observation(
                images=images,
                image_masks=image_masks,
                state=batched_inputs["state"],
                tokenized_prompt=batched_inputs.get("tokenized_prompt"),
                tokenized_prompt_mask=batched_inputs.get("tokenized_prompt_mask"),
                token_ar_mask=batched_inputs.get("token_ar_mask"),
                token_loss_mask=batched_inputs.get("token_loss_mask"),
            )
            return self.sample_actions(rng, observation, num_steps=num_steps, noise=noise)

    return _FastPrefixModule(model, active_cameras)


def apply_fast_prefix(
    policy,
    *,
    active_cameras=DEFAULT_ACTIVE_CAMERAS,
    max_token_len=DEFAULT_FAST_MAX_TOKEN_LEN,
):
    """Enable 2-camera + tight-token + fused uint8 norm inference on a loaded Pi05 JAX policy."""
    if getattr(policy, "_is_pytorch_model", False):
        raise NotImplementedError("fast-prefix inference is supported for JAX policies only")
    if not getattr(policy._model, "pi05", False):
        raise ValueError("fast-prefix inference is supported for pi05 models only")
    max_len = int(max_token_len)
    if max_len < 32:
        raise ValueError(f"max_token_len must be >= 32, got {max_token_len}")

    from openpi import transforms as _transforms
    from openpi.shared import nnx_utils

    cameras = tuple(active_cameras)
    old_transforms = getattr(policy._input_transform, "transforms", None)
    if old_transforms is None:
        raise ValueError("Policy _input_transform does not expose a CompositeTransform sequence")

    new_transforms = []
    cached_tokenizer = None
    for tf in old_transforms:
        if isinstance(tf, _transforms.TokenizePrompt):
            if tf.discrete_state_input:
                raise ValueError("fast-prefix inference requires discrete_state_input=False")
            cached_tokenizer = _CachedTokenizePrompt(tf.tokenizer._tokenizer, max_len=max_len)
            new_transforms.append(cached_tokenizer)
        else:
            new_transforms.append(tf)
    if cached_tokenizer is None:
        raise ValueError("Could not locate TokenizePrompt in policy _input_transform")
    new_transforms.append(_PruneMaskedCameras(cameras))
    policy._input_transform = _transforms.compose(new_transforms)
    policy._fast_prefix_tokenizer = cached_tokenizer

    fast_module = _build_fast_prefix_module(policy._model, cameras)
    policy._sample_actions = nnx_utils.module_jit(fast_module.sample_actions)
    policy._sample_actions_from_dict = nnx_utils.module_jit(fast_module.sample_actions_from_dict)
    return {
        "enabled": True,
        "active_cameras": list(cameras),
        "max_token_len": max_len,
        "fused_image_norm": True,
    }
