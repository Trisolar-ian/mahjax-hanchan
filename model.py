from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from mahjax_native.action_spec import get_action_dim

try:
    from flax import linen as nn
except ImportError as exc:  # pragma: no cover - exercised when optional dep is absent.
    raise ImportError("mahjax_native.model requires flax") from exc


@dataclass(frozen=True)
class PolicyConfig:
    env_id: str = "red_mahjong"
    action_dim: int | None = None
    hidden_dim: int = 256
    embedding_dim: int = 128
    num_layers: int = 2
    dtype: str = "float32"
    context_feature_path_order: tuple[str, ...] = ()

    @property
    def resolved_action_dim(self) -> int:
        return get_action_dim(self.env_id) if self.action_dim is None else int(self.action_dim)


def _path_to_sort_key(path) -> str:
    parts = []
    for key in path:
        name = getattr(key, "name", None)
        idx = getattr(key, "idx", None)
        key_value = getattr(key, "key", None)
        if name is not None:
            parts.append(str(name))
        elif idx is not None:
            parts.append(f"{idx:08d}")
        elif key_value is not None:
            parts.append(str(key_value))
        else:
            parts.append(str(key))
    return ".".join(parts)


def _is_context_obs_path(path) -> bool:
    if not path:
        return False
    first = path[0]
    name = getattr(first, "name", None)
    idx = getattr(first, "idx", None)
    key_value = getattr(first, "key", None)
    if name is not None:
        value = str(name)
    elif idx is not None:
        value = str(idx)
    elif key_value is not None:
        value = str(key_value)
    else:
        value = str(first)
    return value.startswith("ctx_")


def flatten_obs_for_mlp(obs):
    leaves = jax.tree_util.tree_flatten_with_path(obs)[0]
    arrays = [(path, jnp.asarray(leaf)) for path, leaf in leaves]
    batch_size = 1
    for _path, arr in arrays:
        if arr.ndim >= 2:
            batch_size = int(arr.shape[0])
            break
    features = []
    paths = []
    for path, arr in sorted(arrays, key=lambda item: (_is_context_obs_path(item[0]), _path_to_sort_key(item[0]))):
        if arr.dtype == jnp.bool_:
            arr = arr.astype(jnp.float32)
        else:
            arr = arr.astype(jnp.float32)
        if arr.ndim == 0:
            arr = jnp.broadcast_to(arr.reshape((1, 1)), (batch_size, 1))
        elif arr.ndim == 1 and batch_size > 1 and arr.shape[0] == batch_size:
            arr = arr.reshape((batch_size, 1))
        elif arr.ndim == 1:
            arr = arr[None, :]
            if batch_size > 1:
                arr = jnp.broadcast_to(arr, (batch_size, arr.shape[-1]))
        else:
            arr = arr.reshape((arr.shape[0], -1))
        features.append(arr)
        paths.append(_path_to_sort_key(path))
    if not features:
        raise ValueError("observation has no leaves")
    return jnp.concatenate(features, axis=-1), tuple(paths)


class MortalJaxPolicy20M(nn.Module):
    config: PolicyConfig

    @nn.compact
    def __call__(self, obs: Any, train: bool = False):
        del train
        x, _paths = flatten_obs_for_mlp(obs)
        dtype = getattr(jnp, self.config.dtype)
        x = x.astype(dtype)
        for _ in range(int(self.config.num_layers)):
            x = nn.Dense(int(self.config.hidden_dim), dtype=dtype)(x)
            x = nn.relu(x)
        logits = nn.Dense(self.config.resolved_action_dim, dtype=dtype)(x)
        value = nn.Dense(1, dtype=dtype)(x).squeeze(-1)
        return logits.astype(jnp.float32), value.astype(jnp.float32)


def mask_logits(logits, legal_mask, neg: float = -1e9):
    return jnp.where(legal_mask.astype(jnp.bool_), logits, jnp.asarray(neg, dtype=logits.dtype))


def distribution_logits(logits, legal_mask, temperature: float = 1.0):
    if temperature <= 0:
        raise ValueError("temperature must be positive for sampling")
    return mask_logits(logits / temperature, legal_mask)


def sample_masked_action(logits, legal_mask, rng, temperature: float = 1.0):
    behavior_logits = distribution_logits(logits, legal_mask, temperature)
    return jax.random.categorical(rng, behavior_logits, axis=-1).astype(jnp.int32)


def greedy_masked_action(logits, legal_mask):
    return jnp.argmax(mask_logits(logits, legal_mask), axis=-1).astype(jnp.int32)


def gather_action_logp(behavior_logits, action):
    logp = jax.nn.log_softmax(behavior_logits, axis=-1)
    return jnp.take_along_axis(logp, action[..., None], axis=-1).squeeze(-1)


def validate_legal_mask_host(legal_mask) -> None:
    legal = jnp.asarray(legal_mask).astype(jnp.bool_)
    if bool(jnp.any(jnp.sum(legal, axis=-1) == 0)):
        raise ValueError("legal_mask contains an all-false row")


def apply_policy(
    model,
    params,
    obs,
    legal_mask,
    rng,
    *,
    mode: str = "sample",
    temperature: float = 1.0,
):
    logits, value = model.apply({"params": params}, obs, train=False)
    if mode == "argmax":
        behavior_logits = mask_logits(logits, legal_mask)
        action = jnp.argmax(behavior_logits, axis=-1).astype(jnp.int32)
    elif mode == "sample":
        behavior_logits = distribution_logits(logits, legal_mask, temperature)
        action = jax.random.categorical(rng, behavior_logits, axis=-1).astype(jnp.int32)
    else:
        raise ValueError(f"unsupported policy mode: {mode!r}")
    action_logp = gather_action_logp(behavior_logits, action)
    return action, action_logp, value, behavior_logits
