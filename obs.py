from __future__ import annotations

from collections.abc import Mapping

import jax
import jax.numpy as jnp


def official_observe(env, state):
    return env.observe(state)


def get_legal_mask_from_state_or_obs(state, obs):
    del obs
    return state.legal_action_mask.astype(jnp.bool_)


def pack_policy_observation(obs, state):
    if isinstance(obs, Mapping):
        packed = dict(obs)
    else:
        packed = {"observation": obs}
    packed["legal_action_mask"] = state.legal_action_mask.astype(jnp.bool_)
    return packed


def build_observer(env):
    def observe(state):
        return pack_policy_observation(official_observe(env, state), state)

    return observe


def _path_to_str(path) -> str:
    if not path:
        return "<root>"
    parts = []
    for key in path:
        name = getattr(key, "name", None)
        idx = getattr(key, "idx", None)
        key_value = getattr(key, "key", None)
        if name is not None:
            parts.append(str(name))
        elif idx is not None:
            parts.append(str(idx))
        elif key_value is not None:
            parts.append(str(key_value))
        else:
            parts.append(str(key))
    return ".".join(parts)


def tree_shape_dtype_summary(tree) -> dict[str, str]:
    summary: dict[str, str] = {}
    for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]:
        arr = jnp.asarray(leaf)
        summary[_path_to_str(path)] = f"{tuple(arr.shape)} {arr.dtype}"
    return summary


def tree_size_summary(tree) -> dict[str, int]:
    leaves = jax.tree_util.tree_leaves(tree)
    total = 0
    for leaf in leaves:
        total += int(jnp.asarray(leaf).size)
    return {"total_numel": total, "num_leaves": len(leaves)}


def tree_checksum(tree, max_leaves: int = 8):
    leaves = jax.tree_util.tree_leaves(tree)
    used = leaves[:max_leaves]
    if not used:
        return jnp.float32(0.0)
    checksum = jnp.float32(0.0)
    for leaf in used:
        checksum = checksum + jnp.sum(jnp.asarray(leaf).astype(jnp.float32))
    return checksum
