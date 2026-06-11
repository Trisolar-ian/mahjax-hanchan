from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any

import jax
import jax.numpy as jnp

from mahjax_native.action_spec import get_action_dim
from mahjax_native.half_context_obs import normalize_ctx_feature_order, zero_context_obs_like
from mahjax_native.model import _is_context_obs_path, _path_to_sort_key, flatten_obs_for_mlp
from mahjax_native.obs import build_observer
from mahjax_native.rollout import make_env

SCHEMA_VERSION = "mahjax_native_obs_schema_v1"
ACTION_SPEC_VERSION = "red_mahjong_87_v1"


@dataclass(frozen=True)
class ObsLeafSchema:
    path: str
    shape: tuple[int, ...]
    dtype: str
    flatten_order: int
    flat_dim: int
    is_context: bool


@dataclass(frozen=True)
class MahJaxNativeSchema:
    env_id: str
    round_mode: str
    observe_type: str
    next_round_style: str
    action_dim: int
    action_spec_version: str
    obs_schema_version: str
    obs_tree_paths: tuple[str, ...]
    obs_shapes: dict[str, tuple[int, ...]]
    obs_dtypes: dict[str, str]
    obs_flat_dims: dict[str, int]
    flatten_path_order: tuple[str, ...]
    context_feature_path_order: tuple[str, ...]
    flat_input_dim: int
    schema_hash: str

    def to_json_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in (
            "obs_tree_paths",
            "flatten_path_order",
            "context_feature_path_order",
        ):
            payload[key] = list(payload[key])
        for key in ("obs_shapes",):
            payload[key] = {path: list(shape) for path, shape in payload[key].items()}
        return payload


def _stable_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def schema_hash(payload: dict[str, Any]) -> str:
    clean = dict(payload)
    clean.pop("schema_hash", None)
    return hashlib.sha256(_stable_json(clean).encode("utf-8")).hexdigest()


def _leaf_flat_dim(arr: jax.Array) -> int:
    if arr.ndim <= 1:
        return 1 if arr.ndim == 0 else int(arr.shape[-1])
    return int(math.prod(int(dim) for dim in arr.shape[1:]))


def _leaf_path(path) -> str:
    return _path_to_sort_key(path) or "<root>"


def obs_leaf_schemas(obs: dict[str, Any]) -> tuple[ObsLeafSchema, ...]:
    leaves = []
    flattened = jax.tree_util.tree_flatten_with_path(obs)[0]
    sorted_leaves = sorted(
        ((path, jnp.asarray(leaf)) for path, leaf in flattened),
        key=lambda item: (_is_context_obs_path(item[0]), _path_to_sort_key(item[0])),
    )
    for index, (path, arr) in enumerate(sorted_leaves):
        path_str = _leaf_path(path)
        shape = tuple(int(dim) for dim in arr.shape[1:]) if arr.ndim >= 1 else ()
        leaves.append(
            ObsLeafSchema(
                path=path_str,
                shape=shape,
                dtype=str(arr.dtype),
                flatten_order=index,
                flat_dim=_leaf_flat_dim(arr),
                is_context=_is_context_obs_path(path),
            )
        )
    return tuple(leaves)


def infer_mahjax_native_schema(
    *,
    env_id: str = "red_mahjong",
    round_mode: str = "single",
    observe_type: str = "dict",
    next_round_style: str = "dummy_share",
    context_feature_path_order: tuple[str, ...] | list[str] = (),
    seed: int = 0,
) -> MahJaxNativeSchema:
    context_order = normalize_ctx_feature_order(context_feature_path_order)
    env = make_env(env_id, round_mode, observe_type, next_round_style)
    state = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(seed), 1))
    obs = jax.vmap(build_observer(env))(state)
    obs = zero_context_obs_like(obs, context_order)
    flat, flatten_paths = flatten_obs_for_mlp(obs)
    leaves = obs_leaf_schemas(obs)
    obs_tree_paths = tuple(leaf.path for leaf in leaves)
    payload = {
        "env_id": env_id,
        "round_mode": round_mode,
        "observe_type": observe_type,
        "next_round_style": next_round_style,
        "action_dim": get_action_dim(env_id),
        "action_spec_version": ACTION_SPEC_VERSION,
        "obs_schema_version": SCHEMA_VERSION,
        "obs_tree_paths": list(obs_tree_paths),
        "obs_shapes": {leaf.path: list(leaf.shape) for leaf in leaves},
        "obs_dtypes": {leaf.path: leaf.dtype for leaf in leaves},
        "obs_flat_dims": {leaf.path: leaf.flat_dim for leaf in leaves},
        "flatten_path_order": list(flatten_paths),
        "context_feature_path_order": list(context_order),
        "flat_input_dim": int(flat.shape[-1]),
    }
    return MahJaxNativeSchema(
        env_id=env_id,
        round_mode=round_mode,
        observe_type=observe_type,
        next_round_style=next_round_style,
        action_dim=get_action_dim(env_id),
        action_spec_version=ACTION_SPEC_VERSION,
        obs_schema_version=SCHEMA_VERSION,
        obs_tree_paths=obs_tree_paths,
        obs_shapes={leaf.path: leaf.shape for leaf in leaves},
        obs_dtypes={leaf.path: leaf.dtype for leaf in leaves},
        obs_flat_dims={leaf.path: leaf.flat_dim for leaf in leaves},
        flatten_path_order=tuple(flatten_paths),
        context_feature_path_order=context_order,
        flat_input_dim=int(flat.shape[-1]),
        schema_hash=schema_hash(payload),
    )


def schema_to_json(schema: MahJaxNativeSchema) -> str:
    return json.dumps(schema.to_json_dict(), indent=2, sort_keys=True, ensure_ascii=True) + "\n"
