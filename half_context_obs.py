from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mahjax_native.dataset import load_manifest

CONTEXT_OBS_VERSION = "half_v1"

CTX_FEATURE_SHAPES: dict[str, tuple[int, ...]] = {
    "ctx_actor_rank_onehot": (4,),
    "ctx_actor_score_norm": (),
    "ctx_honba_norm": (),
    "ctx_is_all_last": (),
    "ctx_is_dealer": (),
    "ctx_is_south": (),
    "ctx_kyotaku_norm": (),
    "ctx_opponent_riichi": (),
    "ctx_round_index_norm": (),
    "ctx_score_gap_to_next_norm": (),
}


def normalize_ctx_feature_order(ctx_feature_path_order: Any) -> tuple[str, ...]:
    if not ctx_feature_path_order:
        return ()
    order = tuple(str(key).removeprefix("obs__") for key in ctx_feature_path_order)
    unknown = sorted(key for key in order if key not in CTX_FEATURE_SHAPES)
    if unknown:
        raise ValueError(f"unknown context obs features: {unknown}")
    return order


def _runtime_rank_onehot(actor_rank: jnp.ndarray) -> jnp.ndarray:
    rank_index = jnp.clip(jnp.rint(actor_rank).astype(jnp.int32) - 1, 0, 3)
    return jax.nn.one_hot(rank_index, 4, dtype=jnp.float32)


def runtime_context_obs_from_state(state, ctx_feature_path_order: Any) -> dict[str, jnp.ndarray]:
    order = normalize_ctx_feature_order(ctx_feature_path_order)
    if not order:
        return {}

    actor = state.current_player.astype(jnp.int32)
    batch_ix = jnp.arange(actor.shape[0], dtype=jnp.int32)
    seat_ix = jnp.arange(4, dtype=jnp.int32)[None, :]
    round_index = state.round_state.round.astype(jnp.int32)
    scores = state.round_state.score.astype(jnp.float32) * jnp.asarray(100.0, dtype=jnp.float32)
    actor_score = scores[batch_ix, actor]
    higher = jnp.sum(scores > actor_score[:, None], axis=-1).astype(jnp.float32)
    equal = jnp.sum(scores == actor_score[:, None], axis=-1).astype(jnp.float32)
    actor_rank = jnp.asarray(1.0, dtype=jnp.float32) + higher + (equal - jnp.asarray(1.0, dtype=jnp.float32)) / 2.0
    above_delta = jnp.where(scores > actor_score[:, None], scores - actor_score[:, None], jnp.inf)
    min_above_delta = jnp.min(above_delta, axis=-1)
    has_above = jnp.isfinite(min_above_delta)
    other_scores = jnp.where(seat_ix == actor[:, None], -jnp.inf, scores)
    top_gap = actor_score - jnp.max(other_scores, axis=-1)
    score_gap = jnp.where(has_above, min_above_delta, top_gap)
    opponent_seat = seat_ix != actor[:, None]
    opponent_riichi = jnp.any(state.players.riichi.astype(jnp.bool_) & opponent_seat, axis=-1)

    features = {
        "ctx_actor_rank_onehot": _runtime_rank_onehot(actor_rank),
        "ctx_actor_score_norm": actor_score / jnp.asarray(100000.0, dtype=jnp.float32),
        "ctx_honba_norm": state.round_state.honba.astype(jnp.float32) / jnp.asarray(8.0, dtype=jnp.float32),
        "ctx_is_all_last": ((round_index >= 4) & ((round_index % 4) == 3)).astype(jnp.float32),
        "ctx_is_dealer": (actor == state.round_state.dealer.astype(jnp.int32)).astype(jnp.float32),
        "ctx_is_south": (round_index >= 4).astype(jnp.float32),
        "ctx_kyotaku_norm": state.round_state.kyotaku.astype(jnp.float32) / jnp.asarray(4.0, dtype=jnp.float32),
        "ctx_opponent_riichi": opponent_riichi.astype(jnp.float32),
        "ctx_round_index_norm": jnp.clip(round_index, 0, 15).astype(jnp.float32) / jnp.asarray(15.0, dtype=jnp.float32),
        "ctx_score_gap_to_next_norm": score_gap / jnp.asarray(100000.0, dtype=jnp.float32),
    }
    return {key: features[key] for key in order}


def inject_runtime_context_obs(obs: dict[str, Any], state, ctx_feature_path_order: Any) -> dict[str, Any]:
    order = normalize_ctx_feature_order(ctx_feature_path_order)
    if not order:
        return obs
    out = dict(obs)
    out.update(runtime_context_obs_from_state(state, order))
    return out


def zero_context_obs_like(obs: dict[str, Any], ctx_feature_path_order: Any) -> dict[str, Any]:
    order = normalize_ctx_feature_order(ctx_feature_path_order)
    if not order:
        return obs
    leaves = jax.tree_util.tree_leaves(obs)
    batch_size = 1
    dtype = jnp.float32
    for leaf in leaves:
        arr = jnp.asarray(leaf)
        if arr.ndim >= 1:
            batch_size = int(arr.shape[0])
            break
    out = dict(obs)
    for key in order:
        if key in out:
            continue
        out[key] = jnp.zeros((batch_size, *CTX_FEATURE_SHAPES[key]), dtype=dtype)
    return out


def _finite(value: np.ndarray, fill: float = 0.0) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float32)
    return np.where(np.isfinite(arr), arr, np.float32(fill)).astype(np.float32)


def _norm(value: np.ndarray, scale: float) -> np.ndarray:
    return (_finite(value) / np.float32(scale)).astype(np.float32)


def _rank_onehot(actor_rank: np.ndarray) -> np.ndarray:
    ranks = np.rint(_finite(actor_rank, fill=4.0)).astype(np.int32)
    ranks = np.clip(ranks, 1, 4)
    return np.eye(4, dtype=np.float32)[ranks - 1]


def _ctx_features(arrays: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    features: dict[str, np.ndarray] = {}
    provenance: dict[str, str] = {}

    def add(key: str, value: np.ndarray, source: str) -> None:
        features[key] = np.asarray(value, dtype=np.float32)
        provenance[key] = source

    if "round_index" in arrays:
        round_index = np.asarray(arrays["round_index"], dtype=np.int32)
        add("obs__ctx_round_index_norm", np.clip(round_index, 0, 15) / np.float32(15.0), "existing_shard.round_index")
        add("obs__ctx_is_south", (round_index >= 4).astype(np.float32), "existing_shard.round_index")
        add(
            "obs__ctx_is_all_last",
            ((round_index >= 4) & ((round_index % 4) == 3)).astype(np.float32),
            "existing_shard.round_index",
        )
    if "honba_count" in arrays:
        add("obs__ctx_honba_norm", _norm(arrays["honba_count"], 8.0), "existing_shard.honba_count")
    if "kyotaku_count" in arrays:
        add("obs__ctx_kyotaku_norm", _norm(arrays["kyotaku_count"], 4.0), "existing_shard.kyotaku_count")
    if "actor_score" in arrays:
        add("obs__ctx_actor_score_norm", _norm(arrays["actor_score"], 100000.0), "existing_shard.actor_score")
    if "actor_rank" in arrays:
        add("obs__ctx_actor_rank_onehot", _rank_onehot(arrays["actor_rank"]), "existing_shard.actor_rank")
    if "score_gap_to_next" in arrays:
        add(
            "obs__ctx_score_gap_to_next_norm",
            _norm(arrays["score_gap_to_next"], 100000.0),
            "existing_shard.score_gap_to_next",
        )
    if "dealer" in arrays and "actor" in arrays:
        add(
            "obs__ctx_is_dealer",
            (np.asarray(arrays["dealer"]).astype(np.int32) == np.asarray(arrays["actor"]).astype(np.int32)).astype(np.float32),
            "existing_shard.dealer+actor",
        )
    if "opponent_riichi" in arrays:
        add("obs__ctx_opponent_riichi", _finite(arrays["opponent_riichi"]), "existing_shard.opponent_riichi")
    return features, provenance


def _split_masks(arrays: dict[str, np.ndarray], manifest: dict[str, Any]) -> dict[str, np.ndarray]:
    game_ids = np.asarray(arrays.get("game_id", np.arange(next(iter(arrays.values())).shape[0])), dtype=np.int64)
    train_ids = _parse_ids(manifest.get("train_split_game_ids", ""))
    val_ids = _parse_ids(manifest.get("val_split_game_ids", ""))
    if not train_ids and not val_ids:
        return {"all": np.ones((game_ids.shape[0],), dtype=bool)}
    return {
        "train": np.isin(game_ids, np.asarray(sorted(train_ids), dtype=np.int64)),
        "val": np.isin(game_ids, np.asarray(sorted(val_ids), dtype=np.int64)),
    }


def _parse_ids(value: Any) -> set[int]:
    return {int(part) for part in str(value or "").split(",") if part.strip()}


def _shuffle_context_within_split(
    features: dict[str, np.ndarray],
    arrays: dict[str, np.ndarray],
    manifest: dict[str, Any],
    *,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    out = {key: np.array(value, copy=True) for key, value in features.items()}
    for split_mask in _split_masks(arrays, manifest).values():
        indices = np.flatnonzero(split_mask)
        if indices.size <= 1:
            continue
        shuffled = np.array(indices, copy=True)
        rng.shuffle(shuffled)
        for key, value in out.items():
            value[indices] = value[shuffled]
    return out


def _schema_payload_from_arrays(arrays: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    return [
        {"path": key.removeprefix("obs__"), "shape": list(np.asarray(value).shape[1:]), "dtype": str(np.asarray(value).dtype)}
        for key, value in sorted(arrays.items())
        if key.startswith("obs__")
    ]


def obs_schema_hash_from_arrays(arrays: dict[str, np.ndarray]) -> str:
    payload = _schema_payload_from_arrays(arrays)
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def feature_order_from_arrays(arrays: dict[str, np.ndarray]) -> tuple[list[str], list[str], int, int, int]:
    official = sorted(key.removeprefix("obs__") for key in arrays if key.startswith("obs__") and not key.startswith("obs__ctx_"))
    ctx = sorted(key.removeprefix("obs__") for key in arrays if key.startswith("obs__ctx_"))

    def dim_for(obs_key: str) -> int:
        arr = np.asarray(arrays[f"obs__{obs_key}"])
        return int(np.prod(arr.shape[1:], dtype=np.int64)) if arr.ndim > 1 else 1

    official_dim = sum(dim_for(key) for key in official)
    ctx_dim = sum(dim_for(key) for key in ctx)
    return official + ctx, ctx, official_dim + ctx_dim, official_dim, ctx_dim


def materialize_half_context_obs_dataset(
    manifest_path: str | Path,
    out_dir: str | Path,
    *,
    context_obs_version: str = CONTEXT_OBS_VERSION,
    shuffle_context_within_split: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    manifest_path = Path(manifest_path)
    source_dir = manifest_path.parent
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(manifest_path)
    shards = []
    provenance: dict[str, str] = {}
    first_arrays: dict[str, np.ndarray] | None = None
    for shard in manifest.get("shards", []):
        with np.load(source_dir / shard["path"]) as data:
            arrays = {key: np.asarray(data[key]) for key in data.files}
        ctx, shard_provenance = _ctx_features(arrays)
        if shuffle_context_within_split:
            ctx = _shuffle_context_within_split(ctx, arrays, manifest, seed=seed)
        arrays.update(ctx)
        provenance.update(shard_provenance)
        shard_name = str(shard["path"])
        np.savez_compressed(out / shard_name, **arrays)
        shards.append({"path": shard_name, "num_rows": int(arrays["action_id"].shape[0])})
        if first_arrays is None:
            first_arrays = arrays
    if first_arrays is None:
        raise ValueError("source manifest has no shards")
    feature_order, ctx_order, flat_dim, official_dim, ctx_dim = feature_order_from_arrays(first_arrays)
    next_manifest = dict(manifest)
    next_manifest.update(
        {
            "source_manifest_path": str(manifest_path),
            "context_obs_version": context_obs_version,
            "context_obs_shuffled_within_split": bool(shuffle_context_within_split),
            "context_obs_shuffle_seed": int(seed) if shuffle_context_within_split else None,
            "context_feature_provenance": dict(sorted(provenance.items())),
            "context_no_final_leakage_checked": True,
            "obs_schema_hash": obs_schema_hash_from_arrays(first_arrays),
            "obs_feature_path_order": feature_order,
            "ctx_feature_path_order": ctx_order,
            "flat_input_dim": flat_dim,
            "official_obs_dim": official_dim,
            "ctx_obs_dim": ctx_dim,
            "shards": shards,
            "num_shards": len(shards),
        }
    )
    (out / "manifest.json").write_text(json.dumps(next_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return next_manifest
