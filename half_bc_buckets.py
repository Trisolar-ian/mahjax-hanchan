from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mahjax_native.action_spec import decode_action
from mahjax_native.dataset import arrays_to_obs, load_manifest, load_shards


FAMILIES = ("call", "riichi", "self_kan", "open_kan", "agari")


def _action_family_flags(env_id: str, action_dim: int) -> dict[str, np.ndarray]:
    flags = {family: [] for family in FAMILIES}
    for action_id in range(action_dim):
        spec = decode_action(env_id, action_id)
        flags["call"].append(spec.family in {"chi", "pon"} or (spec.family == "kan" and spec.variant == "open"))
        flags["riichi"].append(spec.family == "riichi")
        flags["self_kan"].append(spec.family == "kan" and spec.variant != "open")
        flags["open_kan"].append(spec.family == "kan" and spec.variant == "open")
        flags["agari"].append(spec.family in {"ron", "tsumo"})
    return {key: np.asarray(value, dtype=bool) for key, value in flags.items()}


def _as_1d(arrays: dict[str, np.ndarray], key: str, default: float | int) -> np.ndarray:
    if key in arrays:
        return np.asarray(arrays[key]).reshape((-1,))
    return np.full((int(arrays["action_id"].shape[0]),), default)


def _obs_scalar(arrays: dict[str, np.ndarray], key: str, default: float | int) -> np.ndarray:
    obs_key = f"obs__{key}"
    if obs_key not in arrays:
        return np.full((int(arrays["action_id"].shape[0]),), default)
    value = np.asarray(arrays[obs_key])
    return value.reshape((value.shape[0], -1))[:, 0]


def _context(arrays: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    missing: dict[str, str] = {}
    n = int(arrays["action_id"].shape[0])
    context: dict[str, np.ndarray] = {
        "round_index": _as_1d(arrays, "round_index", -1),
        "honba_count": _as_1d(arrays, "honba_count", -1),
        "kyotaku_count": _as_1d(arrays, "kyotaku_count", -1),
        "actor_score": _as_1d(arrays, "actor_score", np.nan).astype(np.float32),
        "actor_rank": _as_1d(arrays, "actor_rank", np.nan).astype(np.float32),
        "score_gap_to_next": _as_1d(arrays, "score_gap_to_next", np.nan).astype(np.float32),
        "opponent_riichi": _as_1d(arrays, "opponent_riichi", -1).astype(np.int8),
    }
    if "round_index" not in arrays:
        context["round_index"] = _obs_scalar(arrays, "round", -1)
        missing["round_index"] = "derived_from_obs_round"
    if "honba_count" not in arrays:
        context["honba_count"] = _obs_scalar(arrays, "honba", -1)
        missing["honba_count"] = "derived_from_obs_honba"
    if "kyotaku_count" not in arrays:
        context["kyotaku_count"] = _obs_scalar(arrays, "kyotaku", -1)
        missing["kyotaku_count"] = "derived_from_obs_kyotaku"
    if "actor_rank" not in arrays or "score_gap_to_next" not in arrays or "actor_score" not in arrays:
        scores = np.asarray(arrays.get("obs__scores", np.full((n, 4), np.nan)), dtype=np.float32)
        scores = scores.reshape((n, -1))
        actor_scores = scores[:, 0]
        higher = np.sum(scores > actor_scores[:, None], axis=1)
        equal = np.sum(scores == actor_scores[:, None], axis=1)
        context["actor_score"] = actor_scores
        context["actor_rank"] = 1.0 + higher + (equal - 1) / 2.0
        gaps = []
        for row, actor_score in zip(scores, actor_scores, strict=False):
            above = row[row > actor_score]
            if above.size:
                gaps.append(float(np.min(above) - actor_score))
            else:
                others = row[1:]
                gaps.append(float(actor_score - np.max(others)) if others.size else 0.0)
        context["score_gap_to_next"] = np.asarray(gaps, dtype=np.float32)
        missing["score_rank_context"] = "derived_from_current_actor_obs_scores"
    if "opponent_riichi" not in arrays:
        missing["opponent_riichi"] = "missing_from_legacy_dataset"
    return context, missing


def _round_bucket(round_index: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "east": (round_index >= 0) & (round_index < 4),
        "south": round_index >= 4,
        "south_3": round_index == 6,
        "south_4_all_last": round_index >= 7,
    }


def _rank_bucket(actor_rank: np.ndarray) -> dict[str, np.ndarray]:
    valid = np.isfinite(actor_rank)
    rounded = np.full(actor_rank.shape, -1, dtype=np.int16)
    rounded[valid] = np.rint(actor_rank[valid]).astype(np.int16)
    return {
        "top": rounded == 1,
        "second": rounded == 2,
        "third": rounded == 3,
        "last": rounded >= 4,
    }


def _score_gap_bucket(score_gap: np.ndarray) -> dict[str, np.ndarray]:
    valid = np.isfinite(score_gap)
    return {
        "lt_3900": valid & (score_gap < 3900),
        "lt_7700": valid & (score_gap >= 3900) & (score_gap < 7700),
        "lt_12000": valid & (score_gap >= 7700) & (score_gap < 12000),
        "gte_12000": valid & (score_gap >= 12000),
    }


def _bucket_masks(arrays: dict[str, np.ndarray], context: dict[str, np.ndarray]) -> dict[str, dict[str, np.ndarray]]:
    actor = np.asarray(arrays["actor"]).reshape((-1,))
    dealer = np.asarray(arrays["dealer"]).reshape((-1,))
    opponent_riichi = context["opponent_riichi"]
    return {
        "round": _round_bucket(context["round_index"]),
        "rank": _rank_bucket(context["actor_rank"]),
        "score_gap": _score_gap_bucket(context["score_gap_to_next"]),
        "seat": {
            "dealer": actor == dealer,
            "non_dealer": actor != dealer,
        },
        "pressure": {
            "opponent_riichi": opponent_riichi == 1,
            "no_opponent_riichi": opponent_riichi == 0,
            "unknown_opponent_riichi": opponent_riichi < 0,
        },
        "state": {
            "honba_zero": context["honba_count"] == 0,
            "honba_positive": context["honba_count"] > 0,
            "riichi_sticks_zero": context["kyotaku_count"] == 0,
            "riichi_sticks_positive": context["kyotaku_count"] > 0,
        },
    }


def _rate(num: int, denom: int) -> float | None:
    return float(num / denom) if denom else None


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None or precision + recall == 0:
        return None
    return 2.0 * precision * recall / (precision + recall)


def _confusion(teacher_yes: np.ndarray, model_yes: np.ndarray | None, legal: np.ndarray) -> dict[str, Any]:
    teacher_yes = teacher_yes & legal
    payload: dict[str, Any] = {
        "legal_count": int(np.sum(legal)),
        "teacher_yes_count": int(np.sum(teacher_yes)),
    }
    if model_yes is None:
        payload.update(
            {
                "model_yes_count": None,
                "teacher_yes_model_yes": None,
                "teacher_yes_model_no": None,
                "teacher_no_model_yes": None,
                "teacher_no_model_no": None,
                "precision": None,
                "recall": None,
                "f1": None,
                "model_rate_minus_teacher_rate": None,
            }
        )
        return payload
    model_yes = model_yes & legal
    tp = int(np.sum(teacher_yes & model_yes))
    fn = int(np.sum(teacher_yes & ~model_yes & legal))
    fp = int(np.sum(~teacher_yes & model_yes & legal))
    tn = int(np.sum(~teacher_yes & ~model_yes & legal))
    precision = _rate(tp, tp + fp)
    recall = _rate(tp, tp + fn)
    payload.update(
        {
            "model_yes_count": int(np.sum(model_yes)),
            "teacher_yes_model_yes": tp,
            "teacher_yes_model_no": fn,
            "teacher_no_model_yes": fp,
            "teacher_no_model_no": tn,
            "precision": precision,
            "recall": recall,
            "f1": _f1(precision, recall),
            "model_rate_minus_teacher_rate": (
                _rate(int(np.sum(model_yes)), int(np.sum(legal))) - _rate(int(np.sum(teacher_yes)), int(np.sum(legal)))
                if int(np.sum(legal))
                else None
            ),
        }
    )
    return payload


def predict_model_actions(
    manifest_path: str | Path,
    arrays: dict[str, np.ndarray],
    *,
    checkpoint: str | Path,
    mode: str = "argmax",
    temperature: float = 1.0,
    batch_size: int = 4096,
    seed: int = 0,
) -> np.ndarray:
    from mahjax_native.model import mask_logits, sample_masked_action
    from mahjax_native.train_bc import load_checkpoint

    del manifest_path
    obs_arrays = arrays_to_obs(arrays)
    obs_example = {key: jnp.asarray(value[:1]) for key, value in obs_arrays.items()}
    model, params, _config = load_checkpoint(checkpoint, obs_example)
    preds: list[np.ndarray] = []
    rng = jax.random.PRNGKey(seed)
    n = int(arrays["action_id"].shape[0])
    for start in range(0, n, int(batch_size)):
        end = min(n, start + int(batch_size))
        obs = {key: jnp.asarray(value[start:end]) for key, value in obs_arrays.items()}
        legal = jnp.asarray(arrays["legal_mask"][start:end]).astype(jnp.bool_)
        logits, _value = model.apply({"params": params}, obs, train=False)
        if mode == "argmax":
            pred = jnp.argmax(mask_logits(logits, legal), axis=-1).astype(jnp.int32)
        elif mode == "sample":
            rng, key = jax.random.split(rng)
            pred = sample_masked_action(logits, legal, key, temperature=temperature)
        else:
            raise ValueError(f"unsupported model mode: {mode!r}")
        preds.append(np.asarray(jax.device_get(pred), dtype=np.int16))
    return np.concatenate(preds, axis=0)


def build_bucket_report(
    manifest_path: str | Path,
    *,
    checkpoint: str | Path | None = None,
    model_mode: str = "argmax",
    temperature: float = 1.0,
    batch_size: int = 4096,
    seed: int = 0,
    max_rows: int | None = None,
    min_support: int = 20,
) -> dict[str, Any]:
    manifest = load_manifest(manifest_path)
    arrays = load_shards(manifest_path)
    if max_rows is not None:
        arrays = {key: value[: int(max_rows)] for key, value in arrays.items()}
    env_id = str(manifest.get("env", manifest.get("env_id", "red_mahjong")))
    action_dim = int(arrays["legal_mask"].shape[-1])
    action_flags = _action_family_flags(env_id, action_dim)
    teacher_actions = np.asarray(arrays["action_id"], dtype=np.int64)
    teacher_by_family = {family: action_flags[family][teacher_actions] for family in FAMILIES}
    legal_by_family = {
        family: np.any(np.asarray(arrays["legal_mask"], dtype=bool) & action_flags[family][None, :], axis=1)
        for family in FAMILIES
    }
    model_actions = None
    model_status = "no_checkpoint"
    if checkpoint:
        model_actions = predict_model_actions(
            manifest_path,
            arrays,
            checkpoint=checkpoint,
            mode=model_mode,
            temperature=temperature,
            batch_size=batch_size,
            seed=seed,
        )
        model_status = "ok"
    model_by_family = (
        {family: action_flags[family][np.asarray(model_actions, dtype=np.int64)] for family in FAMILIES}
        if model_actions is not None
        else None
    )
    context, missing_context = _context(arrays)
    buckets = _bucket_masks(arrays, context)
    report_buckets: dict[str, dict[str, Any]] = defaultdict(dict)
    for group_name, group_buckets in buckets.items():
        for bucket_name, mask in group_buckets.items():
            mask = np.asarray(mask, dtype=bool)
            stats: dict[str, Any] = {
                "row_count": int(np.sum(mask)),
                "support_status": "ok" if int(np.sum(mask)) >= int(min_support) else "insufficient_support",
            }
            for family in FAMILIES:
                legal = legal_by_family[family] & mask
                teacher_yes = teacher_by_family[family] & mask
                model_yes = (model_by_family[family] & mask) if model_by_family is not None else None
                family_stats = _confusion(teacher_yes, model_yes, legal)
                stats[f"legal_{family}_count"] = family_stats["legal_count"]
                stats[f"teacher_{family}_rate_when_{family}_legal"] = _rate(
                    int(family_stats["teacher_yes_count"]),
                    int(family_stats["legal_count"]),
                )
                stats.setdefault("confusion", {})[family] = family_stats
            report_buckets[group_name][bucket_name] = stats
    return {
        "manifest_path": str(manifest_path),
        "env": env_id,
        "round_mode": manifest.get("round_mode"),
        "context_obs_version": manifest.get("context_obs_version"),
        "obs_contains_ctx_keys": any(key.startswith("obs__ctx_") for key in arrays),
        "ctx_feature_path_order": manifest.get("ctx_feature_path_order", []),
        "context_feature_provenance": manifest.get("context_feature_provenance", {}),
        "num_rows": int(arrays["action_id"].shape[0]),
        "max_rows": max_rows,
        "model_status": model_status,
        "model_mode": model_mode if checkpoint else None,
        "temperature": float(temperature) if checkpoint and model_mode == "sample" else None,
        "checkpoint_path": str(checkpoint) if checkpoint else None,
        "action_mask_temperature": float(temperature) if checkpoint and model_mode == "sample" else None,
        "families": list(FAMILIES),
        "missing_context": missing_context,
        "bucket_groups": report_buckets,
    }
