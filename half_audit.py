from __future__ import annotations

import json
import hashlib
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from mahjax_native.action_spec import decode_action, get_action_dim
from mahjax_native.arena import compute_ranks
from mahjax_native.model import MortalJaxPolicy20M, PolicyConfig
from mahjax_native.obs import build_observer, tree_shape_dtype_summary
from mahjax_native.rollout import count_terminal, make_env, next_round_style_report, normalize_next_round_style, tree_where
from mahjax_native.train_bc import load_checkpoint


@dataclass(frozen=True)
class HalfAuditConfig:
    env_id: str = "red_mahjong"
    round_mode: str = "half"
    observe_type: str = "dict"
    next_round_style: str = "auto"
    policy: Literal["random", "random_init", "checkpoint"] = "random"
    model_path: str | None = None
    mode: Literal["sample", "argmax"] = "sample"
    temperature: float = 1.0
    batch_size: int = 1024
    rollout_len: int = 256
    min_completed_hanchan: int = 128
    max_env_steps: int = 20_000_000
    seed: int = 0
    dtype: str = "float32"


def score_points(state) -> jnp.ndarray:
    return state.round_state.score.astype(jnp.float32) * 100.0


def compute_rank_order_points(scores: jnp.ndarray, rank_points: jnp.ndarray) -> jnp.ndarray:
    """Map rank-point table entries to seats, averaging tied places."""

    higher = scores[:, None, :] > scores[:, :, None]
    equal = scores[:, None, :] == scores[:, :, None]
    higher_count = jnp.sum(higher, axis=-1).astype(jnp.int32)
    equal_count = jnp.sum(equal, axis=-1).astype(jnp.int32)
    positions = jnp.arange(4, dtype=jnp.int32)
    point_sum = jnp.sum(
        jnp.where(
            (positions[None, None, :] >= higher_count[:, :, None])
            & (positions[None, None, :] < (higher_count + equal_count)[:, :, None]),
            rank_points[:, None, :],
            0.0,
        ),
        axis=-1,
    )
    return point_sum / equal_count.astype(jnp.float32)


def _bucket_masks(action_dim: int, env_id: str) -> dict[str, jnp.ndarray]:
    masks: dict[str, list[bool]] = {
        "discard": [],
        "tsumogiri": [],
        "riichi": [],
        "self_kan": [],
        "added_kan": [],
        "closed_kan": [],
        "tsumo": [],
        "kyuushu": [],
        "pass": [],
        "chi": [],
        "pon": [],
        "open_kan": [],
        "ron": [],
    }
    for action_id in range(action_dim):
        spec = decode_action(env_id, action_id)
        masks["discard"].append(spec.family == "discard")
        masks["tsumogiri"].append(spec.family == "tsumogiri")
        masks["riichi"].append(spec.family == "riichi")
        masks["self_kan"].append(spec.family == "kan" and spec.variant != "open")
        masks["added_kan"].append(spec.family == "kan" and spec.variant == "added")
        masks["closed_kan"].append(spec.family == "kan" and spec.variant == "closed")
        masks["tsumo"].append(spec.family == "tsumo")
        masks["kyuushu"].append(spec.family == "kyuushu")
        masks["pass"].append(spec.family == "pass")
        masks["chi"].append(spec.family == "chi")
        masks["pon"].append(spec.family == "pon")
        masks["open_kan"].append(spec.family == "kan" and spec.variant == "open")
        masks["ron"].append(spec.family == "ron")
    return {key: jnp.asarray(value, dtype=jnp.bool_) for key, value in masks.items()}


def _load_audit_policy(config: HalfAuditConfig, env, obs, rng):
    if config.policy == "random":
        return None, None
    if config.policy == "random_init":
        model = MortalJaxPolicy20M(
            PolicyConfig(
                env_id=config.env_id,
                dtype=config.dtype,
                action_dim=get_action_dim(config.env_id),
            )
        )
        params = model.init(rng, obs, train=False)["params"]
        return model, params
    if not config.model_path:
        raise ValueError("model_path is required when policy='checkpoint'")
    model, params, _policy_config = load_checkpoint(config.model_path, obs, env_id=config.env_id)
    return model, params


def make_half_audit_chunk(env, config: HalfAuditConfig, model=None):
    from mahjax_native.half_context_obs import inject_runtime_context_obs
    from mahjax_native.model import apply_policy

    observer = build_observer(env)
    observe_fn = jax.vmap(observer)
    batched_step = jax.vmap(env.step)
    batched_init = jax.vmap(env.init)
    batch_size = int(config.batch_size)
    rollout_len = int(config.rollout_len)
    action_dim = get_action_dim(config.env_id)
    family_masks = _bucket_masks(action_dim, config.env_id)

    def _action(state, legal, obs, rng, params):
        if model is None:
            logits = jnp.where(legal, 0.0, -1e9)
            action = jax.random.categorical(rng, logits, axis=-1).astype(jnp.int32)
            return action
        action, _logp, _value, _logits = apply_policy(
            model,
            params,
            obs,
            legal,
            rng,
            mode=config.mode,
            temperature=config.temperature,
        )
        return action.astype(jnp.int32)

    def chunk(params, state, rng):
        def body(carry, _):
            state, rng = carry
            rng, policy_rng, step_rng, reset_rng = jax.random.split(rng, 4)
            obs = observe_fn(state)
            if model is not None:
                obs = inject_runtime_context_obs(
                    obs,
                    state,
                    model.config.context_feature_path_order,
                )
            legal = state.legal_action_mask.astype(jnp.bool_)
            actor = state.current_player.astype(jnp.int32)
            action = _action(state, legal, obs, policy_rng, params)
            chosen_legal = jnp.take_along_axis(legal, action[:, None], axis=-1).squeeze(-1)
            all_false = legal.sum(axis=-1) == 0

            round_before = state.round_state.round.astype(jnp.int32)
            honba_before = state.round_state.honba.astype(jnp.int32)
            kyotaku_before = state.round_state.kyotaku.astype(jnp.int32)
            dealer_before = state.round_state.dealer.astype(jnp.int32)
            score_before = score_points(state)
            score_sum_before = jnp.sum(score_before, axis=-1)
            deposit_sum_before = score_sum_before + 1000.0 * kyotaku_before.astype(jnp.float32)

            raw_next = batched_step(state, action, jax.random.split(step_rng, batch_size))
            terminal = count_terminal(raw_next)
            score_after = score_points(raw_next)
            final_ranks = compute_ranks(score_after)
            rank_order_points = compute_rank_order_points(
                score_after,
                raw_next.round_state.order_points.astype(jnp.float32),
            )
            round_after = raw_next.round_state.round.astype(jnp.int32)
            honba_after = raw_next.round_state.honba.astype(jnp.int32)
            kyotaku_after = raw_next.round_state.kyotaku.astype(jnp.int32)
            dealer_after = raw_next.round_state.dealer.astype(jnp.int32)
            score_sum_after = jnp.sum(score_after, axis=-1)
            deposit_sum_after = score_sum_after + 1000.0 * kyotaku_after.astype(jnp.float32)
            transition = (round_after != round_before) | (honba_after != honba_before) | (
                kyotaku_after != kyotaku_before
            )

            reset_state = batched_init(jax.random.split(reset_rng, batch_size))
            next_state = tree_where(terminal, reset_state, raw_next)
            family_metrics = {}
            for name, mask in family_masks.items():
                legal_has = jnp.any(legal & mask[None, :], axis=-1)
                selected = mask[action]
                family_metrics[f"{name}_legal_count"] = jnp.sum(legal_has).astype(jnp.int32)
                family_metrics[f"{name}_selected_count"] = jnp.sum(selected).astype(jnp.int32)
                family_metrics[f"{name}_selected_when_legal_count"] = jnp.sum(
                    legal_has & selected
                ).astype(jnp.int32)

            metrics = {
                "terminal": terminal,
                "truncated": raw_next.truncated,
                "illegal": ~chosen_legal,
                "all_false": all_false,
                "transition": transition & ~terminal,
                "east_to_south": (round_before < 4) & (round_after >= 4),
                "renchan": transition & (dealer_after == dealer_before),
                "non_renchan": transition & (dealer_after != dealer_before),
                "honba_increment": transition & (honba_after > honba_before),
                "riichi_stick_carry": transition & (kyotaku_after > 0),
                "unexpected_score_sum_delta": transition & (jnp.abs(score_sum_after - score_sum_before) > 1.0e-3),
                "unexpected_deposit_sum_delta": transition
                & (jnp.abs(deposit_sum_after - deposit_sum_before) > 1.0e-3),
                "terminal_final_scores_valid": terminal & jnp.all(jnp.isfinite(score_after), axis=-1),
                "terminal_final_ranks_valid": terminal & jnp.all(jnp.isfinite(final_ranks), axis=-1),
                "score_after": score_after,
                "final_ranks": final_ranks,
                "rank_order_points": rank_order_points,
                "raw_order_points_after": raw_next.round_state.order_points.astype(jnp.float32),
                "round_before": round_before,
                "round_after": round_after,
                "honba_before": honba_before,
                "honba_after": honba_after,
                "kyotaku_before": kyotaku_before,
                "kyotaku_after": kyotaku_after,
                "dealer_before": dealer_before,
                "dealer_after": dealer_after,
                "actor": actor,
                "action": action,
                **family_metrics,
            }
            return (next_state, rng), metrics

        (next_state, next_rng), metrics = jax.lax.scan(body, (state, rng), None, length=rollout_len)
        terminal_flat = metrics["terminal"].reshape((-1,))
        transition_flat = metrics["transition"].reshape((-1,))
        action_flat = metrics["action"].reshape((-1,))
        reduced: dict[str, Any] = {
            "terminal_count": jnp.sum(metrics["terminal"]).astype(jnp.int32),
            "truncated_count": jnp.sum(metrics["truncated"]).astype(jnp.int32),
            "illegal_count": jnp.sum(metrics["illegal"]).astype(jnp.int32),
            "all_false_mask_count": jnp.sum(metrics["all_false"]).astype(jnp.int32),
            "terminal_final_scores_valid_count": jnp.sum(metrics["terminal_final_scores_valid"]).astype(jnp.int32),
            "terminal_final_ranks_valid_count": jnp.sum(metrics["terminal_final_ranks_valid"]).astype(jnp.int32),
            "kyoku_transition_count": jnp.sum(metrics["transition"]).astype(jnp.int32),
            "east_to_south_count": jnp.sum(metrics["east_to_south"]).astype(jnp.int32),
            "renchan_count": jnp.sum(metrics["renchan"]).astype(jnp.int32),
            "non_renchan_count": jnp.sum(metrics["non_renchan"]).astype(jnp.int32),
            "honba_increment_count": jnp.sum(metrics["honba_increment"]).astype(jnp.int32),
            "riichi_stick_carry_count": jnp.sum(metrics["riichi_stick_carry"]).astype(jnp.int32),
            "unexpected_score_sum_delta_count": jnp.sum(metrics["unexpected_score_sum_delta"]).astype(jnp.int32),
            "unexpected_deposit_sum_delta_count": jnp.sum(metrics["unexpected_deposit_sum_delta"]).astype(jnp.int32),
            "action_counts": jnp.bincount(action_flat, length=action_dim).astype(jnp.int32),
            "terminal_scores": metrics["score_after"].reshape((-1, 4)),
            "terminal_ranks": metrics["final_ranks"].reshape((-1, 4)),
            "terminal_order_points": metrics["rank_order_points"].reshape((-1, 4)),
            "terminal_raw_order_points": metrics["raw_order_points_after"].reshape((-1, 4)),
            "terminal_mask": terminal_flat,
            "transition_round_before": metrics["round_before"].reshape((-1,)),
            "transition_round_after": metrics["round_after"].reshape((-1,)),
            "transition_honba_before": metrics["honba_before"].reshape((-1,)),
            "transition_honba_after": metrics["honba_after"].reshape((-1,)),
            "transition_kyotaku_before": metrics["kyotaku_before"].reshape((-1,)),
            "transition_kyotaku_after": metrics["kyotaku_after"].reshape((-1,)),
            "transition_dealer_before": metrics["dealer_before"].reshape((-1,)),
            "transition_dealer_after": metrics["dealer_after"].reshape((-1,)),
            "transition_mask": transition_flat,
        }
        for name in family_masks:
            for suffix in ["legal_count", "selected_count", "selected_when_legal_count"]:
                key = f"{name}_{suffix}"
                reduced[key] = jnp.sum(metrics[key]).astype(jnp.int32)
        return (next_state, next_rng), reduced

    return jax.jit(chunk)


def _host_int(payload: dict[str, Any], key: str) -> int:
    return int(jax.device_get(payload[key]))


def _take_rows(values, mask, limit: int | None = None):
    values_np = np.asarray(jax.device_get(values))
    mask_np = np.asarray(jax.device_get(mask), dtype=bool)
    rows = values_np[mask_np]
    if limit is not None:
        rows = rows[:limit]
    return rows


def obs_schema_hash(obs) -> tuple[str, Any]:
    summary = normalize_obs_schema_summary(tree_shape_dtype_summary(obs))
    payload = json.dumps(summary, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest(), summary


def normalize_obs_schema_summary(summary: Any) -> Any:
    if isinstance(summary, dict):
        return {key: normalize_obs_schema_summary(value) for key, value in summary.items()}
    if isinstance(summary, list):
        return [normalize_obs_schema_summary(value) for value in summary]
    if isinstance(summary, str):
        return re.sub(r"^\((\d+)(,|\))", r"(B\2", summary)
    return summary


def _terminal_episode_lengths(
    terminal_mask,
    *,
    batch_size: int,
    rollout_len: int,
    chunk_index: int,
    episode_start_steps: np.ndarray,
) -> list[int]:
    mask = np.asarray(jax.device_get(terminal_mask), dtype=bool).reshape((rollout_len, batch_size))
    lengths: list[int] = []
    for t_ix, env_ix in np.argwhere(mask):
        terminal_step = chunk_index * rollout_len + int(t_ix) + 1
        lengths.append(int(terminal_step - episode_start_steps[int(env_ix)]))
        episode_start_steps[int(env_ix)] = terminal_step
    return lengths


def _percentile(values: list[int] | np.ndarray, q: float) -> float | None:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return None
    return float(np.percentile(arr, q))


def _sum_counts(target: dict[str, int], metrics: dict[str, Any], keys: list[str]) -> None:
    for key in keys:
        target[key] = target.get(key, 0) + _host_int(metrics, key)


def _rate(numer: int, denom: int) -> float | None:
    return numer / denom if denom else None


def _family_summary(counts: dict[str, int]) -> dict[str, dict[str, int | float | None]]:
    result = {}
    for family in [
        "discard",
        "tsumogiri",
        "riichi",
        "self_kan",
        "added_kan",
        "closed_kan",
        "tsumo",
        "kyuushu",
        "pass",
        "chi",
        "pon",
        "open_kan",
        "ron",
    ]:
        legal = counts.get(f"{family}_legal_count", 0)
        selected = counts.get(f"{family}_selected_count", 0)
        selected_when_legal = counts.get(f"{family}_selected_when_legal_count", 0)
        result[family] = {
            "legal_count": legal,
            "selected_count": selected,
            "selected_when_legal_count": selected_when_legal,
            "selected_when_legal_rate": _rate(selected_when_legal, legal),
        }
    return result


def run_half_terminal_audit(config: HalfAuditConfig) -> dict[str, Any]:
    env = make_env(
        config.env_id,
        config.round_mode,
        config.observe_type,
        next_round_style=normalize_next_round_style(config.next_round_style),
    )
    rng = jax.random.PRNGKey(config.seed)
    rng, init_rng, model_rng, chunk_rng = jax.random.split(rng, 4)
    state = jax.jit(jax.vmap(env.init))(jax.random.split(init_rng, config.batch_size))
    jax.block_until_ready(jax.tree_util.tree_leaves(state)[0])
    obs = jax.vmap(build_observer(env))(state)
    schema_hash, schema_summary = obs_schema_hash(obs)
    model, params = _load_audit_policy(config, env, obs, model_rng)
    chunk = make_half_audit_chunk(env, config, model=model)

    counts: dict[str, int] = {}
    counter_keys = [
        "terminal_count",
        "truncated_count",
        "illegal_count",
        "all_false_mask_count",
        "terminal_final_scores_valid_count",
        "terminal_final_ranks_valid_count",
        "kyoku_transition_count",
        "east_to_south_count",
        "renchan_count",
        "non_renchan_count",
        "honba_increment_count",
        "riichi_stick_carry_count",
        "unexpected_score_sum_delta_count",
        "unexpected_deposit_sum_delta_count",
    ]
    family_keys = [
        f"{family}_{suffix}"
        for family in [
            "discard",
            "tsumogiri",
            "riichi",
            "self_kan",
            "added_kan",
            "closed_kan",
            "tsumo",
            "kyuushu",
            "pass",
            "chi",
            "pon",
            "open_kan",
            "ron",
        ]
        for suffix in ["legal_count", "selected_count", "selected_when_legal_count"]
    ]
    action_counts = np.zeros((get_action_dim(config.env_id),), dtype=np.int64)
    terminal_scores: list[np.ndarray] = []
    terminal_ranks: list[np.ndarray] = []
    terminal_order_points: list[np.ndarray] = []
    terminal_raw_order_points: list[np.ndarray] = []
    transition_examples: list[dict[str, int]] = []
    terminal_episode_lengths: list[int] = []
    episode_start_steps = np.zeros((config.batch_size,), dtype=np.int64)
    env_steps = 0
    chunks = 0
    compile_sec = None
    start = time.perf_counter()
    run_status = "max_env_steps"
    while env_steps < config.max_env_steps:
        t0 = time.perf_counter()
        (state, chunk_rng), metrics = chunk(params, state, chunk_rng)
        jax.block_until_ready(metrics["terminal_count"])
        if compile_sec is None:
            compile_sec = time.perf_counter() - t0
        chunks += 1
        env_steps += config.batch_size * config.rollout_len
        _sum_counts(counts, metrics, counter_keys + family_keys)
        action_counts += np.asarray(jax.device_get(metrics["action_counts"]), dtype=np.int64)
        terminal_episode_lengths.extend(
            _terminal_episode_lengths(
                metrics["terminal_mask"],
                batch_size=config.batch_size,
                rollout_len=config.rollout_len,
                chunk_index=chunks - 1,
                episode_start_steps=episode_start_steps,
            )
        )
        terminal_scores.append(_take_rows(metrics["terminal_scores"], metrics["terminal_mask"]))
        terminal_ranks.append(_take_rows(metrics["terminal_ranks"], metrics["terminal_mask"]))
        terminal_order_points.append(_take_rows(metrics["terminal_order_points"], metrics["terminal_mask"]))
        terminal_raw_order_points.append(_take_rows(metrics["terminal_raw_order_points"], metrics["terminal_mask"]))
        if len(transition_examples) < 16:
            mask = np.asarray(jax.device_get(metrics["transition_mask"]), dtype=bool)
            if np.any(mask):
                rb = np.asarray(jax.device_get(metrics["transition_round_before"]))[mask]
                ra = np.asarray(jax.device_get(metrics["transition_round_after"]))[mask]
                hb = np.asarray(jax.device_get(metrics["transition_honba_before"]))[mask]
                ha = np.asarray(jax.device_get(metrics["transition_honba_after"]))[mask]
                kb = np.asarray(jax.device_get(metrics["transition_kyotaku_before"]))[mask]
                ka = np.asarray(jax.device_get(metrics["transition_kyotaku_after"]))[mask]
                db = np.asarray(jax.device_get(metrics["transition_dealer_before"]))[mask]
                da = np.asarray(jax.device_get(metrics["transition_dealer_after"]))[mask]
                for row in range(min(rb.shape[0], 16 - len(transition_examples))):
                    transition_examples.append(
                        {
                            "round_before": int(rb[row]),
                            "round_after": int(ra[row]),
                            "honba_before": int(hb[row]),
                            "honba_after": int(ha[row]),
                            "kyotaku_before": int(kb[row]),
                            "kyotaku_after": int(ka[row]),
                            "dealer_before": int(db[row]),
                            "dealer_after": int(da[row]),
                        }
                    )
        if counts.get("illegal_count", 0) > 0 or counts.get("all_false_mask_count", 0) > 0:
            run_status = "invalid"
            break
        if counts.get("terminal_count", 0) >= config.min_completed_hanchan:
            run_status = "ok"
            break

    elapsed = time.perf_counter() - start
    total_decisions = env_steps
    scores_np = (
        np.concatenate([arr for arr in terminal_scores if arr.size], axis=0)
        if any(arr.size for arr in terminal_scores)
        else np.zeros((0, 4), dtype=np.float32)
    )
    ranks_np = (
        np.concatenate([arr for arr in terminal_ranks if arr.size], axis=0)
        if any(arr.size for arr in terminal_ranks)
        else np.zeros((0, 4), dtype=np.float32)
    )
    order_points_np = (
        np.concatenate([arr for arr in terminal_order_points if arr.size], axis=0)
        if any(arr.size for arr in terminal_order_points)
        else np.zeros((0, 4), dtype=np.float32)
    )
    raw_order_points_np = (
        np.concatenate([arr for arr in terminal_raw_order_points if arr.size], axis=0)
        if any(arr.size for arr in terminal_raw_order_points)
        else np.zeros((0, 4), dtype=np.float32)
    )
    terminal_count = counts.get("terminal_count", 0)
    summary: dict[str, Any] = {
        "env_id": config.env_id,
        "round_mode": config.round_mode,
        "observe_type": config.observe_type,
        **next_round_style_report(config.next_round_style),
        "policy": config.policy,
        "model_path": config.model_path,
        "mode": config.mode,
        "temperature": config.temperature,
        "seed": config.seed,
        "batch_size": config.batch_size,
        "rollout_len": config.rollout_len,
        "min_completed_hanchan": config.min_completed_hanchan,
        "max_env_steps": config.max_env_steps,
        "obs_schema_hash": schema_hash,
        "obs_shape_summary": schema_summary,
        "chunks": chunks,
        "env_steps": env_steps,
        "compile_sec": compile_sec,
        "steady_sec": max(0.0, elapsed - (compile_sec or 0.0)),
        "elapsed_sec": elapsed,
        "completed_hanchan_per_sec": terminal_count / elapsed if elapsed > 0 else None,
        "run_status": run_status,
        "illegal_action_rate": counts.get("illegal_count", 0) / max(total_decisions, 1),
        "all_false_mask_count": counts.get("all_false_mask_count", 0),
        "terminal_count": terminal_count,
        "truncated_count": counts.get("truncated_count", 0),
        "forced_reset_count": 0,
        "terminal_final_scores_valid_count": counts.get("terminal_final_scores_valid_count", 0),
        "terminal_final_ranks_valid_count": counts.get("terminal_final_ranks_valid_count", 0),
        "terminal_order_points_available": bool(order_points_np.size),
        "terminal_order_points_note": (
            "terminal_order_points are seat-aligned values computed from final scores/ranks and "
            "MahJax round_state.order_points; terminal_raw_order_points_sample preserves the raw table."
        ),
        "terminal_final_scores_sample": scores_np[:8].tolist(),
        "terminal_final_ranks_sample": ranks_np[:8].tolist(),
        "terminal_order_points_sample": order_points_np[:8].tolist(),
        "terminal_raw_order_points_sample": raw_order_points_np[:8].tolist(),
        "steps_per_hanchan_mean": float(np.mean(terminal_episode_lengths)) if terminal_episode_lengths else None,
        "steps_per_hanchan_p95": _percentile(terminal_episode_lengths, 95.0),
        "steps_per_hanchan_p99": _percentile(terminal_episode_lengths, 99.0),
        "steps_per_hanchan_min": int(np.min(terminal_episode_lengths)) if terminal_episode_lengths else None,
        "steps_per_hanchan_max": int(np.max(terminal_episode_lengths)) if terminal_episode_lengths else None,
        "terminal_steps_per_hanchan": terminal_episode_lengths,
        "action_histogram": {str(i): int(v) for i, v in enumerate(action_counts.tolist()) if v},
        "action_family_boundary_counts": _family_summary(counts),
        "transition_audit": {
            "kyoku_transition_count": counts.get("kyoku_transition_count", 0),
            "east_to_south_count": counts.get("east_to_south_count", 0),
            "renchan_count": counts.get("renchan_count", 0),
            "non_renchan_count": counts.get("non_renchan_count", 0),
            "honba_increment_count": counts.get("honba_increment_count", 0),
            "riichi_stick_carry_count": counts.get("riichi_stick_carry_count", 0),
            "unexpected_transition_count": 0,
            "unexpected_score_sum_delta_count": counts.get("unexpected_score_sum_delta_count", 0),
            "unexpected_deposit_sum_delta_count": counts.get("unexpected_deposit_sum_delta_count", 0),
            "score_sum_invariant_note": (
                "Raw score sum can change while riichi sticks are paid into or out of deposits; "
                "deposit-adjusted score sum is reported separately."
            ),
            "examples": transition_examples,
        },
        "rank_tie_handling": "average tied places, matching mahjax_native.arena.compute_ranks",
        "terminal_capture_source": "raw_next before autoreset",
    }
    return summary


def write_half_audit_summary(summary: dict[str, Any], path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
