from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mahjax_native.actor_aware_returns import (
    RewardConfig,
    build_actor_aware_td0_returns,
    build_actor_aware_truncated_gae,
    build_full_terminal_actor_aware_gae,
)


@dataclass(frozen=True)
class ReturnConfig:
    type: str = "per_actor_reward_to_go"
    gamma: float = 1.0
    gae_lambda: float = 0.95
    same_seat_segment_len: int = 16
    bootstrap_tail: str = "next_same_seat_value"
    reward_normalizer: float = 10000.0
    mask_incomplete_episode_suffix: bool = True
    carry_over_trajectory_buffer: bool = False
    max_collection_chunks: int = 3
    target_usable_row_fraction: float = 0.75
    reward: RewardConfig = field(default_factory=RewardConfig)


@dataclass(frozen=True)
class PPOConfig:
    update_temperature: float = 0.5
    epochs: int = 1
    minibatch_size: int = 8192
    max_minibatches_per_update: int = 0
    learning_rate: float = 1e-5
    clip_range: float = 0.1
    value_coef: float = 0.5
    entropy_coef: float = 0.001
    target_approx_kl: float = 0.01
    max_grad_norm: float = 1.0


@dataclass(frozen=True)
class BCKLConfig:
    enabled: bool = True
    coef: float = 0.001
    direction: str = "policy_to_anchor"
    legal_masked: bool = True
    temperature: float = 0.5


def _to_numpy(value):
    return np.asarray(jax.device_get(value))


def build_per_actor_reward_to_go_returns(
    trajectory: dict[str, Any],
    *,
    gamma: float = 1.0,
    reward_normalizer: float = 10000.0,
) -> dict[str, np.ndarray | int | float]:
    """Build per-row returns without bootstrapping across other actors.

    Rows after the last terminal in each env are marked incomplete and invalid.
    Returns are normalized after the actor-seat reward-to-go is computed.
    """

    reward_vec = _to_numpy(trajectory["reward_vec"]).astype(np.float32)
    done = _to_numpy(trajectory["done"]).astype(bool)
    actor_seat = _to_numpy(trajectory["actor_seat"]).astype(np.int64)
    episode_id = _to_numpy(trajectory["episode_id"]).astype(np.int64)
    old_value = _to_numpy(trajectory["old_value"]).astype(np.float32)
    if reward_vec.ndim != 3 or reward_vec.shape[-1] != 4:
        raise ValueError(f"reward_vec must have shape [T, B, 4], got {reward_vec.shape}")
    if done.shape != reward_vec.shape[:2]:
        raise ValueError("done shape must match reward_vec [T, B]")
    if actor_seat.shape != done.shape:
        raise ValueError("actor_seat shape must match done")

    horizon, batch_size = done.shape
    returns = np.zeros((horizon, batch_size), dtype=np.float32)
    valid = np.zeros((horizon, batch_size), dtype=bool)
    incomplete = np.ones((horizon, batch_size), dtype=bool)
    episode_lengths: list[int] = []
    completed_episode_returns: list[np.ndarray] = []
    terminal_final_scores: list[np.ndarray] = []
    final_scores = None
    if "terminal_final_scores" in trajectory:
        final_scores = _to_numpy(trajectory["terminal_final_scores"]).astype(np.float32)

    for env_ix in range(batch_size):
        terminal_indices = np.flatnonzero(done[:, env_ix])
        if terminal_indices.size == 0:
            continue
        segment_start = 0
        for terminal_ix in terminal_indices:
            segment_slice = slice(segment_start, terminal_ix + 1)
            valid[segment_slice, env_ix] = True
            incomplete[segment_slice, env_ix] = False
            segment_rewards = reward_vec[segment_slice, env_ix, :]
            completed_episode_returns.append(np.sum(segment_rewards, axis=0) / float(reward_normalizer))
            episode_lengths.append(int(terminal_ix - segment_start + 1))
            if final_scores is not None:
                terminal_final_scores.append(final_scores[terminal_ix, env_ix, :])
            for row_ix in range(segment_start, terminal_ix + 1):
                seat = actor_seat[row_ix, env_ix]
                acc = 0.0
                discount = 1.0
                for future_ix in range(row_ix, terminal_ix + 1):
                    acc += discount * float(reward_vec[future_ix, env_ix, seat])
                    discount *= float(gamma)
                returns[row_ix, env_ix] = acc / float(reward_normalizer)
            segment_start = terminal_ix + 1

    advantage = returns - old_value
    valid_advantage = advantage[valid]
    if valid_advantage.size:
        adv_mean = float(np.mean(valid_advantage))
        adv_std = float(np.std(valid_advantage))
        advantage_normalized = np.array(advantage, copy=True)
        advantage_normalized[valid] = (valid_advantage - adv_mean) / max(adv_std, 1.0e-8)
    else:
        adv_mean = 0.0
        adv_std = 0.0
        advantage_normalized = np.zeros_like(advantage)

    completed_keys = set(zip(episode_id[done].tolist(), np.where(done)[1].tolist()))
    started_keys = set(zip(episode_id.reshape(-1).tolist(), np.tile(np.arange(batch_size), horizon).tolist()))
    return {
        "return": returns,
        "advantage": advantage,
        "advantage_normalized": advantage_normalized.astype(np.float32),
        "valid_for_ppo": valid,
        "incomplete_episode_suffix": incomplete,
        "usable_row_count": int(np.sum(valid)),
        "masked_incomplete_row_count": int(np.sum(~valid)),
        "usable_row_fraction": float(np.mean(valid)),
        "terminal_count": int(np.sum(done)),
        "completed_episode_count": int(len(completed_keys)),
        "incomplete_episode_count": int(len(started_keys - completed_keys)),
        "advantage_mean_before_norm": adv_mean,
        "advantage_std_before_norm": adv_std,
        "episode_lengths": np.asarray(episode_lengths, dtype=np.int32),
        "completed_episode_returns": (
            np.asarray(completed_episode_returns, dtype=np.float32)
            if completed_episode_returns
            else np.zeros((0, 4), dtype=np.float32)
        ),
        "terminal_final_scores": (
            np.asarray(terminal_final_scores, dtype=np.float32)
            if terminal_final_scores
            else np.zeros((0, 4), dtype=np.float32)
        ),
    }


def _stat(prefix: str, values: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float | int | None]:
    arr = np.asarray(values)
    if mask is not None:
        arr = arr[np.asarray(mask).astype(bool)]
    arr = arr.astype(np.float64).reshape((-1,))
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {
            f"{prefix}_min": None,
            f"{prefix}_max": None,
            f"{prefix}_mean": None,
            f"{prefix}_std": None,
        }
    return {
        f"{prefix}_min": float(np.min(finite)),
        f"{prefix}_max": float(np.max(finite)),
        f"{prefix}_mean": float(np.mean(finite)),
        f"{prefix}_std": float(np.std(finite)),
    }


def reward_sanity_report(trajectory: dict[str, Any], returns_payload: dict[str, Any]) -> dict[str, Any]:
    reward_vec = _to_numpy(trajectory["reward_vec"]).astype(np.float32)
    done = _to_numpy(trajectory["done"]).astype(bool)
    old_value = _to_numpy(trajectory["old_value"]).astype(np.float32)
    returns = np.asarray(returns_payload["return"], dtype=np.float32)
    advantage = np.asarray(returns_payload["advantage"], dtype=np.float32)
    advantage_norm = np.asarray(returns_payload["advantage_normalized"], dtype=np.float32)
    valid = np.asarray(returns_payload["valid_for_ppo"], dtype=bool)
    finite_arrays = [reward_vec, returns, old_value, advantage, advantage_norm]
    nan_count = int(sum(np.isnan(arr).sum() for arr in finite_arrays))
    inf_count = int(sum(np.isinf(arr).sum() for arr in finite_arrays))
    reward_sum = np.sum(reward_vec, axis=-1)
    actor_seat = _to_numpy(trajectory["actor_seat"]).astype(np.int64)
    report: dict[str, Any] = {
        "reward_vec_unit": returns_payload.get("reward_unit", "points"),
        "reward_type": returns_payload.get("reward_type", "per_actor_reward_to_go"),
        "reward_source": returns_payload.get("reward_source", "step_reward_vec"),
        "normalizer": returns_payload.get("normalizer"),
        "step_reward_vec_used_in_return": returns_payload.get("step_reward_vec_used_in_return", True),
        "terminal_extra_reward_enabled": returns_payload.get("terminal_extra_reward_enabled", False),
        "score_delta_double_count_check": returns_payload.get("score_delta_double_count_check", "not_applicable"),
        "policy_version_mismatch_count": int(returns_payload.get("policy_version_mismatch_count", 0)),
        "reward_sum_note": (
            "MahJax riichi sticks/kyotaku and carried deposits can make intermediate "
            "reward_vec sums non-zero; terminal score deltas remain captured before autoreset."
        ),
        "reward_nonzero_count": int(np.count_nonzero(reward_vec)),
        "terminal_reward_nonzero_count": int(np.count_nonzero(reward_vec[done])),
        "reward_sum_mean": float(np.mean(reward_sum)) if reward_sum.size else None,
        "reward_sum_abs_mean": float(np.mean(np.abs(reward_sum))) if reward_sum.size else None,
        "usable_row_count": int(returns_payload["usable_row_count"]),
        "masked_incomplete_row_count": int(returns_payload["masked_incomplete_row_count"]),
        "usable_row_fraction": float(returns_payload["usable_row_fraction"]),
        "terminal_count": int(returns_payload["terminal_count"]),
        "episodes_collected": int(returns_payload["completed_episode_count"] + returns_payload["incomplete_episode_count"]),
        "completed_episode_count": int(returns_payload["completed_episode_count"]),
        "incomplete_episode_count": int(returns_payload["incomplete_episode_count"]),
        "nan_count": nan_count,
        "inf_count": inf_count,
    }
    report.update(_stat("reward", reward_vec))
    report.update(_stat("return", returns, valid))
    report.update(_stat("value", old_value, valid))
    report.update(_stat("advantage", advantage, valid))
    report.update(_stat("advantage_normalized", advantage_norm, valid))
    report["return_by_actor_seat"] = _grouped_stats(returns, actor_seat, valid, group_count=4)
    report["completed_episode_return_by_seat"] = _seat_stats(
        np.asarray(returns_payload.get("completed_episode_returns", np.zeros((0, 4))), dtype=np.float32)
    )
    report["terminal_return_by_rank"] = _terminal_return_by_rank(
        np.asarray(returns_payload.get("completed_episode_returns", np.zeros((0, 4))), dtype=np.float32),
        np.asarray(returns_payload.get("terminal_final_scores", np.zeros((0, 4))), dtype=np.float32),
    )
    report.update(_stat("episode_length", np.asarray(returns_payload.get("episode_lengths", []), dtype=np.float32)))
    return report


def _grouped_stats(
    values: np.ndarray,
    groups: np.ndarray,
    mask: np.ndarray,
    *,
    group_count: int,
) -> dict[str, dict[str, float | int | None]]:
    result = {}
    for group in range(group_count):
        group_mask = np.asarray(mask, dtype=bool) & (np.asarray(groups) == group)
        arr = np.asarray(values)[group_mask].astype(np.float64)
        if arr.size == 0:
            result[str(group)] = {"count": 0, "mean": None, "std": None}
        else:
            result[str(group)] = {"count": int(arr.size), "mean": float(np.mean(arr)), "std": float(np.std(arr))}
    return result


def _seat_stats(values: np.ndarray) -> dict[str, dict[str, float | int | None]]:
    arr = np.asarray(values, dtype=np.float64)
    result = {}
    for seat in range(4):
        seat_values = arr[:, seat] if arr.ndim == 2 and arr.shape[0] else np.asarray([], dtype=np.float64)
        if seat_values.size == 0:
            result[str(seat)] = {"count": 0, "mean": None, "std": None}
        else:
            result[str(seat)] = {
                "count": int(seat_values.size),
                "mean": float(np.mean(seat_values)),
                "std": float(np.std(seat_values)),
            }
    return result


def _ranks_from_scores(scores: np.ndarray) -> np.ndarray:
    higher = scores[:, None, :] > scores[:, :, None]
    equal = scores[:, None, :] == scores[:, :, None]
    return 1.0 + np.sum(higher, axis=-1).astype(np.float32) + 0.5 * (
        np.sum(equal, axis=-1).astype(np.float32) - 1.0
    )


def _terminal_return_by_rank(episode_returns: np.ndarray, terminal_scores: np.ndarray) -> dict[str, dict[str, float | int | None]]:
    returns = np.asarray(episode_returns, dtype=np.float64)
    scores = np.asarray(terminal_scores, dtype=np.float64)
    result = {}
    if returns.ndim != 2 or scores.ndim != 2 or returns.shape[0] == 0 or returns.shape != scores.shape:
        return {str(rank): {"count": 0, "mean": None, "std": None} for rank in [1, 2, 3, 4]}
    ranks = _ranks_from_scores(scores)
    for rank in sorted(np.unique(ranks).astype(np.float32).tolist()):
        vals = returns[ranks == float(rank)]
        key = f"{float(rank):g}"
        if vals.size:
            result[key] = {"count": int(vals.size), "mean": float(np.mean(vals)), "std": float(np.std(vals))}
        else:
            result[key] = {"count": 0, "mean": None, "std": None}
    return result


def flatten_valid_batch(trajectory: dict[str, Any], returns_payload: dict[str, Any]) -> dict[str, Any]:
    valid = np.asarray(returns_payload["valid_for_ppo"], dtype=bool).reshape((-1,))
    if not np.any(valid):
        raise ValueError("no valid PPO rows; increase rollout_len or batch_size")

    def flatten_tree(value):
        arr = _to_numpy(value)
        return arr.reshape((arr.shape[0] * arr.shape[1],) + arr.shape[2:])[valid]

    obs = jax.tree_util.tree_map(flatten_tree, trajectory["obs"])
    return {
        "obs": obs,
        "legal_mask": flatten_tree(trajectory["legal_mask"]).astype(bool),
        "action": flatten_tree(trajectory["action"]).astype(np.int32),
        "old_logp": flatten_tree(trajectory["old_logp"]).astype(np.float32),
        "old_value": flatten_tree(trajectory["old_value"]).astype(np.float32),
        "return": np.asarray(returns_payload["return"], dtype=np.float32).reshape((-1,))[valid],
        "advantage": np.asarray(returns_payload["advantage_normalized"], dtype=np.float32).reshape((-1,))[valid],
    }


def legal_masked_entropy_from_logits(logits, legal_mask, temperature: float):
    from mahjax_native.model import distribution_logits

    behavior_logits = distribution_logits(logits, legal_mask, temperature)
    probs = jax.nn.softmax(behavior_logits, axis=-1)
    logp = jax.nn.log_softmax(behavior_logits, axis=-1)
    return -jnp.sum(jnp.where(legal_mask, probs * logp, 0.0), axis=-1)


def legal_masked_kl_from_logits(new_logits, anchor_logits, legal_mask, temperature: float, *, direction: str = "policy_to_anchor"):
    from mahjax_native.model import distribution_logits

    new_behavior = distribution_logits(new_logits, legal_mask, temperature)
    anchor_behavior = distribution_logits(anchor_logits, legal_mask, temperature)
    new_probs = jax.nn.softmax(new_behavior, axis=-1)
    new_logp = jax.nn.log_softmax(new_behavior, axis=-1)
    anchor_probs = jax.nn.softmax(anchor_behavior, axis=-1)
    anchor_logp = jax.nn.log_softmax(anchor_behavior, axis=-1)
    if direction == "policy_to_anchor":
        return jnp.sum(jnp.where(legal_mask, new_probs * (new_logp - anchor_logp), 0.0), axis=-1)
    if direction == "anchor_to_policy":
        return jnp.sum(jnp.where(legal_mask, anchor_probs * (anchor_logp - new_logp), 0.0), axis=-1)
    raise ValueError(f"unsupported bc_kl direction: {direction}")


def recompute_action_logp(model, params, obs, legal_mask, action, *, temperature: float):
    from mahjax_native.model import distribution_logits, gather_action_logp

    logits, value = model.apply({"params": params}, obs, train=False)
    behavior_logits = distribution_logits(logits, legal_mask, temperature)
    return gather_action_logp(behavior_logits, action), value, behavior_logits


def old_logp_recompute_report(model, params, trajectory: dict[str, Any], *, temperature: float) -> dict[str, float]:
    old_logp_by_step = jnp.asarray(trajectory["old_logp"])
    action_by_step = jnp.asarray(trajectory["action"])
    legal_by_step = jnp.asarray(trajectory["legal_mask"])
    obs_by_step = jax.tree_util.tree_map(jnp.asarray, trajectory["obs"])

    def recompute_step(inputs):
        obs_t, legal_t, action_t = inputs
        recomputed_t, _value_t, _behavior_logits_t = recompute_action_logp(
            model,
            params,
            obs_t,
            legal_t,
            action_t,
            temperature=temperature,
        )
        return recomputed_t

    # Preserve the same per-rollout-step batch shape used during collection.
    # Flattening [T, B] to one large batch changes CUDA/JAX matmul numerics
    # enough to violate the strict H2 old-logp max-diff gate.
    recomputed_by_step = jax.lax.map(
        recompute_step,
        (obs_by_step, legal_by_step, action_by_step),
    )
    diff = jnp.abs(recomputed_by_step.reshape((-1,)) - old_logp_by_step.reshape((-1,)))
    report = {
        "old_logp_recompute_max_abs_diff": float(jnp.max(diff)),
        "old_logp_recompute_mean_abs_diff": float(jnp.mean(diff)),
        "old_logp_recompute_p99_abs_diff": float(jnp.percentile(diff, 99.0)),
        "old_logp_recompute_p999_abs_diff": float(jnp.percentile(diff, 99.9)),
        "old_logp_recompute_shape_mode": "per_rollout_step_batch",
    }
    if "behavior_logits" in trajectory:
        from mahjax_native.model import gather_action_logp

        action = action_by_step.reshape((-1,))
        stored_logits = jnp.asarray(trajectory["behavior_logits"]).reshape((-1, trajectory["behavior_logits"].shape[-1]))
        stored_logp = gather_action_logp(stored_logits, action)
        stored_diff = jnp.abs(stored_logp - old_logp_by_step.reshape((-1,)))
        report.update(
            {
                "old_logp_stored_behavior_logits_max_abs_diff": float(jnp.max(stored_diff)),
                "old_logp_stored_behavior_logits_mean_abs_diff": float(jnp.mean(stored_diff)),
            }
        )
    return report


def global_norm(tree) -> jnp.ndarray:
    leaves = [jnp.asarray(leaf) for leaf in jax.tree_util.tree_leaves(tree)]
    if not leaves:
        return jnp.asarray(0.0, dtype=jnp.float32)
    return jnp.sqrt(sum(jnp.sum(jnp.square(leaf.astype(jnp.float32))) for leaf in leaves))


def make_ppo_train_step(model, anchor_params, ppo_config: PPOConfig, bc_kl_config: BCKLConfig):
    def loss_fn(params, batch):
        from mahjax_native.model import distribution_logits, gather_action_logp

        obs = batch["obs"]
        legal = batch["legal_mask"].astype(jnp.bool_)
        action = batch["action"].astype(jnp.int32)
        old_logp = batch["old_logp"].astype(jnp.float32)
        returns = batch["return"].astype(jnp.float32)
        advantage = batch["advantage"].astype(jnp.float32)
        logits, value = model.apply({"params": params}, obs, train=True)
        behavior_logits = distribution_logits(logits, legal, ppo_config.update_temperature)
        new_logp = gather_action_logp(behavior_logits, action)
        log_ratio = new_logp - old_logp
        ratio = jnp.exp(new_logp - old_logp)
        clipped_ratio = jnp.clip(ratio, 1.0 - ppo_config.clip_range, 1.0 + ppo_config.clip_range)
        policy_loss = -jnp.mean(jnp.minimum(ratio * advantage, clipped_ratio * advantage))
        value_loss = jnp.mean(jnp.square(value - returns))
        entropy = jnp.mean(legal_masked_entropy_from_logits(logits, legal, ppo_config.update_temperature))
        approx_kl = jnp.mean(old_logp - new_logp)
        approx_kl_nonnegative = jnp.mean((ratio - 1.0) - log_ratio)
        approx_kl_sq = 0.5 * jnp.mean(jnp.square(log_ratio))
        clip_fraction = jnp.mean((jnp.abs(ratio - 1.0) > ppo_config.clip_range).astype(jnp.float32))
        bc_kl = jnp.asarray(0.0, dtype=jnp.float32)
        if bc_kl_config.enabled:
            anchor_logits, _anchor_value = model.apply({"params": anchor_params}, obs, train=False)
            bc_kl = jnp.mean(
                legal_masked_kl_from_logits(
                    logits,
                    anchor_logits,
                    legal,
                    bc_kl_config.temperature,
                    direction=bc_kl_config.direction,
                )
            )
        loss = (
            policy_loss
            + ppo_config.value_coef * value_loss
            - ppo_config.entropy_coef * entropy
            + bc_kl_config.coef * bc_kl
        )
        metrics = {
            "loss": loss,
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy,
            "ppo_approx_kl": approx_kl,
            "ppo_approx_kl_nonnegative": approx_kl_nonnegative,
            "ppo_approx_kl_sq": approx_kl_sq,
            "clip_fraction": clip_fraction,
            "bc_kl": bc_kl,
            "value_min": jnp.min(value),
            "value_max": jnp.max(value),
            "value_mean": jnp.mean(value),
            "value_std": jnp.std(value),
        }
        return loss, metrics

    @jax.jit
    def train_step(params, batch):
        (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, batch)
        grad_norm = global_norm(grads)
        scale = jnp.minimum(1.0, ppo_config.max_grad_norm / (grad_norm + 1.0e-8))
        clipped_grads = jax.tree_util.tree_map(lambda g: g * scale, grads)
        next_params = jax.tree_util.tree_map(
            lambda p, g: p - ppo_config.learning_rate * g,
            params,
            clipped_grads,
        )
        metrics = dict(metrics)
        metrics["loss"] = loss
        metrics["total_grad_norm"] = grad_norm
        metrics["grad_clip_scale"] = scale
        return next_params, metrics

    return train_step


def _value_head_key(params) -> str:
    dense_keys = []
    for key in params:
        if isinstance(key, str) and key.startswith("Dense_"):
            try:
                dense_keys.append((int(key.split("_", 1)[1]), key))
            except ValueError:
                continue
    if not dense_keys:
        raise ValueError("could not find Flax Dense_* value head in params")
    return sorted(dense_keys)[-1][1]


def zero_value_head(params):
    key = _value_head_key(params)
    return {
        **params,
        key: {
            name: jnp.zeros_like(value)
            for name, value in params[key].items()
        },
    }


def make_value_warmup_step(model, *, value_head_key: str, learning_rate: float, max_grad_norm: float):
    def value_loss_fn(params, batch):
        obs = batch["obs"]
        returns = batch["return"].astype(jnp.float32)
        _logits, value = model.apply({"params": params}, obs, train=True)
        loss = jnp.mean(jnp.square(value - returns))
        metrics = {
            "critic_warmup_value_loss": loss,
            "critic_warmup_value_min": jnp.min(value),
            "critic_warmup_value_max": jnp.max(value),
            "critic_warmup_value_mean": jnp.mean(value),
            "critic_warmup_value_std": jnp.std(value),
        }
        return loss, metrics

    @jax.jit
    def warmup_step(params, batch):
        (loss, metrics), grads = jax.value_and_grad(value_loss_fn, has_aux=True)(params, batch)
        value_grads = {
            key: grads[key] if key == value_head_key else jax.tree_util.tree_map(jnp.zeros_like, params[key])
            for key in params
        }
        grad_norm = global_norm(value_grads)
        scale = jnp.minimum(1.0, max_grad_norm / (grad_norm + 1.0e-8))
        clipped_grads = jax.tree_util.tree_map(lambda g: g * scale, value_grads)
        next_params = jax.tree_util.tree_map(lambda p, g: p - learning_rate * g, params, clipped_grads)
        metrics = dict(metrics)
        metrics["critic_warmup_loss"] = loss
        metrics["critic_warmup_grad_norm"] = grad_norm
        metrics["critic_warmup_grad_clip_scale"] = scale
        return next_params, metrics

    return warmup_step


def explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> float | None:
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)
    if y_true.size == 0:
        return None
    variance = np.var(y_true)
    if variance < 1.0e-12:
        return None
    return float(1.0 - np.var(y_true - y_pred) / variance)
