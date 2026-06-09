from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import numpy as np


@dataclass(frozen=True)
class RewardConfig:
    type: str = "step_score_delta"
    source: str = "step_reward_vec"
    unit: str = "raw_points"
    normalizer_value: float = 10000.0
    use_step_reward_vec: bool = True
    terminal_extra_reward_enabled: bool = False
    rank_points: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class ActorAwareReturnConfig:
    type: str = "actor_aware_truncated_gae"
    same_seat_segment_len: int = 16
    bootstrap_tail: str = "next_same_seat_value"
    gamma: float = 1.0
    gae_lambda: float = 0.95
    carry_over_trajectory_buffer: bool = False
    mask_incomplete_episode_suffix: bool = False
    reward: RewardConfig = RewardConfig()


@dataclass(frozen=True)
class ActorAwareTrajectoryBuffer:
    trajectory: dict[str, np.ndarray]
    policy_version: int | None = None
    dropped_row_count: int = 0
    policy_version_mismatch_count: int = 0

    @property
    def row_count(self) -> int:
        done = self.trajectory.get("done")
        return 0 if done is None else int(done.shape[0])


def _to_numpy(value: Any) -> np.ndarray:
    return np.asarray(jax.device_get(value))


def _required_2d(name: str, trajectory: dict[str, Any], *, dtype) -> np.ndarray:
    if name not in trajectory:
        raise KeyError(f"trajectory is missing {name!r}")
    arr = _to_numpy(trajectory[name]).astype(dtype)
    if arr.ndim != 2:
        raise ValueError(f"{name} must have shape [T, B], got {arr.shape}")
    return arr


def _compute_rank_points_from_scores(scores: np.ndarray, rank_points: np.ndarray) -> np.ndarray:
    if scores.ndim != 3 or scores.shape[-1] != 4:
        raise ValueError(f"terminal_final_scores must have shape [T, B, 4], got {scores.shape}")
    if rank_points.shape != (4,):
        raise ValueError(f"rank_points must have shape [4], got {rank_points.shape}")
    higher = scores[:, :, None, :] > scores[:, :, :, None]
    equal = scores[:, :, None, :] == scores[:, :, :, None]
    higher_count = np.sum(higher, axis=-1).astype(np.int64)
    equal_count = np.sum(equal, axis=-1).astype(np.int64)
    positions = np.arange(4, dtype=np.int64)
    rank_mask = (positions[None, None, None, :] >= higher_count[:, :, :, None]) & (
        positions[None, None, None, :] < (higher_count + equal_count)[:, :, :, None]
    )
    point_sum = np.sum(np.where(rank_mask, rank_points[None, None, None, :], 0.0), axis=-1)
    return point_sum / equal_count.astype(np.float32)


def _build_step_rewards(trajectory: dict[str, Any], reward: RewardConfig) -> tuple[np.ndarray, dict[str, Any]]:
    done = _required_2d("done", trajectory, dtype=bool)
    if "hanchan_done" in trajectory:
        done = _to_numpy(trajectory["hanchan_done"]).astype(bool)
    horizon, batch_size = done.shape
    rewards = np.zeros((horizon, batch_size, 4), dtype=np.float32)
    step_reward_used = False
    terminal_injected = False

    if reward.use_step_reward_vec or reward.source in {"step_reward_vec", "hybrid"}:
        reward_vec = _to_numpy(trajectory["reward_vec"]).astype(np.float32)
        if reward_vec.shape != rewards.shape:
            raise ValueError(f"reward_vec must have shape [T, B, 4], got {reward_vec.shape}")
        rewards += reward_vec
        step_reward_used = True

    if reward.source in {"terminal_injected", "hybrid"} or reward.terminal_extra_reward_enabled:
        if reward.type == "rank_uma":
            if "terminal_order_points" not in trajectory:
                raise KeyError("rank_uma terminal reward requires trajectory['terminal_order_points']")
            terminal_values = _to_numpy(trajectory["terminal_order_points"]).astype(np.float32)
        elif reward.type == "terminal_rank_points":
            if "terminal_final_scores" not in trajectory:
                raise KeyError("terminal_rank_points reward requires trajectory['terminal_final_scores']")
            if reward.rank_points is None:
                raise ValueError("terminal_rank_points reward requires reward.rank_points")
            terminal_values = _compute_rank_points_from_scores(
                _to_numpy(trajectory["terminal_final_scores"]).astype(np.float32),
                np.asarray(reward.rank_points, dtype=np.float32),
            )
        elif reward.type == "raw_score_delta_from_final":
            if "terminal_final_scores" not in trajectory:
                raise KeyError("raw_score_delta_from_final requires trajectory['terminal_final_scores']")
            final_scores = _to_numpy(trajectory["terminal_final_scores"]).astype(np.float32)
            initial_scores = np.full_like(final_scores, 25000.0, dtype=np.float32)
            terminal_values = final_scores - initial_scores
        else:
            terminal_values = np.zeros_like(rewards)
        if terminal_values.shape != rewards.shape:
            raise ValueError(f"terminal reward values must have shape [T, B, 4], got {terminal_values.shape}")
        rewards += np.where(done[:, :, None], terminal_values, 0.0)
        terminal_injected = True

    if reward.source == "terminal_injected" and step_reward_used:
        raise ValueError("terminal_injected reward must not use step_reward_vec")

    return rewards / float(reward.normalizer_value), {
        "reward_type": reward.type,
        "reward_source": reward.source,
        "reward_unit": reward.unit,
        "rank_points": list(reward.rank_points) if reward.rank_points is not None else None,
        "normalizer": float(reward.normalizer_value),
        "step_reward_vec_used_in_return": bool(step_reward_used),
        "terminal_extra_reward_enabled": bool(terminal_injected),
        "score_delta_double_count_check": "pass" if not (terminal_injected and step_reward_used) else "fail",
    }


def _episode_segments(done: np.ndarray, env_ix: int) -> list[tuple[int, int]]:
    starts_and_ends: list[tuple[int, int]] = []
    start = 0
    for terminal_ix in np.flatnonzero(done[:, env_ix]):
        starts_and_ends.append((start, int(terminal_ix)))
        start = int(terminal_ix) + 1
    return starts_and_ends


def _normalize_advantage(advantage: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, float, float]:
    out = np.zeros_like(advantage, dtype=np.float32)
    values = advantage[valid]
    if values.size == 0:
        return out, 0.0, 0.0
    mean = float(np.mean(values))
    std = float(np.std(values))
    out[valid] = (values - mean) / max(std, 1.0e-8)
    return out, mean, std


def _trajectory_horizon(trajectory: dict[str, Any]) -> int:
    return int(_required_2d("done", trajectory, dtype=bool).shape[0])


def _to_numpy_trajectory(trajectory: dict[str, Any]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    horizon = _trajectory_horizon(trajectory)
    for key, value in trajectory.items():
        arr = _to_numpy(value)
        if arr.ndim >= 1 and arr.shape[0] == horizon:
            out[key] = arr
    return out


def _concat_trajectory_rows(left: dict[str, Any], right: dict[str, Any]) -> dict[str, np.ndarray]:
    left_np = _to_numpy_trajectory(left)
    right_np = _to_numpy_trajectory(right)
    out: dict[str, np.ndarray] = {}
    for key, right_arr in right_np.items():
        left_arr = left_np.get(key)
        if left_arr is not None and left_arr.shape[1:] == right_arr.shape[1:]:
            out[key] = np.concatenate([left_arr, right_arr], axis=0)
        else:
            out[key] = right_arr
    return out


def _slice_trajectory_rows(trajectory: dict[str, Any], start: int, end: int | None = None) -> dict[str, np.ndarray]:
    trajectory_np = _to_numpy_trajectory(trajectory)
    return {key: value[start:end].copy() for key, value in trajectory_np.items()}


def _unique_policy_version(trajectory: dict[str, Any]) -> tuple[int | None, int]:
    if "policy_version" not in trajectory:
        return None, 0
    versions = _to_numpy(trajectory["policy_version"]).reshape(-1)
    if versions.size == 0:
        return None, 0
    unique, counts = np.unique(versions.astype(np.int64), return_counts=True)
    if len(unique) == 1:
        return int(unique[0]), 0
    return None, int(versions.size - int(np.max(counts)))


def _incomplete_suffix_start(done: np.ndarray) -> int:
    if done.size == 0:
        return 0
    starts = []
    for env_ix in range(done.shape[1]):
        terminals = np.flatnonzero(done[:, env_ix])
        starts.append(int(terminals[-1]) + 1 if terminals.size else 0)
    return min(starts) if starts else 0


def _make_carry_over_buffer(
    trajectory: dict[str, Any],
    *,
    policy_version: int | None,
    dropped_row_count: int = 0,
    policy_version_mismatch_count: int = 0,
) -> ActorAwareTrajectoryBuffer:
    done = _required_2d("done", trajectory, dtype=bool)
    if "hanchan_done" in trajectory:
        done = _to_numpy(trajectory["hanchan_done"]).astype(bool)
    suffix_start = _incomplete_suffix_start(done)
    suffix = _slice_trajectory_rows(trajectory, suffix_start, None)
    return ActorAwareTrajectoryBuffer(
        trajectory=suffix,
        policy_version=policy_version,
        dropped_row_count=dropped_row_count,
        policy_version_mismatch_count=policy_version_mismatch_count,
    )


def _slice_returns_payload_to_current(
    payload: dict[str, Any],
    *,
    current_start: int,
    current_horizon: int,
    current_done: np.ndarray,
    policy_version_mismatch_count: int,
    force_invalid: bool,
) -> dict[str, Any]:
    end = current_start + current_horizon
    out = dict(payload)
    for key in ("return", "advantage", "advantage_normalized", "valid_for_ppo", "incomplete_episode_suffix"):
        out[key] = np.asarray(payload[key][current_start:end]).copy()
    if force_invalid:
        out["valid_for_ppo"][:] = False
        out["incomplete_episode_suffix"][:] = True
        out["return"][:] = 0.0
        out["advantage"][:] = 0.0
    out["advantage_normalized"], adv_mean, adv_std = _normalize_advantage(out["advantage"], out["valid_for_ppo"])
    out["usable_row_count"] = int(np.sum(out["valid_for_ppo"]))
    out["masked_incomplete_row_count"] = int(np.sum(~out["valid_for_ppo"]))
    out["usable_row_fraction"] = float(np.mean(out["valid_for_ppo"])) if out["valid_for_ppo"].size else 0.0
    out["terminal_count"] = int(np.sum(current_done))
    out["completed_episode_count"] = int(np.sum(current_done))
    out["incomplete_episode_count"] = int(current_done.shape[1] - np.sum(current_done, axis=0).astype(bool).sum())
    out["advantage_mean_before_norm"] = adv_mean
    out["advantage_std_before_norm"] = adv_std
    out["policy_version_mismatch_count"] = int(policy_version_mismatch_count)
    return out


def build_full_terminal_actor_aware_gae(
    trajectory: dict[str, Any],
    *,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    reward: RewardConfig | None = None,
) -> dict[str, Any]:
    reward = reward or RewardConfig()
    done = _required_2d("done", trajectory, dtype=bool)
    if "hanchan_done" in trajectory:
        done = _to_numpy(trajectory["hanchan_done"]).astype(bool)
    actor_seat = _required_2d("actor_seat", trajectory, dtype=np.int64)
    episode_id = _required_2d("episode_id", trajectory, dtype=np.int64)
    old_value = _required_2d("old_value", trajectory, dtype=np.float32)
    step_rewards, reward_report = _build_step_rewards(trajectory, reward)
    if actor_seat.shape != done.shape or old_value.shape != done.shape:
        raise ValueError("actor_seat and old_value must match done shape")

    horizon, batch_size = done.shape
    returns = np.zeros((horizon, batch_size), dtype=np.float32)
    advantage = np.zeros((horizon, batch_size), dtype=np.float32)
    valid = np.zeros((horizon, batch_size), dtype=bool)
    incomplete = np.ones((horizon, batch_size), dtype=bool)
    episode_lengths: list[int] = []
    completed_episode_returns: list[np.ndarray] = []
    terminal_final_scores: list[np.ndarray] = []
    final_scores = (
        _to_numpy(trajectory["terminal_final_scores"]).astype(np.float32)
        if "terminal_final_scores" in trajectory
        else None
    )

    for env_ix in range(batch_size):
        for start, terminal_ix in _episode_segments(done, env_ix):
            valid[start : terminal_ix + 1, env_ix] = True
            incomplete[start : terminal_ix + 1, env_ix] = False
            segment_rewards = step_rewards[start : terminal_ix + 1, env_ix, :]
            completed_episode_returns.append(np.sum(segment_rewards, axis=0))
            episode_lengths.append(int(terminal_ix - start + 1))
            if final_scores is not None:
                terminal_final_scores.append(final_scores[terminal_ix, env_ix, :])
            for seat in range(4):
                row_ixs = [
                    ix
                    for ix in range(start, terminal_ix + 1)
                    if int(actor_seat[ix, env_ix]) == seat
                ]
                next_adv = 0.0
                for pos in range(len(row_ixs) - 1, -1, -1):
                    row_ix = row_ixs[pos]
                    next_row_ix = row_ixs[pos + 1] if pos + 1 < len(row_ixs) else None
                    stop_ix = next_row_ix if next_row_ix is not None else terminal_ix + 1
                    interval_reward = 0.0
                    discount = 1.0
                    for step_ix in range(row_ix, stop_ix):
                        interval_reward += discount * float(step_rewards[step_ix, env_ix, seat])
                        discount *= float(gamma)
                    next_value = float(old_value[next_row_ix, env_ix]) if next_row_ix is not None else 0.0
                    delta = interval_reward + discount * next_value - float(old_value[row_ix, env_ix])
                    row_adv = delta + discount * float(gae_lambda) * next_adv
                    advantage[row_ix, env_ix] = row_adv
                    returns[row_ix, env_ix] = row_adv + float(old_value[row_ix, env_ix])
                    next_adv = row_adv

    advantage_normalized, adv_mean, adv_std = _normalize_advantage(advantage, valid)
    completed_keys = set(zip(episode_id[done].tolist(), np.where(done)[1].tolist()))
    started_keys = set(zip(episode_id.reshape(-1).tolist(), np.tile(np.arange(batch_size), horizon).tolist()))
    payload: dict[str, Any] = {
        "return": returns,
        "advantage": advantage,
        "advantage_normalized": advantage_normalized,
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
        "policy_version_mismatch_count": 0,
        **reward_report,
    }
    return payload


def build_actor_aware_td0_returns(
    trajectory: dict[str, Any],
    *,
    gamma: float = 1.0,
    reward: RewardConfig | None = None,
) -> dict[str, Any]:
    return build_full_terminal_actor_aware_gae(
        trajectory,
        gamma=gamma,
        gae_lambda=0.0,
        reward=reward,
    )


def build_actor_aware_truncated_gae(
    trajectory: dict[str, Any],
    *,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    same_seat_segment_len: int = 16,
    reward: RewardConfig | None = None,
    carry_over_buffer: ActorAwareTrajectoryBuffer | None = None,
    return_carry_over_buffer: bool = False,
) -> dict[str, Any]:
    current_horizon = _trajectory_horizon(trajectory)
    current_done = _required_2d("done", trajectory, dtype=bool)
    if "hanchan_done" in trajectory:
        current_done = _to_numpy(trajectory["hanchan_done"]).astype(bool)
    current_policy_version, current_policy_mismatch_count = _unique_policy_version(trajectory)
    mismatch_count = current_policy_mismatch_count
    force_invalid = current_policy_mismatch_count > 0
    combined_trajectory: dict[str, Any] = trajectory
    current_start = 0
    dropped_carry_rows = 0

    if carry_over_buffer is not None and carry_over_buffer.row_count > 0:
        buffer_policy_version = carry_over_buffer.policy_version
        if (
            buffer_policy_version is not None
            and current_policy_version is not None
            and buffer_policy_version != current_policy_version
        ):
            dropped_carry_rows = carry_over_buffer.row_count
            mismatch_count += carry_over_buffer.row_count
            combined_trajectory = trajectory
        else:
            combined_trajectory = _concat_trajectory_rows(carry_over_buffer.trajectory, trajectory)
            current_start = carry_over_buffer.row_count
            mismatch_count += carry_over_buffer.policy_version_mismatch_count

    payload = build_full_terminal_actor_aware_gae(
        combined_trajectory,
        gamma=gamma,
        gae_lambda=gae_lambda,
        reward=reward,
    )
    if current_start or force_invalid or mismatch_count:
        payload = _slice_returns_payload_to_current(
            payload,
            current_start=current_start,
            current_horizon=current_horizon,
            current_done=current_done,
            policy_version_mismatch_count=mismatch_count,
            force_invalid=force_invalid,
        )
    else:
        payload["policy_version_mismatch_count"] = int(mismatch_count)

    if return_carry_over_buffer:
        payload["carry_over_buffer"] = _make_carry_over_buffer(
            combined_trajectory,
            policy_version=current_policy_version,
            dropped_row_count=dropped_carry_rows,
            policy_version_mismatch_count=mismatch_count,
        )
    payload["same_seat_segment_len"] = int(same_seat_segment_len)
    payload["truncated_gae_reference_mode"] = (
        "carry_over_completed_terminal_chains" if carry_over_buffer is not None else "completed_terminal_chains"
    )
    return payload
