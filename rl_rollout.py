from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp

from mahjax_native.action_filters import ActionFilterName, action_filter_allowed_mask, apply_action_filter_to_legal_mask
from mahjax_native.action_spec import get_action_dim
from mahjax_native.half_audit import compute_ranks, compute_rank_order_points
from mahjax_native.obs import build_observer
from mahjax_native.rollout import count_terminal, tree_where


@dataclass(frozen=True)
class RLRolloutConfig:
    env_id: str = "red_mahjong"
    round_mode: str = "single"
    observe_type: str = "dict"
    next_round_style: str = "auto"
    batch_size: int = 1024
    rollout_len: int = 128
    mode: Literal["sample", "argmax"] = "sample"
    behavior_temperature: float = 0.5
    action_filter: ActionFilterName = "none"
    reward_score_scale: float = 100.0
    store_env_reward_vec_for_diagnostics: bool = True


def extract_scores_points(state):
    return state.round_state.score.astype(jnp.float32) * 100.0


def make_rl_rollout_chunk(env, model, config: RLRolloutConfig):
    """Create a rollout chunk for teacher-free PPO.

    The scan captures rewards and final scores from ``raw_next`` before the
    autoreset state is selected. This is the critical RL-0 boundary.
    """

    from mahjax_native.model import apply_policy
    from mahjax_native.half_context_obs import inject_runtime_context_obs

    observer = build_observer(env)
    observe_fn = jax.vmap(observer)
    batched_step = jax.vmap(env.step)
    batched_init = jax.vmap(env.init)
    batch_size = int(config.batch_size)
    rollout_len = int(config.rollout_len)
    action_dim = get_action_dim(config.env_id)
    reward_score_scale = jnp.asarray(config.reward_score_scale, dtype=jnp.float32)
    filter_allowed = action_filter_allowed_mask(config.env_id, config.action_filter)

    def chunk(params, state, rng, episode_id):
        episode_id = episode_id.astype(jnp.int32)

        def body(carry, _):
            state, rng, episode_id = carry
            rng, policy_rng, step_rng, reset_rng = jax.random.split(rng, 4)
            obs = inject_runtime_context_obs(
                observe_fn(state),
                state,
                model.config.context_feature_path_order,
            )
            legal = state.legal_action_mask.astype(jnp.bool_)
            effective_legal, action_filter_changed = apply_action_filter_to_legal_mask(legal, filter_allowed)
            actor_seat = state.current_player.astype(jnp.int32)
            actor_wind = jnp.take_along_axis(
                state.round_state.seat_wind.astype(jnp.int32),
                actor_seat[:, None],
                axis=-1,
            ).squeeze(-1)
            round_before = state.round_state.round.astype(jnp.int32)
            honba_before = state.round_state.honba.astype(jnp.int32)
            kyotaku_before = state.round_state.kyotaku.astype(jnp.int32)
            raw_score_before = extract_scores_points(state)
            action, old_logp, old_value, behavior_logits = apply_policy(
                model,
                params,
                obs,
                effective_legal,
                policy_rng,
                mode=config.mode,
                temperature=config.behavior_temperature,
            )
            chosen_legal = jnp.take_along_axis(legal, action[:, None], axis=-1).squeeze(-1)
            all_false_mask = legal.sum(axis=-1) == 0
            raw_next = batched_step(state, action, jax.random.split(step_rng, batch_size))
            done = count_terminal(raw_next)
            hanchan_done = done
            round_after = raw_next.round_state.round.astype(jnp.int32)
            honba_after = raw_next.round_state.honba.astype(jnp.int32)
            kyotaku_after = raw_next.round_state.kyotaku.astype(jnp.int32)
            round_transition = (round_after != round_before) | (honba_after != honba_before) | (
                kyotaku_after != kyotaku_before
            )
            kyoku_done = round_transition & ~hanchan_done
            reward_vec = raw_next.rewards.astype(jnp.float32) * reward_score_scale
            raw_score_after = extract_scores_points(raw_next)
            terminal_final_ranks_raw = compute_ranks(raw_score_after)
            terminal_order_points_raw = compute_rank_order_points(
                raw_score_after,
                raw_next.round_state.order_points.astype(jnp.float32),
            )
            terminal_final_scores = jnp.where(done[:, None], raw_score_after, jnp.zeros_like(raw_score_after))
            terminal_final_ranks = jnp.where(done[:, None], terminal_final_ranks_raw, jnp.zeros_like(terminal_final_ranks_raw))
            terminal_order_points = jnp.where(
                done[:, None],
                terminal_order_points_raw,
                jnp.zeros_like(terminal_order_points_raw),
            )
            reset_state = batched_init(jax.random.split(reset_rng, batch_size))
            next_state = tree_where(done, reset_state, raw_next)
            row = {
                "obs": obs,
                "legal_mask": effective_legal,
                "raw_legal_mask": legal,
                "action": action.astype(jnp.int32),
                "old_logp": old_logp.astype(jnp.float32),
                "old_value": old_value.astype(jnp.float32),
                "behavior_logits": behavior_logits.astype(jnp.float32),
                "reward_vec": reward_vec,
                "done": done,
                "terminated": raw_next.terminated,
                "truncated": raw_next.truncated,
                "hanchan_done": hanchan_done,
                "episode_terminal": hanchan_done,
                "kyoku_done": kyoku_done,
                "round_transition": round_transition & ~hanchan_done,
                "actor_seat": actor_seat,
                "actor_wind": actor_wind,
                "episode_id": episode_id,
                "terminal_final_scores": terminal_final_scores,
                "terminal_final_ranks": terminal_final_ranks,
                "terminal_order_points": terminal_order_points,
                "raw_score_before": raw_score_before,
                "raw_score_after": raw_score_after,
                "behavior_temperature": jnp.full((batch_size,), config.behavior_temperature, dtype=jnp.float32),
                "sampling_mode": jnp.full((batch_size,), 0 if config.mode == "sample" else 1, dtype=jnp.int32),
                "illegal": ~chosen_legal,
                "all_false_mask": all_false_mask,
                "action_filter_changed": action_filter_changed,
            }
            next_episode_id = episode_id + done.astype(jnp.int32)
            return (next_state, rng, next_episode_id), row

        (next_state, next_rng, next_episode_id), trajectory = jax.lax.scan(
            body,
            (state, rng, episode_id),
            None,
            length=rollout_len,
        )
        metrics = {
            "steps": jnp.asarray(batch_size * rollout_len, dtype=jnp.int32),
            "terminal_count": jnp.sum(trajectory["done"]).astype(jnp.int32),
            "illegal_count": jnp.sum(trajectory["illegal"]).astype(jnp.int32),
            "all_false_mask_count": jnp.sum(trajectory["all_false_mask"]).astype(jnp.int32),
            "action_filter_changed_count": jnp.sum(trajectory["action_filter_changed"]).astype(jnp.int32),
            "action_counts": jnp.bincount(
                trajectory["action"].reshape((-1,)),
                length=action_dim,
            ).astype(jnp.int32),
        }
        return (next_state, next_rng, next_episode_id), trajectory, metrics

    return jax.jit(chunk)
