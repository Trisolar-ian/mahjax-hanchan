from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp

from mahjax_native.action_spec import get_action_dim
from mahjax_native.obs import build_observer
from mahjax_native.rollout import count_terminal, tree_where


@dataclass(frozen=True)
class RLRolloutConfig:
    env_id: str = "red_mahjong"
    round_mode: str = "single"
    observe_type: str = "dict"
    batch_size: int = 1024
    rollout_len: int = 128
    mode: Literal["sample", "argmax"] = "sample"
    behavior_temperature: float = 0.5
    reward_score_scale: float = 100.0


def extract_scores_points(state):
    return state.round_state.score.astype(jnp.float32) * 100.0


def make_rl_rollout_chunk(env, model, config: RLRolloutConfig):
    """Create a rollout chunk for teacher-free PPO.

    The scan captures rewards and final scores from ``raw_next`` before the
    autoreset state is selected. This is the critical RL-0 boundary.
    """

    from mahjax_native.model import apply_policy

    observer = build_observer(env)
    observe_fn = jax.vmap(observer)
    batched_step = jax.vmap(env.step)
    batched_init = jax.vmap(env.init)
    batch_size = int(config.batch_size)
    rollout_len = int(config.rollout_len)
    action_dim = get_action_dim(config.env_id)
    reward_score_scale = jnp.asarray(config.reward_score_scale, dtype=jnp.float32)

    def chunk(params, state, rng, episode_id):
        episode_id = episode_id.astype(jnp.int32)

        def body(carry, _):
            state, rng, episode_id = carry
            rng, policy_rng, step_rng, reset_rng = jax.random.split(rng, 4)
            obs = observe_fn(state)
            legal = state.legal_action_mask.astype(jnp.bool_)
            actor_seat = state.current_player.astype(jnp.int32)
            actor_wind = jnp.take_along_axis(
                state.round_state.seat_wind.astype(jnp.int32),
                actor_seat[:, None],
                axis=-1,
            ).squeeze(-1)
            raw_score_before = extract_scores_points(state)
            action, old_logp, old_value, behavior_logits = apply_policy(
                model,
                params,
                obs,
                legal,
                policy_rng,
                mode=config.mode,
                temperature=config.behavior_temperature,
            )
            chosen_legal = jnp.take_along_axis(legal, action[:, None], axis=-1).squeeze(-1)
            all_false_mask = legal.sum(axis=-1) == 0
            raw_next = batched_step(state, action, jax.random.split(step_rng, batch_size))
            done = count_terminal(raw_next)
            reward_vec = raw_next.rewards.astype(jnp.float32) * reward_score_scale
            raw_score_after = extract_scores_points(raw_next)
            terminal_final_scores = jnp.where(done[:, None], raw_score_after, jnp.zeros_like(raw_score_after))
            reset_state = batched_init(jax.random.split(reset_rng, batch_size))
            next_state = tree_where(done, reset_state, raw_next)
            row = {
                "obs": obs,
                "legal_mask": legal,
                "action": action.astype(jnp.int32),
                "old_logp": old_logp.astype(jnp.float32),
                "old_value": old_value.astype(jnp.float32),
                "behavior_logits": behavior_logits.astype(jnp.float32),
                "reward_vec": reward_vec,
                "done": done,
                "actor_seat": actor_seat,
                "actor_wind": actor_wind,
                "episode_id": episode_id,
                "terminal_final_scores": terminal_final_scores,
                "raw_score_before": raw_score_before,
                "raw_score_after": raw_score_after,
                "illegal": ~chosen_legal,
                "all_false_mask": all_false_mask,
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
            "action_counts": jnp.bincount(
                trajectory["action"].reshape((-1,)),
                length=action_dim,
            ).astype(jnp.int32),
        }
        return (next_state, next_rng, next_episode_id), trajectory, metrics

    return jax.jit(chunk)
