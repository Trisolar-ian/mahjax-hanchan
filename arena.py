from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from mahjax_native.model import MortalJaxPolicy20M, PolicyConfig, greedy_masked_action, mask_logits
from mahjax_native.obs import build_observer
from mahjax_native.rollout import make_env, tree_where
from mahjax_native.train_bc import load_checkpoint


@dataclass(frozen=True)
class ArenaConfig:
    env_id: str = "red_mahjong"
    round_mode: str = "single"
    observe_type: str = "dict"
    mode: Literal["1v3"] = "1v3"
    num_games: int = 128
    batch_size: int = 128
    rollout_len: int = 128
    max_chunks: int = 20
    max_env_steps: int = 1_000_000
    seed: int = 0
    paired_seed_rotation: bool = True


def compute_ranks(scores):
    higher = scores[:, None, :] > scores[:, :, None]
    equal = scores[:, None, :] == scores[:, :, None]
    # Average tied places: four equal scores produce rank 2.5 for every seat,
    # not four separate first places.
    return 1.0 + jnp.sum(higher, axis=-1).astype(jnp.float32) + 0.5 * (
        jnp.sum(equal, axis=-1).astype(jnp.float32) - 1.0
    )


def compute_rank_order_points(scores, rank_points):
    order = jnp.argsort(-scores, axis=-1)
    batch_ix = jnp.arange(scores.shape[0])[:, None]
    return jnp.zeros_like(scores).at[batch_ix, order].set(rank_points)


def extract_scores(state):
    return state.round_state.score.astype(jnp.float32) * 100.0


def paired_seed_keys(rng, batch_size: int):
    if int(batch_size) % 4 != 0:
        raise ValueError("paired_seed_rotation requires batch_size to be divisible by 4")
    base = jax.random.split(rng, int(batch_size) // 4)
    return jnp.repeat(base, 4, axis=0)


def _random_policy_params(env_id: str, obs):
    model = MortalJaxPolicy20M(PolicyConfig(env_id=env_id, hidden_dim=64, num_layers=1))
    params = model.init(jax.random.PRNGKey(0), obs, train=False)["params"]
    return model, params


def load_policy(spec: str, env_id: str, obs):
    if spec == "random_init":
        return _random_policy_params(env_id, obs)
    return load_checkpoint(spec, obs, env_id=env_id)[:2]


def make_arena_chunk(env, model_a, params_a, model_b, params_b, config: ArenaConfig):
    observer = build_observer(env)
    observe_fn = jax.vmap(observer)
    batch_size = int(config.batch_size)
    rollout_len = int(config.rollout_len)
    policy_a_seat = jnp.arange(batch_size, dtype=jnp.int32) % 4
    batched_step = jax.vmap(env.step)
    batched_init = jax.vmap(env.init)

    def policy_actions(state, rng):
        obs = observe_fn(state)
        legal = state.legal_action_mask.astype(jnp.bool_)
        logits_a, _value_a = model_a.apply({"params": params_a}, obs, train=False)
        logits_b, _value_b = model_b.apply({"params": params_b}, obs, train=False)
        actor_is_a = state.current_player.astype(jnp.int32) == policy_a_seat
        logits = jnp.where(actor_is_a[:, None], logits_a, logits_b)
        action = greedy_masked_action(logits, legal)
        chosen_legal = jnp.take_along_axis(legal, action[:, None], axis=-1).squeeze(-1)
        return action, ~chosen_legal, legal.sum(axis=-1) == 0, actor_is_a

    def chunk(state, rng, active):
        def body(carry, _):
            state, rng, active = carry
            rng, policy_rng, step_rng, reset_rng = jax.random.split(rng, 4)
            action, illegal, all_false, actor_is_a = policy_actions(state, policy_rng)
            raw_next = batched_step(state, action, jax.random.split(step_rng, batch_size))
            terminal = raw_next.terminated | raw_next.truncated
            terminal_event = active & terminal
            final_scores = extract_scores(raw_next)
            final_ranks = compute_ranks(final_scores)
            final_order_points = compute_rank_order_points(
                final_scores,
                raw_next.round_state.order_points.astype(jnp.float32),
            )
            reset_keys = paired_seed_keys(reset_rng, batch_size) if config.paired_seed_rotation else jax.random.split(reset_rng, batch_size)
            reset_state = batched_init(reset_keys)
            next_state = tree_where(terminal, reset_state, raw_next)
            next_active = active & ~terminal_event
            is_riichi = action == 72
            is_call = (action >= 76) & (action <= 83)
            metrics = {
                "terminal": terminal_event,
                "illegal": illegal & active,
                "all_false": all_false & active,
                "scores": final_scores,
                "ranks": final_ranks,
                "order_points": final_order_points,
                "policy_a_seat": policy_a_seat,
                "riichi": is_riichi & active,
                "call": is_call & active,
                "actor_is_a": actor_is_a & active,
                "active": active,
            }
            return (next_state, rng, next_active), metrics

        return jax.lax.scan(body, (state, rng, active), None, length=rollout_len)

    return jax.jit(chunk)


def _summarize(metrics, *, config: ArenaConfig, elapsed_sec: float, completed_games: int, env_steps: int, run_status: str):
    terminal = np.asarray(jax.device_get(metrics["terminal"])).reshape((-1,))
    scores = np.asarray(jax.device_get(metrics["scores"])).reshape((-1, 4))
    ranks = np.asarray(jax.device_get(metrics["ranks"])).reshape((-1, 4))
    order_points = np.asarray(jax.device_get(metrics["order_points"])).reshape((-1, 4))
    policy_a_seat = np.asarray(jax.device_get(metrics["policy_a_seat"])).reshape((-1,))
    terminal_positions = np.flatnonzero(terminal)[: int(config.num_games)]
    terminal_mask = np.zeros_like(terminal, dtype=bool)
    terminal_mask[terminal_positions] = True
    terminal_scores = scores[terminal_mask]
    terminal_ranks = ranks[terminal_mask]
    terminal_order_points = order_points[terminal_mask]
    terminal_a_seat = policy_a_seat[terminal_mask]
    if terminal_scores.shape[0] == 0:
        a_ranks = np.asarray([], dtype=np.float32)
        a_scores = np.asarray([], dtype=np.float32)
        a_order_points = np.asarray([], dtype=np.float32)
        b_ranks_by_game = np.asarray([], dtype=np.float32).reshape((0, 3))
        b_scores_by_game = np.asarray([], dtype=np.float32).reshape((0, 3))
        b_order_points_by_game = np.asarray([], dtype=np.float32).reshape((0, 3))
    else:
        row_ix = np.arange(terminal_scores.shape[0])
        a_ranks = terminal_ranks[row_ix, terminal_a_seat].astype(jnp.float32)
        a_scores = terminal_scores[row_ix, terminal_a_seat]
        a_order_points = terminal_order_points[row_ix, terminal_a_seat]
    b_mask = np.ones_like(terminal_ranks, dtype=bool)
    if terminal_scores.shape[0] > 0:
        b_mask[np.arange(terminal_scores.shape[0]), terminal_a_seat] = False
        b_ranks_by_game = terminal_ranks[b_mask].astype(np.float32).reshape((terminal_scores.shape[0], 3))
        b_scores_by_game = terminal_scores[b_mask].astype(np.float32).reshape((terminal_scores.shape[0], 3))
        b_order_points_by_game = terminal_order_points[b_mask].astype(np.float32).reshape((terminal_scores.shape[0], 3))
    b_ranks = b_ranks_by_game.reshape((-1,)) if terminal_scores.shape[0] > 0 else np.asarray([])
    b_scores = b_scores_by_game.reshape((-1,)) if terminal_scores.shape[0] > 0 else np.asarray([])
    b_order_points = b_order_points_by_game.reshape((-1,)) if terminal_scores.shape[0] > 0 else np.asarray([])
    rank_delta = a_ranks - np.mean(b_ranks_by_game, axis=1) if a_ranks.size else np.asarray([])
    score_delta = (a_scores - np.mean(b_scores_by_game, axis=1)) if a_scores.size else np.asarray([])
    order_points_delta = (
        a_order_points - np.mean(b_order_points_by_game, axis=1) if a_order_points.size else np.asarray([])
    )
    rank_dist_a = _rank_distribution(a_ranks)
    rank_dist_b = _rank_distribution(b_ranks)
    seat_counts = {
        str(seat): int(np.sum(terminal_a_seat == seat))
        for seat in range(4)
    }
    fixed_seat_distribution = {str(seat): int(np.sum((np.arange(config.batch_size) % 4) == seat)) for seat in range(4)}
    total_decisions = int(metrics["illegal"].size)
    riichi = np.asarray(jax.device_get(metrics["riichi"]))
    call = np.asarray(jax.device_get(metrics["call"]))
    illegal = np.asarray(jax.device_get(metrics["illegal"]))
    all_false = np.asarray(jax.device_get(metrics["all_false"]))
    return {
        "env": config.env_id,
        "round_mode": config.round_mode,
        "mode": config.mode,
        "batch_size": config.batch_size,
        "rollout_len": config.rollout_len,
        "requested_num_games": config.num_games,
        "terminal_count": int(completed_games),
        "run_status": run_status,
        "arena_pairing": "one_vs_three",
        "paired_seed": int(config.seed),
        "paired_seed_rotation": bool(config.paired_seed_rotation),
        "paired_seed_groups": int(config.batch_size // 4) if config.paired_seed_rotation else None,
        "paired_seed_rotation_strict": bool(config.paired_seed_rotation and config.batch_size % 4 == 0 and config.num_games <= config.batch_size),
        "seat_rotation": "policy_a_seat = env_index % 4",
        "seat_rotation_complete": bool(all(seat_counts[str(seat)] > 0 for seat in range(4))),
        "order_points_available": bool(a_order_points.size),
        "learning_conclusion_allowed": bool(a_order_points.size),
        "policy_a_avg_rank": float(np.mean(a_ranks)) if a_ranks.size else None,
        "policy_a_avg_rank_stderr": _stderr(a_ranks),
        "policy_a_top_rate": _rank_rate(a_ranks, 1.0),
        "policy_a_last_rate": _rank_rate(a_ranks, 4.0),
        "policy_a_avg_score_delta": float(np.mean(a_scores - 25000.0)) if a_scores.size else None,
        "policy_a_avg_score_delta_stderr": _stderr(a_scores - 25000.0) if a_scores.size else None,
        "policy_a_avg_order_points": float(np.mean(a_order_points)) if a_order_points.size else None,
        "policy_a_avg_order_points_stderr": _stderr(a_order_points),
        "policy_a_rank_distribution": rank_dist_a,
        "policy_b_avg_rank": float(np.mean(b_ranks)) if b_ranks.size else None,
        "policy_b_avg_rank_stderr_naive": _stderr(b_ranks),
        "policy_b_top_rate": _rank_rate(b_ranks, 1.0),
        "policy_b_last_rate": _rank_rate(b_ranks, 4.0),
        "policy_b_avg_score_delta": float(np.mean(b_scores - 25000.0)) if b_scores.size else None,
        "policy_b_avg_score_delta_stderr_naive": _stderr(b_scores - 25000.0) if b_scores.size else None,
        "policy_b_avg_order_points": float(np.mean(b_order_points)) if b_order_points.size else None,
        "policy_b_avg_order_points_stderr_naive": _stderr(b_order_points),
        "policy_a_minus_policy_b_avg_rank_delta": float(np.mean(rank_delta)) if rank_delta.size else None,
        "policy_a_minus_policy_b_avg_rank_delta_stderr": _stderr(rank_delta),
        "policy_a_minus_policy_b_avg_rank_delta_bootstrap_stderr": _bootstrap_mean_stderr(rank_delta),
        "policy_a_minus_policy_b_avg_rank_delta_bootstrap_ci95": _bootstrap_mean_ci(rank_delta),
        "policy_a_minus_policy_b_avg_score_delta": float(np.mean(score_delta)) if score_delta.size else None,
        "policy_a_minus_policy_b_avg_score_delta_stderr": _stderr(score_delta),
        "policy_a_minus_policy_b_avg_score_delta_bootstrap_stderr": _bootstrap_mean_stderr(score_delta),
        "policy_a_minus_policy_b_avg_score_delta_bootstrap_ci95": _bootstrap_mean_ci(score_delta),
        "policy_a_minus_policy_b_avg_order_points_delta": (
            float(np.mean(order_points_delta)) if order_points_delta.size else None
        ),
        "policy_a_minus_policy_b_avg_order_points_delta_stderr": _stderr(order_points_delta),
        "policy_a_minus_policy_b_avg_order_points_delta_bootstrap_stderr": _bootstrap_mean_stderr(order_points_delta),
        "policy_a_minus_policy_b_avg_order_points_delta_bootstrap_ci95": _bootstrap_mean_ci(order_points_delta),
        "policy_b_rank_distribution": rank_dist_b,
        "seat_assignment_counts": seat_counts,
        "policy_a_seat_distribution": fixed_seat_distribution,
        "policy_a_per_seat": _per_seat_summary(terminal_a_seat, a_ranks, a_scores, a_order_points),
        "riichi_action_rate": float(np.mean(riichi)),
        "call_action_rate": float(np.mean(call)),
        "illegal_action_rate": float(np.mean(illegal)),
        "all_false_mask_count": int(np.sum(all_false)),
        "completed_kyoku_per_sec": completed_games / elapsed_sec if elapsed_sec > 0 and config.round_mode == "single" else None,
        "completed_hanchan_per_sec": completed_games / elapsed_sec if elapsed_sec > 0 and config.round_mode == "half" else None,
        "round_like_per_sec": completed_games / elapsed_sec if elapsed_sec > 0 and config.round_mode == "single" else None,
        "env_steps": env_steps,
        "decisions": total_decisions,
        "elapsed_sec": elapsed_sec,
    }


def _stderr(values: np.ndarray) -> float | None:
    values = np.asarray(values, dtype=np.float64)
    if values.size <= 1:
        return None
    return float(np.std(values, ddof=1) / np.sqrt(values.size))


def _rank_rate(ranks: np.ndarray, rank: float) -> float | None:
    ranks = np.asarray(ranks, dtype=np.float32)
    if ranks.size == 0:
        return None
    return float(np.mean(ranks == np.float32(rank)))


def _per_seat_summary(seats: np.ndarray, ranks: np.ndarray, scores: np.ndarray, order_points: np.ndarray) -> dict[str, dict]:
    payload = {}
    for seat in range(4):
        mask = np.asarray(seats) == seat
        seat_ranks = np.asarray(ranks)[mask]
        seat_scores = np.asarray(scores)[mask]
        seat_order_points = np.asarray(order_points)[mask]
        payload[str(seat)] = {
            "count": int(np.sum(mask)),
            "avg_rank": float(np.mean(seat_ranks)) if seat_ranks.size else None,
            "top_rate": _rank_rate(seat_ranks, 1.0),
            "last_rate": _rank_rate(seat_ranks, 4.0),
            "avg_raw_score_delta": float(np.mean(seat_scores - 25000.0)) if seat_scores.size else None,
            "avg_order_points": float(np.mean(seat_order_points)) if seat_order_points.size else None,
        }
    return payload


def _bootstrap_means(values: np.ndarray, *, seed: int = 0, samples: int = 1000) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return np.asarray([], dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(int(samples), values.size))
    return np.mean(values[indices], axis=1)


def _bootstrap_mean_stderr(values: np.ndarray) -> float | None:
    means = _bootstrap_means(values)
    if means.size <= 1:
        return None
    return float(np.std(means, ddof=1))


def _bootstrap_mean_ci(values: np.ndarray) -> list[float] | None:
    means = _bootstrap_means(values)
    if means.size == 0:
        return None
    low, high = np.percentile(means, [2.5, 97.5])
    return [float(low), float(high)]


def _rank_distribution(ranks: np.ndarray) -> dict[str, int]:
    if ranks.size == 0:
        return {}
    values, counts = np.unique(ranks.astype(np.float32), return_counts=True)
    return {f"{float(value):g}": int(count) for value, count in zip(values, counts)}


def run_arena(policy_a: str, policy_b: str, *, config: ArenaConfig, out_path: str | Path | None = None):
    if config.paired_seed_rotation and config.batch_size % 4 != 0:
        raise ValueError("paired_seed_rotation requires batch_size to be divisible by 4")
    env = make_env(config.env_id, config.round_mode, config.observe_type)
    rng = jax.random.PRNGKey(config.seed)
    rng, init_rng, policy_rng, chunk_rng = jax.random.split(rng, 4)
    del policy_rng
    init_keys = paired_seed_keys(init_rng, config.batch_size) if config.paired_seed_rotation else jax.random.split(init_rng, config.batch_size)
    state = jax.vmap(env.init)(init_keys)
    active = jnp.ones((config.batch_size,), dtype=jnp.bool_)
    obs = jax.vmap(build_observer(env))(state)
    model_a, params_a = load_policy(policy_a, config.env_id, obs)
    model_b, params_b = load_policy(policy_b, config.env_id, obs)
    chunk = make_arena_chunk(env, model_a, params_a, model_b, params_b, config)

    chunks = []
    completed = 0
    env_steps = 0
    start = time.perf_counter()
    run_status = "max_chunks"
    for _ in range(config.max_chunks):
        (state, chunk_rng, active), metrics = chunk(state, chunk_rng, active)
        jax.block_until_ready(metrics["terminal"])
        chunks.append(metrics)
        completed += int(jnp.sum(metrics["terminal"]))
        env_steps += config.batch_size * config.rollout_len
        if completed >= config.num_games:
            run_status = "ok"
            break
        if env_steps >= config.max_env_steps:
            run_status = "max_env_steps"
            break
    elapsed = time.perf_counter() - start
    merged = {
        key: jnp.concatenate([chunk_metrics[key] for chunk_metrics in chunks], axis=0)
        for key in chunks[0]
    }
    summary = _summarize(
        merged,
        config=config,
        elapsed_sec=elapsed,
        completed_games=min(completed, config.num_games),
        env_steps=env_steps,
        run_status=run_status,
    )
    summary["policy_a"] = policy_a
    summary["policy_b"] = policy_b
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
