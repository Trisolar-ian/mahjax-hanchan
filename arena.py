from __future__ import annotations

import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Literal

import jax
import jax.numpy as jnp
import numpy as np

from mahjax_native.action_spec import get_action_cls
from mahjax_native.model import MortalJaxPolicy20M, PolicyConfig, greedy_masked_action, mask_logits
from mahjax_native.obs import build_observer
from mahjax_native.rollout import make_env, next_round_style_report, normalize_next_round_style, tree_where
from mahjax_native.train_bc import load_checkpoint


@dataclass(frozen=True)
class ArenaConfig:
    env_id: str = "red_mahjong"
    round_mode: str = "single"
    observe_type: str = "dict"
    next_round_style: str = "auto"
    mode: Literal["1v3", "2v2_cross", "2v2_adjacent"] = "1v3"
    num_games: int = 128
    batch_size: int = 128
    rollout_len: int = 128
    max_chunks: int = 20
    max_env_steps: int = 1_000_000
    seed: int = 0
    paired_seed_rotation: bool = True
    policy_a_action_filter: Literal["none", "no_riichi", "no_kan", "no_riichi_kan"] = "none"
    policy_b_action_filter: Literal["none", "no_riichi", "no_kan", "no_riichi_kan"] = "none"
    summary_mode: Literal["diagnostic", "reduced"] = "diagnostic"
    refill_mode: Literal["none", "chunk", "scan"] = "none"
    policy_param_mode: Literal["closed", "dynamic"] = "closed"
    policy_row_pack_mode: Literal["none", "actor_static"] = "none"


@dataclass(frozen=True)
class LoadedArenaPolicy:
    kind: Literal["neural", "rule_based"]
    spec: str = ""
    model: Any | None = None
    params: Any | None = None
    rule_fn: Callable | None = None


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


def split_arena_seed_key(rng):
    _rng, init_rng, policy_rng, chunk_rng = jax.random.split(rng, 4)
    return init_rng, policy_rng, chunk_rng


def policy_a_seat_mask(batch_size: int, mode: str):
    return initial_lane_metadata(batch_size, mode)[0]


def initial_lane_metadata(batch_size: int, mode: str):
    return lane_metadata_for_game_ids(jnp.arange(int(batch_size), dtype=jnp.int32), mode)


def lane_metadata_for_game_ids(game_ids, mode: str):
    seat = jnp.asarray(game_ids, dtype=jnp.int32) % 4
    if mode == "1v3":
        mask = jnp.arange(4, dtype=jnp.int32)[None, :] == seat[:, None]
    elif mode == "2v2_cross":
        seats = jnp.arange(4, dtype=jnp.int32)[None, :]
        mask = (seats == seat[:, None]) | (seats == ((seat + 2) % 4)[:, None])
    elif mode == "2v2_adjacent":
        seats = jnp.arange(4, dtype=jnp.int32)[None, :]
        mask = (seats == seat[:, None]) | (seats == ((seat + 1) % 4)[:, None])
    else:
        raise ValueError(f"unsupported arena mode: {mode!r}")
    return mask, seat


def logical_game_seed_keys(base_key, game_ids, *, paired_seed_rotation: bool):
    game_ids = jnp.asarray(game_ids, dtype=jnp.int32)
    group_ids = jnp.where(bool(paired_seed_rotation), game_ids // 4, game_ids)
    primary_seats = game_ids % 4

    def key_for(group_id, primary_seat):
        game_key = jax.random.fold_in(base_key, group_id)
        seat_key = jax.random.fold_in(game_key, primary_seat)
        return seat_key

    return jax.vmap(key_for)(group_ids, primary_seats)


def logical_game_step_keys(base_key, game_ids, local_steps, *, paired_seed_rotation: bool):
    seat_keys = logical_game_seed_keys(base_key, game_ids, paired_seed_rotation=paired_seed_rotation)
    return jax.vmap(jax.random.fold_in)(seat_keys, jnp.asarray(local_steps, dtype=jnp.int32))


def arena_pairing_name(mode: str) -> str:
    if mode == "1v3":
        return "one_vs_three"
    if mode == "2v2_cross":
        return "two_vs_two_cross"
    if mode == "2v2_adjacent":
        return "two_vs_two_adjacent"
    raise ValueError(f"unsupported arena mode: {mode!r}")


def _seat_rotation_description(mode: str) -> str:
    if mode == "1v3":
        return "policy_a_seat = env_index % 4"
    if mode == "2v2_cross":
        return "policy_a_seats = {env_index % 4, (env_index + 2) % 4}"
    if mode == "2v2_adjacent":
        return "policy_a_seats = {env_index % 4, (env_index + 1) % 4}"
    raise ValueError(f"unsupported arena mode: {mode!r}")


def _random_policy_params(env_id: str, obs, *, seed: int = 0):
    model = MortalJaxPolicy20M(PolicyConfig(env_id=env_id, hidden_dim=64, num_layers=1))
    params = model.init(jax.random.PRNGKey(int(seed)), obs, train=False)["params"]
    return model, params


def load_policy(spec: str, env_id: str, obs):
    if spec == "random_init":
        model, params = _random_policy_params(env_id, obs)
        return LoadedArenaPolicy(kind="neural", spec=spec, model=model, params=params)
    if spec.startswith("random_init_seed_"):
        seed = int(spec.removeprefix("random_init_seed_"))
        model, params = _random_policy_params(env_id, obs, seed=seed)
        return LoadedArenaPolicy(kind="neural", spec=spec, model=model, params=params)
    if spec in {"rule_based", "mahjax_rule_based"}:
        if env_id == "red_mahjong":
            from mahjax.red_mahjong.players import rule_based_player
        elif env_id == "no_red_mahjong":
            from mahjax.no_red_mahjong.players import rule_based_player
        else:
            raise ValueError(f"unsupported rule-based env_id: {env_id!r}")
        return LoadedArenaPolicy(kind="rule_based", spec=spec, rule_fn=rule_based_player)
    model, params = load_checkpoint(spec, obs, env_id=env_id)[:2]
    return LoadedArenaPolicy(kind="neural", spec=spec, model=model, params=params)


def _action_filter_allowed_mask(
    action_filter: Literal["none", "no_riichi", "no_kan", "no_riichi_kan"],
    *,
    action_ids,
    action_cls,
    kan_action_mask,
):
    if action_filter == "none":
        return jnp.ones_like(action_ids, dtype=jnp.bool_)
    if action_filter == "no_riichi":
        return action_ids != int(action_cls.RIICHI)
    if action_filter == "no_kan":
        return ~kan_action_mask
    if action_filter == "no_riichi_kan":
        return (action_ids != int(action_cls.RIICHI)) & (~kan_action_mask)
    raise ValueError(f"unsupported action filter: {action_filter!r}")


def make_arena_chunk(env, policy_a: LoadedArenaPolicy, policy_b: LoadedArenaPolicy, config: ArenaConfig):
    from mahjax_native.half_context_obs import inject_runtime_context_obs

    observer = build_observer(env)
    observe_fn = jax.vmap(observer)
    batch_size = int(config.batch_size)
    rollout_len = int(config.rollout_len)
    summary_mode = config.summary_mode
    if config.policy_param_mode == "dynamic" and (policy_a.kind != "neural" or policy_b.kind != "neural"):
        raise ValueError("policy_param_mode='dynamic' requires neural policies")
    if config.refill_mode == "scan" and summary_mode != "reduced":
        raise ValueError("refill_mode='scan' currently requires summary_mode='reduced'")
    static_policy_a_mask, static_policy_a_primary_seat = initial_lane_metadata(batch_size, config.mode)
    action_cls = get_action_cls(config.env_id)
    action_ids = jnp.arange(int(action_cls.NUM_ACTION), dtype=jnp.int32)
    discard_count = 37 if config.env_id == "red_mahjong" else 34
    self_kan_action_mask = (action_ids >= int(discard_count)) & (
        action_ids < int(action_cls.TSUMOGIRI)
    )
    open_kan_action_mask = action_ids == int(action_cls.OPEN_KAN)
    kan_action_mask = self_kan_action_mask | open_kan_action_mask
    call_action_mask = (
        (action_ids == int(action_cls.PON))
        | (action_ids == int(action_cls.OPEN_KAN))
        | (action_ids == int(action_cls.CHI_L))
        | (action_ids == int(action_cls.CHI_M))
        | (action_ids == int(action_cls.CHI_R))
    )
    if hasattr(action_cls, "PON_RED"):
        call_action_mask = call_action_mask | (action_ids == int(action_cls.PON_RED))
    for attr in ["CHI_L_RED", "CHI_M_RED", "CHI_R_RED"]:
        if hasattr(action_cls, attr):
            call_action_mask = call_action_mask | (action_ids == int(getattr(action_cls, attr)))
    filter_allowed_a = _action_filter_allowed_mask(
        config.policy_a_action_filter,
        action_ids=action_ids,
        action_cls=action_cls,
        kan_action_mask=kan_action_mask,
    )
    filter_allowed_b = _action_filter_allowed_mask(
        config.policy_b_action_filter,
        action_ids=action_ids,
        action_cls=action_cls,
        kan_action_mask=kan_action_mask,
    )
    batched_step = jax.vmap(env.step)
    batched_init = jax.vmap(env.init)
    shared_neural_policy = (
        policy_a.kind == "neural"
        and policy_b.kind == "neural"
        and bool(policy_a.spec)
        and policy_a.spec == policy_b.spec
        and policy_a.model is not None
        and policy_b.model is not None
        and tuple(policy_a.model.config.context_feature_path_order)
        == tuple(policy_b.model.config.context_feature_path_order)
    )
    both_neural_policies = policy_a.kind == "neural" and policy_b.kind == "neural"
    same_context_feature_order = (
        both_neural_policies
        and policy_a.model is not None
        and policy_b.model is not None
        and tuple(policy_a.model.config.context_feature_path_order)
        == tuple(policy_b.model.config.context_feature_path_order)
    )
    actor_static_pack_policy = (
        config.policy_row_pack_mode == "actor_static"
        and both_neural_policies
        and not shared_neural_policy
        and config.mode == "1v3"
    )
    if actor_static_pack_policy:
        packed_actor_cap_a = max(1, batch_size // 2)
        packed_actor_cap_b = min(batch_size, max(1, (7 * batch_size + 7) // 8))
    else:
        packed_actor_cap_a = batch_size
        packed_actor_cap_b = batch_size
    model_apply_calls_per_step = 1 if shared_neural_policy else int(policy_a.kind == "neural") + int(policy_b.kind == "neural")
    full_model_apply_rows_per_step = (
        batch_size if shared_neural_policy else batch_size * (int(policy_a.kind == "neural") + int(policy_b.kind == "neural"))
    )

    def take_rows(tree, indices):
        return jax.tree_util.tree_map(lambda leaf: jnp.asarray(leaf)[indices], tree)

    def true_first_indices(mask, cap: int):
        count = jnp.sum(mask.astype(jnp.int32))
        order = jnp.argsort(~mask)
        indices = order[:cap]
        valid = jnp.arange(cap, dtype=jnp.int32) < count
        return indices, valid, count

    def scatter_vector(indices, valid, values, dtype):
        idx = jnp.where(valid, indices, batch_size)
        return jnp.zeros((batch_size,), dtype=dtype).at[idx].set(values.astype(dtype), mode="drop")

    def actions_from_logits(logits, legal, filter_allowed):
        filtered_legal = legal & filter_allowed[None, :]
        filter_has_legal = jnp.any(filtered_legal, axis=-1)
        effective_legal = jnp.where(filter_has_legal[:, None], filtered_legal, legal)
        unfiltered_action = greedy_masked_action(logits, legal)
        action = greedy_masked_action(logits, effective_legal)
        return action, unfiltered_action, filter_has_legal & (action != unfiltered_action)

    def policy_actions(state, rng, lane_policy_a_mask, params_a, params_b):
        legal = state.legal_action_mask.astype(jnp.bool_)
        actor_is_a = jnp.take_along_axis(
            lane_policy_a_mask,
            state.current_player.astype(jnp.int32)[:, None],
            axis=1,
        ).squeeze(-1)

        if shared_neural_policy:
            if policy_a.model is None or policy_a.params is None:
                raise ValueError("neural policy is missing model or params")
            base_obs = observe_fn(state)
            obs = inject_runtime_context_obs(
                base_obs,
                state,
                policy_a.model.config.context_feature_path_order,
            )
            logits, _value = policy_a.model.apply({"params": params_a}, obs, train=False)
            action_a, unfiltered_action_a, filter_changed_a = actions_from_logits(logits, legal, filter_allowed_a)
            if config.policy_a_action_filter == config.policy_b_action_filter:
                action_b = action_a
                unfiltered_action_b = unfiltered_action_a
                filter_changed_b = filter_changed_a
            else:
                action_b, unfiltered_action_b, filter_changed_b = actions_from_logits(logits, legal, filter_allowed_b)
            action = jnp.where(actor_is_a, action_a, action_b)
            unfiltered_action = jnp.where(actor_is_a, unfiltered_action_a, unfiltered_action_b)
            filter_changed_action = jnp.where(actor_is_a, filter_changed_a, filter_changed_b)
            chosen_legal = jnp.take_along_axis(legal, action[:, None], axis=-1).squeeze(-1)
            return (
                action,
                ~chosen_legal,
                legal.sum(axis=-1) == 0,
                actor_is_a,
                filter_changed_action,
                jnp.asarray(batch_size, dtype=jnp.int32),
                jnp.asarray(0, dtype=jnp.int32),
            )

        def select_neural_on_rows(policy: LoadedArenaPolicy, params, obs, legal_rows, filter_allowed):
            if policy.model is None or policy.params is None:
                raise ValueError("neural policy is missing model or params")
            logits, _value = policy.model.apply({"params": params}, obs, train=False)
            return actions_from_logits(logits, legal_rows, filter_allowed)

        def full_neural_or_rule_path():
            if both_neural_policies:
                base_obs = observe_fn(state)
                obs_a = inject_runtime_context_obs(
                    base_obs,
                    state,
                    policy_a.model.config.context_feature_path_order,
                )
                obs_b = (
                    obs_a
                    if same_context_feature_order
                    else inject_runtime_context_obs(
                        base_obs,
                        state,
                        policy_b.model.config.context_feature_path_order,
                    )
                )
                action_a, unfiltered_action_a, filter_changed_a = select_neural_on_rows(
                    policy_a,
                    params_a,
                    obs_a,
                    legal,
                    filter_allowed_a,
                )
                action_b, unfiltered_action_b, filter_changed_b = select_neural_on_rows(
                    policy_b,
                    params_b,
                    obs_b,
                    legal,
                    filter_allowed_b,
                )
                action = jnp.where(actor_is_a, action_a, action_b)
                unfiltered_action = jnp.where(actor_is_a, unfiltered_action_a, unfiltered_action_b)
                filter_changed_action = jnp.where(actor_is_a, filter_changed_a, filter_changed_b)
                chosen_legal = jnp.take_along_axis(legal, action[:, None], axis=-1).squeeze(-1)
                del unfiltered_action
                return (
                    action,
                    ~chosen_legal,
                    legal.sum(axis=-1) == 0,
                    actor_is_a,
                    filter_changed_action,
                    jnp.asarray(full_model_apply_rows_per_step, dtype=jnp.int32),
                    jnp.asarray(0, dtype=jnp.int32),
                )

            def select(policy: LoadedArenaPolicy, params, filter_allowed, policy_rng):
                if policy.kind == "rule_based":
                    if policy.rule_fn is None:
                        raise ValueError("rule_based policy is missing rule_fn")
                    rule_keys = jax.random.split(policy_rng, batch_size)
                    action = jax.vmap(policy.rule_fn)(state, rule_keys).astype(jnp.int32)
                    return action, action, jnp.zeros((batch_size,), dtype=jnp.bool_)
                if policy.model is None or policy.params is None:
                    raise ValueError("neural policy is missing model or params")
                base_obs = observe_fn(state)
                obs = inject_runtime_context_obs(
                    base_obs,
                    state,
                    policy.model.config.context_feature_path_order,
                )
                logits, _value = policy.model.apply({"params": params}, obs, train=False)
                return actions_from_logits(logits, legal, filter_allowed)

            rng_a, rng_b = jax.random.split(rng)
            action_a, unfiltered_action_a, filter_changed_a = select(policy_a, params_a, filter_allowed_a, rng_a)
            action_b, unfiltered_action_b, filter_changed_b = select(policy_b, params_b, filter_allowed_b, rng_b)
            action = jnp.where(actor_is_a, action_a, action_b)
            unfiltered_action = jnp.where(actor_is_a, unfiltered_action_a, unfiltered_action_b)
            filter_changed_action = jnp.where(actor_is_a, filter_changed_a, filter_changed_b)
            chosen_legal = jnp.take_along_axis(legal, action[:, None], axis=-1).squeeze(-1)
            return (
                action,
                ~chosen_legal,
                legal.sum(axis=-1) == 0,
                actor_is_a,
                filter_changed_action,
                jnp.asarray(full_model_apply_rows_per_step, dtype=jnp.int32),
                jnp.asarray(0, dtype=jnp.int32),
            )

        def actor_static_packed_path(a_indices, a_valid, b_indices, b_valid):
            base_obs = observe_fn(state)
            obs_a_full = inject_runtime_context_obs(
                base_obs,
                state,
                policy_a.model.config.context_feature_path_order,
            )
            obs_b_full = inject_runtime_context_obs(
                base_obs,
                state,
                policy_b.model.config.context_feature_path_order,
            ) if not same_context_feature_order else obs_a_full
            action_a_rows, unfiltered_a_rows, filter_changed_a_rows = select_neural_on_rows(
                policy_a,
                params_a,
                take_rows(obs_a_full, a_indices),
                legal[a_indices],
                filter_allowed_a,
            )
            action_b_rows, unfiltered_b_rows, filter_changed_b_rows = select_neural_on_rows(
                policy_b,
                params_b,
                take_rows(obs_b_full, b_indices),
                legal[b_indices],
                filter_allowed_b,
            )
            action_a = scatter_vector(a_indices, a_valid, action_a_rows, jnp.int32)
            action_b = scatter_vector(b_indices, b_valid, action_b_rows, jnp.int32)
            unfiltered_action_a = scatter_vector(a_indices, a_valid, unfiltered_a_rows, jnp.int32)
            unfiltered_action_b = scatter_vector(b_indices, b_valid, unfiltered_b_rows, jnp.int32)
            filter_changed_a = scatter_vector(a_indices, a_valid, filter_changed_a_rows, jnp.bool_)
            filter_changed_b = scatter_vector(b_indices, b_valid, filter_changed_b_rows, jnp.bool_)
            action = jnp.where(actor_is_a, action_a, action_b)
            unfiltered_action = jnp.where(actor_is_a, unfiltered_action_a, unfiltered_action_b)
            filter_changed_action = jnp.where(actor_is_a, filter_changed_a, filter_changed_b)
            chosen_legal = jnp.take_along_axis(legal, action[:, None], axis=-1).squeeze(-1)
            del unfiltered_action
            return (
                action,
                ~chosen_legal,
                legal.sum(axis=-1) == 0,
                actor_is_a,
                filter_changed_action,
                jnp.asarray(packed_actor_cap_a + packed_actor_cap_b, dtype=jnp.int32),
                jnp.asarray(0, dtype=jnp.int32),
            )

        if actor_static_pack_policy:
            a_indices, a_valid, a_count = true_first_indices(actor_is_a, packed_actor_cap_a)
            b_indices, b_valid, b_count = true_first_indices(~actor_is_a, packed_actor_cap_b)
            overflow = (a_count > packed_actor_cap_a) | (b_count > packed_actor_cap_b)
            return jax.lax.cond(
                overflow,
                lambda: full_neural_or_rule_path(),
                lambda: actor_static_packed_path(a_indices, a_valid, b_indices, b_valid),
            )
        return full_neural_or_rule_path()

    def step_once(
        state,
        rng,
        active,
        lane_policy_a_mask,
        lane_policy_a_primary_seat,
        lane_game_id,
        lane_local_step,
        next_game_index,
        refill_base_rng,
        params_a,
        params_b,
    ):
        rng, policy_rng, step_rng, reset_rng = jax.random.split(rng, 4)
        action, illegal, all_false, actor_is_a, filter_changed_action, model_apply_rows, row_pack_overflow = policy_actions(
            state,
            policy_rng,
            lane_policy_a_mask,
            params_a,
            params_b,
        )
        step_keys = (
            logical_game_step_keys(
                refill_base_rng,
                lane_game_id,
                lane_local_step,
                paired_seed_rotation=config.paired_seed_rotation,
            )
            if config.refill_mode == "scan"
            else jax.random.split(step_rng, batch_size)
        )
        raw_next = batched_step(state, action, step_keys)
        terminal = raw_next.terminated | raw_next.truncated
        terminal_event = active & terminal
        terminal_i = terminal_event.astype(jnp.int32)
        refill_order = jnp.cumsum(terminal_i) - 1
        refill_game_id = next_game_index + refill_order
        can_refill = (
            terminal_event
            & (config.refill_mode == "scan")
            & (refill_game_id < int(config.num_games))
        )
        final_scores = extract_scores(raw_next)
        final_ranks = compute_ranks(final_scores)
        final_order_points = compute_rank_order_points(
            final_scores,
            raw_next.round_state.order_points.astype(jnp.float32),
        )
        any_terminal = jnp.any(terminal)

        def reset_batch(reset_batch_rng):
            reset_keys = (
                logical_game_seed_keys(
                    refill_base_rng,
                    jnp.where(can_refill, refill_game_id, lane_game_id),
                    paired_seed_rotation=config.paired_seed_rotation,
                )
                if config.refill_mode == "scan"
                else (
                    paired_seed_keys(reset_batch_rng, batch_size)
                    if config.paired_seed_rotation
                    else jax.random.split(reset_batch_rng, batch_size)
                )
            )
            return batched_init(reset_keys)

        reset_state = jax.lax.cond(any_terminal, reset_batch, lambda _rng: raw_next, reset_rng)
        next_state = tree_where(terminal, reset_state, raw_next)
        next_active = (active & ~terminal_event) | can_refill
        refill_mask, refill_primary_seat = lane_metadata_for_game_ids(refill_game_id, config.mode)
        next_lane_policy_a_mask = jnp.where(can_refill[:, None], refill_mask, lane_policy_a_mask)
        next_lane_policy_a_primary_seat = jnp.where(can_refill, refill_primary_seat, lane_policy_a_primary_seat)
        next_lane_game_id = jnp.where(can_refill, refill_game_id, lane_game_id)
        next_lane_local_step = jnp.where(
            can_refill,
            jnp.asarray(0, dtype=jnp.int32),
            jnp.where(active & ~terminal_event, lane_local_step + jnp.asarray(1, dtype=jnp.int32), lane_local_step),
        )
        next_game_index = next_game_index + jnp.sum(can_refill.astype(jnp.int32))
        metrics = {
            "terminal": terminal_event,
            "truncated": raw_next.truncated & active,
            "illegal": illegal & active,
            "all_false": all_false & active,
            "action": action,
            "legal": state.legal_action_mask.astype(jnp.bool_),
            "scores": final_scores,
            "ranks": final_ranks,
            "order_points": final_order_points,
            "policy_a_seat": lane_policy_a_primary_seat,
            "policy_a_mask": lane_policy_a_mask,
            "actor_is_a": actor_is_a & active,
            "action_filter_changed": filter_changed_action & active,
            "active": active,
            "batched_init_call": any_terminal.astype(jnp.int32),
            "batched_init_rows": any_terminal.astype(jnp.int32) * batch_size,
            "scan_refill_count": jnp.sum(can_refill.astype(jnp.int32)),
            "next_game_index": next_game_index,
            "model_apply_calls": jnp.asarray(model_apply_calls_per_step, dtype=jnp.int32),
            "model_apply_rows": model_apply_rows,
            "policy_row_pack_overflow": row_pack_overflow,
        }
        return (
            next_state,
            rng,
            next_active,
            next_lane_policy_a_mask,
            next_lane_policy_a_primary_seat,
            next_lane_game_id,
            next_lane_local_step,
            next_game_index,
            metrics,
        )

    if summary_mode == "reduced":
        target_num_games = int(config.num_games)

        def update_reduced_acc(acc, metrics):
            terminal_event = metrics["terminal"].astype(jnp.bool_)
            terminal_i = terminal_event.astype(jnp.int32)
            within_step_order = jnp.cumsum(terminal_i) - 1
            write_ix = acc["count"] + within_step_order
            include = terminal_event & (write_ix < target_num_games)
            safe_ix = jnp.where(include, write_ix, 0)
            include_i = include.astype(jnp.int32)
            include_f = include.astype(jnp.float32)
            active = metrics["active"]
            actor_is_a = metrics["actor_is_a"]
            action_filter_changed = metrics["action_filter_changed"]
            return {
                "count": acc["count"] + jnp.sum(include_i),
                "terminal_seen_count": acc["terminal_seen_count"] + jnp.sum(terminal_i),
                "scores": acc["scores"].at[safe_ix].add(metrics["scores"] * include_f[:, None]),
                "ranks": acc["ranks"].at[safe_ix].add(metrics["ranks"] * include_f[:, None]),
                "order_points": acc["order_points"].at[safe_ix].add(metrics["order_points"] * include_f[:, None]),
                "policy_a_mask": acc["policy_a_mask"].at[safe_ix].add(
                    metrics["policy_a_mask"].astype(jnp.int32) * include_i[:, None]
                ),
                "policy_a_seat": acc["policy_a_seat"].at[safe_ix].add(
                    metrics["policy_a_seat"] * include_i
                ),
                "truncated_count": acc["truncated_count"] + jnp.sum(metrics["truncated"].astype(jnp.int32)),
                "illegal_count": acc["illegal_count"] + jnp.sum(metrics["illegal"].astype(jnp.int32)),
                "all_false_count": acc["all_false_count"] + jnp.sum(metrics["all_false"].astype(jnp.int32)),
                "active_env_step_rows": acc["active_env_step_rows"] + jnp.sum(active.astype(jnp.int32)),
                "action_filter_changed_count": acc["action_filter_changed_count"]
                + jnp.sum(action_filter_changed.astype(jnp.int32)),
                "policy_a_action_filter_changed_count": acc["policy_a_action_filter_changed_count"]
                + jnp.sum((action_filter_changed & actor_is_a).astype(jnp.int32)),
                "policy_b_action_filter_changed_count": acc["policy_b_action_filter_changed_count"]
                + jnp.sum((action_filter_changed & (~actor_is_a)).astype(jnp.int32)),
                "batched_init_call": acc["batched_init_call"] + metrics["batched_init_call"],
                "batched_init_rows": acc["batched_init_rows"] + metrics["batched_init_rows"],
                "scan_refill_count": acc["scan_refill_count"] + metrics["scan_refill_count"],
                "model_apply_calls": acc["model_apply_calls"] + metrics["model_apply_calls"],
                "model_apply_rows": acc["model_apply_rows"] + metrics["model_apply_rows"],
                "policy_row_pack_overflow": acc["policy_row_pack_overflow"]
                + metrics["policy_row_pack_overflow"],
            }

        def chunk_reduced(
            state,
            rng,
            active,
            reduced_acc,
            lane_policy_a_mask,
            lane_policy_a_primary_seat,
            lane_game_id,
            lane_local_step,
            next_game_index,
            refill_base_rng,
            params_a,
            params_b,
        ):
            def body(carry, _):
                (
                    state,
                    rng,
                    active,
                    acc,
                    lane_policy_a_mask,
                    lane_policy_a_primary_seat,
                    lane_game_id,
                    lane_local_step,
                    next_game_index,
                ) = carry
                (
                    next_state,
                    next_rng,
                    next_active,
                    next_lane_policy_a_mask,
                    next_lane_policy_a_primary_seat,
                    next_lane_game_id,
                    next_lane_local_step,
                    next_game_index,
                    metrics,
                ) = step_once(
                    state,
                    rng,
                    active,
                    lane_policy_a_mask,
                    lane_policy_a_primary_seat,
                    lane_game_id,
                    lane_local_step,
                    next_game_index,
                    refill_base_rng,
                    params_a,
                    params_b,
                )
                next_acc = update_reduced_acc(acc, metrics)
                return (
                    next_state,
                    next_rng,
                    next_active,
                    next_acc,
                    next_lane_policy_a_mask,
                    next_lane_policy_a_primary_seat,
                    next_lane_game_id,
                    next_lane_local_step,
                    next_game_index,
                ), None

            (
                state,
                rng,
                active,
                reduced_acc,
                lane_policy_a_mask,
                lane_policy_a_primary_seat,
                lane_game_id,
                lane_local_step,
                next_game_index,
            ), _unused = jax.lax.scan(
                body,
                (
                    state,
                    rng,
                    active,
                    reduced_acc,
                    lane_policy_a_mask,
                    lane_policy_a_primary_seat,
                    lane_game_id,
                    lane_local_step,
                    next_game_index,
                ),
                None,
                length=rollout_len,
            )
            return (
                state,
                rng,
                active,
                reduced_acc,
                lane_policy_a_mask,
                lane_policy_a_primary_seat,
                lane_game_id,
                lane_local_step,
                next_game_index,
            ), reduced_acc

        if config.policy_param_mode == "dynamic":
            return jax.jit(chunk_reduced)

        def chunk_reduced_closed(
            state,
            rng,
            active,
            reduced_acc,
            lane_policy_a_mask=static_policy_a_mask,
            lane_policy_a_primary_seat=static_policy_a_primary_seat,
            lane_game_id=jnp.arange(batch_size, dtype=jnp.int32),
            lane_local_step=jnp.zeros((batch_size,), dtype=jnp.int32),
            next_game_index=jnp.asarray(batch_size, dtype=jnp.int32),
            refill_base_rng=jax.random.PRNGKey(0),
        ):
            return chunk_reduced(
                state,
                rng,
                active,
                reduced_acc,
                lane_policy_a_mask,
                lane_policy_a_primary_seat,
                lane_game_id,
                lane_local_step,
                next_game_index,
                refill_base_rng,
                policy_a.params,
                policy_b.params,
            )

        return jax.jit(chunk_reduced_closed)

    def chunk_dynamic(
        state,
        rng,
        active,
        lane_policy_a_mask,
        lane_policy_a_primary_seat,
        params_a,
        params_b,
    ):
        def body(carry, _):
            state, rng, active = carry
            (
                next_state,
                rng,
                next_active,
                _lane_policy_a_mask,
                _lane_policy_a_primary_seat,
                _lane_game_id,
                _lane_local_step,
                _next_game_index,
                metrics,
            ) = step_once(
                state,
                rng,
                active,
                lane_policy_a_mask,
                lane_policy_a_primary_seat,
                jnp.arange(batch_size, dtype=jnp.int32),
                jnp.zeros((batch_size,), dtype=jnp.int32),
                jnp.asarray(batch_size, dtype=jnp.int32),
                jax.random.PRNGKey(0),
                params_a,
                params_b,
            )
            legal = metrics.pop("legal")
            action = metrics.pop("action")
            action_ix = action[:, None]
            is_riichi = action == int(action_cls.RIICHI)
            is_call = jnp.take_along_axis(call_action_mask[None, :], action_ix, axis=-1).squeeze(-1)
            is_kan = jnp.take_along_axis(kan_action_mask[None, :], action_ix, axis=-1).squeeze(-1)
            is_self_kan = jnp.take_along_axis(self_kan_action_mask[None, :], action_ix, axis=-1).squeeze(-1)
            is_open_kan = action == int(action_cls.OPEN_KAN)
            riichi_legal = legal[:, int(action_cls.RIICHI)]
            call_legal = jnp.any(legal & call_action_mask[None, :], axis=-1)
            kan_legal = jnp.any(legal & kan_action_mask[None, :], axis=-1)
            self_kan_legal = jnp.any(legal & self_kan_action_mask[None, :], axis=-1)
            open_kan_legal = legal[:, int(action_cls.OPEN_KAN)]
            metrics.update(
                {
                    "riichi": is_riichi & active,
                    "call": is_call & active,
                    "kan": is_kan & active,
                    "self_kan": is_self_kan & active,
                    "open_kan": is_open_kan & active,
                    "riichi_legal": riichi_legal & active,
                    "call_legal": call_legal & active,
                    "kan_legal": kan_legal & active,
                    "self_kan_legal": self_kan_legal & active,
                    "open_kan_legal": open_kan_legal & active,
                    "current_player": state.current_player,
                }
            )
            return (next_state, rng, next_active), metrics

        (state, rng, active), metrics = jax.lax.scan(
            body,
            (state, rng, active),
            None,
            length=rollout_len,
        )
        return (state, rng, active), metrics

    if config.policy_param_mode == "dynamic":
        return jax.jit(chunk_dynamic)

    def chunk_closed(
        state,
        rng,
        active,
        lane_policy_a_mask=static_policy_a_mask,
        lane_policy_a_primary_seat=static_policy_a_primary_seat,
    ):
        return chunk_dynamic(
            state,
            rng,
            active,
            lane_policy_a_mask,
            lane_policy_a_primary_seat,
            policy_a.params,
            policy_b.params,
        )

    return jax.jit(chunk_closed)


def make_arena_eval_fn(env, policy_a: LoadedArenaPolicy, policy_b: LoadedArenaPolicy, config: ArenaConfig):
    if config.summary_mode != "reduced":
        raise ValueError("make_arena_eval_fn currently supports summary_mode='reduced' only")
    if policy_a.kind != "neural" or policy_b.kind != "neural":
        raise ValueError("make_arena_eval_fn currently requires neural policies")
    eval_config = replace(config, policy_param_mode="dynamic")
    chunk = make_arena_chunk(env, policy_a, policy_b, eval_config)
    batched_init = jax.vmap(env.init)
    batch_size = int(config.batch_size)
    rollout_len = int(config.rollout_len)
    max_chunks = int(config.max_chunks)
    max_env_steps = int(config.max_env_steps)
    target_games = int(config.num_games)
    initial_policy_a_mask, initial_policy_a_primary_seat = initial_lane_metadata(batch_size, config.mode)
    initial_game_ids = jnp.arange(batch_size, dtype=jnp.int32)

    def eval_fn(rng, params_a, params_b):
        init_rng, policy_rng, chunk_rng = split_arena_seed_key(rng)
        del policy_rng
        init_keys = (
            logical_game_seed_keys(
                init_rng,
                initial_game_ids,
                paired_seed_rotation=config.paired_seed_rotation,
            )
            if config.refill_mode == "scan"
            else (
                paired_seed_keys(init_rng, batch_size)
                if config.paired_seed_rotation
                else jax.random.split(init_rng, batch_size)
            )
        )
        state = batched_init(init_keys)
        active = jnp.ones((batch_size,), dtype=jnp.bool_)
        acc = _empty_reduced_acc(config)
        lane_game_id = initial_game_ids
        lane_local_step = jnp.zeros((batch_size,), dtype=jnp.int32)
        next_game_index = jnp.asarray(batch_size, dtype=jnp.int32)

        def cond(carry):
            (
                _state,
                _active,
                _chunk_rng,
                acc,
                _lane_policy_a_mask,
                _lane_policy_a_primary_seat,
                _lane_game_id,
                _lane_local_step,
                _next_game_index,
                chunk_ix,
                env_steps,
            ) = carry
            return (
                (chunk_ix < max_chunks)
                & (env_steps < max_env_steps)
                & (acc["terminal_seen_count"] < target_games)
            )

        def body(carry):
            (
                state,
                active,
                chunk_rng,
                acc,
                lane_policy_a_mask,
                lane_policy_a_primary_seat,
                lane_game_id,
                lane_local_step,
                next_game_index,
                chunk_ix,
                env_steps,
            ) = carry
            (
                state,
                chunk_rng,
                active,
                acc,
                lane_policy_a_mask,
                lane_policy_a_primary_seat,
                lane_game_id,
                lane_local_step,
                next_game_index,
            ), _metrics = chunk(
                state,
                chunk_rng,
                active,
                acc,
                lane_policy_a_mask,
                lane_policy_a_primary_seat,
                lane_game_id,
                lane_local_step,
                next_game_index,
                init_rng,
                params_a,
                params_b,
            )
            return (
                state,
                active,
                chunk_rng,
                acc,
                lane_policy_a_mask,
                lane_policy_a_primary_seat,
                lane_game_id,
                lane_local_step,
                next_game_index,
                chunk_ix + jnp.asarray(1, dtype=jnp.int32),
                env_steps + jnp.asarray(batch_size * rollout_len, dtype=jnp.int32),
            )

        (
            state,
            active,
            chunk_rng,
            acc,
            final_lane_policy_a_mask,
            final_lane_policy_a_primary_seat,
            lane_game_id,
            lane_local_step,
            next_game_index,
            chunk_ix,
            env_steps,
        ) = jax.lax.while_loop(
            cond,
            body,
            (
                state,
                active,
                chunk_rng,
                acc,
                initial_policy_a_mask,
                initial_policy_a_primary_seat,
                lane_game_id,
                lane_local_step,
                next_game_index,
                jnp.asarray(0, dtype=jnp.int32),
                jnp.asarray(0, dtype=jnp.int32),
            ),
        )
        del state, active, chunk_rng, final_lane_policy_a_mask, final_lane_policy_a_primary_seat, lane_game_id, lane_local_step
        return {
            "metrics": acc,
            "chunks_run": chunk_ix,
            "env_steps": env_steps,
            "terminal_seen_count": acc["terminal_seen_count"],
            "next_game_index": next_game_index,
        }

    return jax.jit(eval_fn)


def _summarize(metrics, *, config: ArenaConfig, elapsed_sec: float, completed_games: int, env_steps: int, run_status: str):
    if config.summary_mode == "reduced":
        return _summarize_reduced(
            metrics,
            config=config,
            elapsed_sec=elapsed_sec,
            completed_games=completed_games,
            env_steps=env_steps,
            run_status=run_status,
        )
    terminal = np.asarray(jax.device_get(metrics["terminal"])).reshape((-1,))
    scores = np.asarray(jax.device_get(metrics["scores"])).reshape((-1, 4))
    ranks = np.asarray(jax.device_get(metrics["ranks"])).reshape((-1, 4))
    order_points = np.asarray(jax.device_get(metrics["order_points"])).reshape((-1, 4))
    policy_a_seat = np.asarray(jax.device_get(metrics["policy_a_seat"])).reshape((-1,))
    policy_a_mask = np.asarray(jax.device_get(metrics["policy_a_mask"])).reshape((-1, 4)).astype(bool)
    terminal_positions = np.flatnonzero(terminal)[: int(config.num_games)]
    terminal_mask = np.zeros_like(terminal, dtype=bool)
    terminal_mask[terminal_positions] = True
    terminal_scores = scores[terminal_mask]
    terminal_ranks = ranks[terminal_mask]
    terminal_order_points = order_points[terminal_mask]
    terminal_a_seat = policy_a_seat[terminal_mask]
    terminal_a_mask = policy_a_mask[terminal_mask]
    if terminal_scores.shape[0] == 0:
        a_ranks = np.asarray([], dtype=np.float32)
        a_scores = np.asarray([], dtype=np.float32)
        a_order_points = np.asarray([], dtype=np.float32)
        b_ranks = np.asarray([], dtype=np.float32)
        b_scores = np.asarray([], dtype=np.float32)
        b_order_points = np.asarray([], dtype=np.float32)
        rank_delta = np.asarray([], dtype=np.float32)
        score_delta = np.asarray([], dtype=np.float32)
        order_points_delta = np.asarray([], dtype=np.float32)
    else:
        b_mask = ~terminal_a_mask
        a_counts = np.sum(terminal_a_mask, axis=1).astype(np.float32)
        b_counts = np.sum(b_mask, axis=1).astype(np.float32)
        a_ranks = terminal_ranks[terminal_a_mask].astype(np.float32)
        a_scores = terminal_scores[terminal_a_mask].astype(np.float32)
        a_order_points = terminal_order_points[terminal_a_mask].astype(np.float32)
        b_ranks = terminal_ranks[b_mask].astype(np.float32)
        b_scores = terminal_scores[b_mask].astype(np.float32)
        b_order_points = terminal_order_points[b_mask].astype(np.float32)
        a_rank_mean = np.sum(np.where(terminal_a_mask, terminal_ranks, 0.0), axis=1) / a_counts
        b_rank_mean = np.sum(np.where(b_mask, terminal_ranks, 0.0), axis=1) / b_counts
        a_score_mean = np.sum(np.where(terminal_a_mask, terminal_scores, 0.0), axis=1) / a_counts
        b_score_mean = np.sum(np.where(b_mask, terminal_scores, 0.0), axis=1) / b_counts
        a_order_points_mean = np.sum(np.where(terminal_a_mask, terminal_order_points, 0.0), axis=1) / a_counts
        b_order_points_mean = np.sum(np.where(b_mask, terminal_order_points, 0.0), axis=1) / b_counts
        rank_delta = a_rank_mean - b_rank_mean
        score_delta = a_score_mean - b_score_mean
        order_points_delta = a_order_points_mean - b_order_points_mean
    rank_dist_a = _rank_distribution(a_ranks)
    rank_dist_b = _rank_distribution(b_ranks)
    seat_counts = {
        str(seat): int(np.sum(terminal_a_mask[:, seat])) if terminal_a_mask.size else 0
        for seat in range(4)
    }
    fixed_mask = np.asarray(jax.device_get(policy_a_seat_mask(config.batch_size, config.mode)), dtype=bool)
    fixed_seat_distribution = {str(seat): int(np.sum(fixed_mask[:, seat])) for seat in range(4)}
    policy_a_seat_distribution = seat_counts if config.refill_mode == "scan" else fixed_seat_distribution
    total_decisions = int(metrics["illegal"].size)
    riichi = np.asarray(jax.device_get(metrics["riichi"]))
    call = np.asarray(jax.device_get(metrics["call"]))
    kan = np.asarray(jax.device_get(metrics["kan"]))
    self_kan = np.asarray(jax.device_get(metrics["self_kan"]))
    open_kan = np.asarray(jax.device_get(metrics["open_kan"]))
    riichi_legal = np.asarray(jax.device_get(metrics["riichi_legal"]))
    call_legal = np.asarray(jax.device_get(metrics["call_legal"]))
    kan_legal = np.asarray(jax.device_get(metrics["kan_legal"]))
    self_kan_legal = np.asarray(jax.device_get(metrics["self_kan_legal"]))
    open_kan_legal = np.asarray(jax.device_get(metrics["open_kan_legal"]))
    actor_is_a = np.asarray(jax.device_get(metrics["actor_is_a"]))
    action_filter_changed = np.asarray(jax.device_get(metrics["action_filter_changed"]))
    current_player = np.asarray(jax.device_get(metrics["current_player"]))
    active_decision = np.asarray(jax.device_get(metrics["active"]), dtype=bool)
    active_env_step_rows = int(np.sum(active_decision))
    inactive_or_padded_rows = int(total_decisions - active_env_step_rows)
    padded_over_active = _rate(inactive_or_padded_rows, active_env_step_rows)
    illegal = np.asarray(jax.device_get(metrics["illegal"]))
    all_false = np.asarray(jax.device_get(metrics["all_false"]))
    truncated = np.asarray(jax.device_get(metrics["truncated"]))
    batched_init_calls = int(np.sum(np.asarray(jax.device_get(metrics.get("batched_init_call", 0)))))
    batched_init_rows = int(np.sum(np.asarray(jax.device_get(metrics.get("batched_init_rows", 0)))))
    scan_refill_count = int(np.sum(np.asarray(jax.device_get(metrics.get("scan_refill_count", 0)))))
    model_apply_calls = int(np.sum(np.asarray(jax.device_get(metrics.get("model_apply_calls", 0)))))
    model_apply_rows = int(np.sum(np.asarray(jax.device_get(metrics.get("model_apply_rows", 0)))))
    policy_row_pack_overflow = int(np.sum(np.asarray(jax.device_get(metrics.get("policy_row_pack_overflow", 0)))))
    truncated_count = int(np.sum(truncated))
    terminal_count = int(completed_games)
    paired_seed_rotation_strict = bool(
        config.paired_seed_rotation
        and config.batch_size % 4 == 0
        and (
            (config.refill_mode == "scan" and config.num_games % 4 == 0)
            or (config.refill_mode != "scan" and config.num_games <= config.batch_size)
        )
    )
    strict_gate = {
        "terminal_count_equals_requested": terminal_count == int(config.num_games),
        "truncated_count_zero": truncated_count == 0,
        "forced_reset_count_zero": True,
        "illegal_action_rate_zero": int(np.sum(illegal)) == 0,
        "all_false_mask_count_zero": int(np.sum(all_false)) == 0,
        "paired_seed_rotation_strict": paired_seed_rotation_strict,
        "seat_rotation_complete": bool(all(seat_counts[str(seat)] > 0 for seat in range(4))),
        "order_points_available": bool(a_order_points.size),
    }
    return {
        "env": config.env_id,
        "env_id": config.env_id,
        "round_mode": config.round_mode,
        "observe_type": config.observe_type,
        **next_round_style_report(config.next_round_style),
        "mode": config.mode,
        "batch_size": config.batch_size,
        "rollout_len": config.rollout_len,
        "requested_num_games": config.num_games,
        "terminal_count": terminal_count,
        "truncated_count": truncated_count,
        "forced_reset_count": 0,
        "run_status": run_status,
        "arena_pairing": arena_pairing_name(config.mode),
        "paired_seed": int(config.seed),
        "paired_seed_rotation": bool(config.paired_seed_rotation),
        "paired_seed_groups": (
            int((config.num_games if config.refill_mode == "scan" else config.batch_size) // 4)
            if config.paired_seed_rotation
            else None
        ),
        "paired_seed_mode": (
            "logical_grouped_refill" if config.refill_mode == "scan" else "paired_synchronous_fixed_batch"
        ),
        "paired_synchronous": config.refill_mode != "scan",
        "policy_a_action_filter": config.policy_a_action_filter,
        "policy_b_action_filter": config.policy_b_action_filter,
        "summary_mode": "diagnostic",
        "action_filter_changed_count": int(np.sum(action_filter_changed & active_decision)),
        "action_filter_changed_rate": _rate(int(np.sum(action_filter_changed & active_decision)), int(np.sum(active_decision))),
        "policy_a_action_filter_changed_count": int(np.sum(action_filter_changed & active_decision & actor_is_a)),
        "policy_b_action_filter_changed_count": int(np.sum(action_filter_changed & active_decision & (~actor_is_a))),
        "paired_seed_rotation_strict": paired_seed_rotation_strict,
        "seat_rotation": _seat_rotation_description(config.mode),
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
        "policy_a_seat_distribution": policy_a_seat_distribution,
        "policy_a_per_seat": _policy_per_seat_summary(
            terminal_a_mask,
            terminal_ranks,
            terminal_scores,
            terminal_order_points,
        ),
        "policy_b_per_seat": _policy_per_seat_summary(
            ~terminal_a_mask if terminal_a_mask.size else terminal_a_mask,
            terminal_ranks,
            terminal_scores,
            terminal_order_points,
        ),
        "primary_policy_a_seat_breakdown": _primary_policy_a_seat_breakdown(
            terminal_a_seat,
            terminal_a_mask,
            terminal_ranks,
            terminal_scores,
            terminal_order_points,
        ),
        "riichi_action_rate": float(np.mean(riichi)),
        "call_action_rate": float(np.mean(call)),
        "kan_action_rate": float(np.mean(kan)),
        "self_kan_action_rate": float(np.mean(self_kan)),
        "open_kan_action_rate": float(np.mean(open_kan)),
        "riichi_action_rate_padded_denominator": float(np.mean(riichi)),
        "call_action_rate_padded_denominator": float(np.mean(call)),
        "kan_action_rate_padded_denominator": float(np.mean(kan)),
        "self_kan_action_rate_padded_denominator": float(np.mean(self_kan)),
        "open_kan_action_rate_padded_denominator": float(np.mean(open_kan)),
        "action_family_decision_rates": _decision_family_summary(
            {
                "riichi": riichi,
                "call": call,
                "kan": kan,
                "self_kan": self_kan,
                "open_kan": open_kan,
            },
            {
                "riichi": riichi_legal,
                "call": call_legal,
                "kan": kan_legal,
                "self_kan": self_kan_legal,
                "open_kan": open_kan_legal,
            },
            actor_is_a=actor_is_a,
            current_player=current_player,
            active=active_decision,
        ),
        "illegal_action_rate": float(np.mean(illegal)),
        "all_false_mask_count": int(np.sum(all_false)),
        "strict_gate": strict_gate,
        "strict_gate_pass": bool(all(strict_gate.values())),
        "completed_kyoku_per_sec": completed_games / elapsed_sec if elapsed_sec > 0 and config.round_mode == "single" else None,
        "completed_hanchan_per_sec": completed_games / elapsed_sec if elapsed_sec > 0 and config.round_mode == "half" else None,
        "round_like_per_sec": completed_games / elapsed_sec if elapsed_sec > 0 and config.round_mode == "single" else None,
        "env_steps": env_steps,
        "decisions": total_decisions,
        "padded_env_step_rows": total_decisions,
        "active_env_step_rows": active_env_step_rows,
        "active_decisions": active_env_step_rows,
        "inactive_or_padded_rows": inactive_or_padded_rows,
        "padded_over_active": padded_over_active,
        "batched_init_calls_estimate": batched_init_calls,
        "batched_init_row_estimate": batched_init_rows,
        "scan_refill_count": scan_refill_count,
        "model_apply_calls_estimate": model_apply_calls,
        "model_apply_row_estimate": model_apply_rows,
        "policy_row_pack_mode": config.policy_row_pack_mode,
        "policy_row_pack_overflow_count": policy_row_pack_overflow,
        "elapsed_sec": elapsed_sec,
    }


def _summarize_reduced(metrics, *, config: ArenaConfig, elapsed_sec: float, completed_games: int, env_steps: int, run_status: str):
    included_count = int(jax.device_get(metrics["count"]))
    terminal_scores = np.asarray(jax.device_get(metrics["scores"]))[:included_count].reshape((-1, 4))
    terminal_ranks = np.asarray(jax.device_get(metrics["ranks"]))[:included_count].reshape((-1, 4))
    terminal_order_points = np.asarray(jax.device_get(metrics["order_points"]))[:included_count].reshape((-1, 4))
    terminal_a_seat = np.asarray(jax.device_get(metrics["policy_a_seat"]))[:included_count].reshape((-1,))
    terminal_a_mask = (
        np.asarray(jax.device_get(metrics["policy_a_mask"]))[:included_count].reshape((-1, 4)).astype(bool)
    )
    if terminal_scores.shape[0] == 0:
        a_ranks = np.asarray([], dtype=np.float32)
        a_scores = np.asarray([], dtype=np.float32)
        a_order_points = np.asarray([], dtype=np.float32)
        b_ranks = np.asarray([], dtype=np.float32)
        b_scores = np.asarray([], dtype=np.float32)
        b_order_points = np.asarray([], dtype=np.float32)
        rank_delta = np.asarray([], dtype=np.float32)
        score_delta = np.asarray([], dtype=np.float32)
        order_points_delta = np.asarray([], dtype=np.float32)
    else:
        b_mask = ~terminal_a_mask
        a_counts = np.sum(terminal_a_mask, axis=1).astype(np.float32)
        b_counts = np.sum(b_mask, axis=1).astype(np.float32)
        a_ranks = terminal_ranks[terminal_a_mask].astype(np.float32)
        a_scores = terminal_scores[terminal_a_mask].astype(np.float32)
        a_order_points = terminal_order_points[terminal_a_mask].astype(np.float32)
        b_ranks = terminal_ranks[b_mask].astype(np.float32)
        b_scores = terminal_scores[b_mask].astype(np.float32)
        b_order_points = terminal_order_points[b_mask].astype(np.float32)
        a_rank_mean = np.sum(np.where(terminal_a_mask, terminal_ranks, 0.0), axis=1) / a_counts
        b_rank_mean = np.sum(np.where(b_mask, terminal_ranks, 0.0), axis=1) / b_counts
        a_score_mean = np.sum(np.where(terminal_a_mask, terminal_scores, 0.0), axis=1) / a_counts
        b_score_mean = np.sum(np.where(b_mask, terminal_scores, 0.0), axis=1) / b_counts
        a_order_points_mean = np.sum(np.where(terminal_a_mask, terminal_order_points, 0.0), axis=1) / a_counts
        b_order_points_mean = np.sum(np.where(b_mask, terminal_order_points, 0.0), axis=1) / b_counts
        rank_delta = a_rank_mean - b_rank_mean
        score_delta = a_score_mean - b_score_mean
        order_points_delta = a_order_points_mean - b_order_points_mean
    seat_counts = {
        str(seat): int(np.sum(terminal_a_mask[:, seat])) if terminal_a_mask.size else 0
        for seat in range(4)
    }
    fixed_mask = np.asarray(jax.device_get(policy_a_seat_mask(config.batch_size, config.mode)), dtype=bool)
    fixed_seat_distribution = {str(seat): int(np.sum(fixed_mask[:, seat])) for seat in range(4)}
    policy_a_seat_distribution = seat_counts if config.refill_mode == "scan" else fixed_seat_distribution
    total_decisions = int(env_steps)
    active_env_step_rows = int(jax.device_get(metrics["active_env_step_rows"]))
    inactive_or_padded_rows = int(total_decisions - active_env_step_rows)
    illegal_count = int(jax.device_get(metrics["illegal_count"]))
    all_false_count = int(jax.device_get(metrics["all_false_count"]))
    action_filter_changed_count = int(jax.device_get(metrics["action_filter_changed_count"]))
    policy_a_action_filter_changed_count = int(jax.device_get(metrics["policy_a_action_filter_changed_count"]))
    policy_b_action_filter_changed_count = int(jax.device_get(metrics["policy_b_action_filter_changed_count"]))
    batched_init_calls = int(jax.device_get(metrics.get("batched_init_call", 0)))
    batched_init_rows = int(jax.device_get(metrics.get("batched_init_rows", 0)))
    scan_refill_count = int(jax.device_get(metrics.get("scan_refill_count", 0)))
    model_apply_calls = int(jax.device_get(metrics.get("model_apply_calls", 0)))
    model_apply_rows = int(jax.device_get(metrics.get("model_apply_rows", 0)))
    policy_row_pack_overflow = int(jax.device_get(metrics.get("policy_row_pack_overflow", 0)))
    truncated_count = int(jax.device_get(metrics["truncated_count"]))
    terminal_count = int(completed_games)
    paired_seed_rotation_strict = bool(
        config.paired_seed_rotation
        and config.batch_size % 4 == 0
        and (
            (config.refill_mode == "scan" and config.num_games % 4 == 0)
            or (config.refill_mode != "scan" and config.num_games <= config.batch_size)
        )
    )
    strict_gate = {
        "terminal_count_equals_requested": terminal_count == int(config.num_games),
        "truncated_count_zero": truncated_count == 0,
        "forced_reset_count_zero": True,
        "illegal_action_rate_zero": illegal_count == 0,
        "all_false_mask_count_zero": all_false_count == 0,
        "paired_seed_rotation_strict": paired_seed_rotation_strict,
        "seat_rotation_complete": bool(all(seat_counts[str(seat)] > 0 for seat in range(4))),
        "order_points_available": bool(a_order_points.size),
    }
    return {
        "env": config.env_id,
        "env_id": config.env_id,
        "round_mode": config.round_mode,
        "observe_type": config.observe_type,
        **next_round_style_report(config.next_round_style),
        "mode": config.mode,
        "batch_size": config.batch_size,
        "rollout_len": config.rollout_len,
        "requested_num_games": config.num_games,
        "terminal_count": terminal_count,
        "truncated_count": truncated_count,
        "forced_reset_count": 0,
        "run_status": run_status,
        "arena_pairing": arena_pairing_name(config.mode),
        "paired_seed": int(config.seed),
        "paired_seed_rotation": bool(config.paired_seed_rotation),
        "paired_seed_groups": (
            int((config.num_games if config.refill_mode == "scan" else config.batch_size) // 4)
            if config.paired_seed_rotation
            else None
        ),
        "paired_seed_mode": (
            "logical_grouped_refill" if config.refill_mode == "scan" else "paired_synchronous_fixed_batch"
        ),
        "paired_synchronous": config.refill_mode != "scan",
        "policy_a_action_filter": config.policy_a_action_filter,
        "policy_b_action_filter": config.policy_b_action_filter,
        "summary_mode": "reduced",
        "reduced_terminal_accumulator": "jit_compact_first_n",
        "terminal_compact_count": included_count,
        "action_filter_changed_count": action_filter_changed_count,
        "action_filter_changed_rate": _rate(action_filter_changed_count, active_env_step_rows),
        "policy_a_action_filter_changed_count": policy_a_action_filter_changed_count,
        "policy_b_action_filter_changed_count": policy_b_action_filter_changed_count,
        "paired_seed_rotation_strict": paired_seed_rotation_strict,
        "seat_rotation": _seat_rotation_description(config.mode),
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
        "policy_a_rank_distribution": _rank_distribution(a_ranks),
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
        "policy_b_rank_distribution": _rank_distribution(b_ranks),
        "seat_assignment_counts": seat_counts,
        "policy_a_seat_distribution": policy_a_seat_distribution,
        "policy_a_per_seat": _policy_per_seat_summary(
            terminal_a_mask,
            terminal_ranks,
            terminal_scores,
            terminal_order_points,
        ),
        "policy_b_per_seat": _policy_per_seat_summary(
            ~terminal_a_mask if terminal_a_mask.size else terminal_a_mask,
            terminal_ranks,
            terminal_scores,
            terminal_order_points,
        ),
        "primary_policy_a_seat_breakdown": _primary_policy_a_seat_breakdown(
            terminal_a_seat,
            terminal_a_mask,
            terminal_ranks,
            terminal_scores,
            terminal_order_points,
        ),
        "action_family_decision_rates": None,
        "illegal_action_rate": _rate(illegal_count, total_decisions),
        "all_false_mask_count": all_false_count,
        "strict_gate": strict_gate,
        "strict_gate_pass": bool(all(strict_gate.values())),
        "completed_kyoku_per_sec": completed_games / elapsed_sec if elapsed_sec > 0 and config.round_mode == "single" else None,
        "completed_hanchan_per_sec": completed_games / elapsed_sec if elapsed_sec > 0 and config.round_mode == "half" else None,
        "round_like_per_sec": completed_games / elapsed_sec if elapsed_sec > 0 and config.round_mode == "single" else None,
        "env_steps": env_steps,
        "decisions": total_decisions,
        "padded_env_step_rows": total_decisions,
        "active_env_step_rows": active_env_step_rows,
        "active_decisions": active_env_step_rows,
        "inactive_or_padded_rows": inactive_or_padded_rows,
        "padded_over_active": _rate(inactive_or_padded_rows, active_env_step_rows),
        "batched_init_calls_estimate": batched_init_calls,
        "batched_init_row_estimate": batched_init_rows,
        "scan_refill_count": scan_refill_count,
        "model_apply_calls_estimate": model_apply_calls,
        "model_apply_row_estimate": model_apply_rows,
        "policy_row_pack_mode": config.policy_row_pack_mode,
        "policy_row_pack_overflow_count": policy_row_pack_overflow,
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


def _policy_per_seat_summary(
    policy_mask: np.ndarray,
    ranks: np.ndarray,
    scores: np.ndarray,
    order_points: np.ndarray,
) -> dict[str, dict]:
    payload = {}
    policy_mask = np.asarray(policy_mask, dtype=bool)
    ranks = np.asarray(ranks)
    scores = np.asarray(scores)
    order_points = np.asarray(order_points)
    for seat in range(4):
        game_mask = policy_mask[:, seat] if policy_mask.size else np.asarray([], dtype=bool)
        seat_ranks = ranks[game_mask, seat] if ranks.size else np.asarray([])
        seat_scores = scores[game_mask, seat] if scores.size else np.asarray([])
        seat_order_points = order_points[game_mask, seat] if order_points.size else np.asarray([])
        payload[str(seat)] = {
            "count": int(np.sum(game_mask)),
            "avg_rank": float(np.mean(seat_ranks)) if seat_ranks.size else None,
            "top_rate": _rank_rate(seat_ranks, 1.0),
            "last_rate": _rank_rate(seat_ranks, 4.0),
            "avg_raw_score_delta": float(np.mean(seat_scores - 25000.0)) if seat_scores.size else None,
            "avg_order_points": float(np.mean(seat_order_points)) if seat_order_points.size else None,
        }
    return payload


def _primary_policy_a_seat_breakdown(
    primary_seats: np.ndarray,
    policy_a_mask: np.ndarray,
    ranks: np.ndarray,
    scores: np.ndarray,
    order_points: np.ndarray,
) -> dict[str, dict]:
    payload = {}
    primary_seats = np.asarray(primary_seats, dtype=np.int32)
    policy_a_mask = np.asarray(policy_a_mask, dtype=bool)
    ranks = np.asarray(ranks)
    scores = np.asarray(scores)
    order_points = np.asarray(order_points)
    for primary_seat in range(4):
        game_mask = primary_seats == primary_seat
        if not np.any(game_mask):
            payload[str(primary_seat)] = {
                "game_count": 0,
                "policy_a_avg_rank": None,
                "policy_b_avg_rank": None,
                "policy_a_minus_policy_b_avg_rank_delta": None,
                "policy_a_last_rate": None,
                "policy_b_last_rate": None,
                "policy_a_per_seat": _empty_policy_per_seat_summary(),
                "policy_b_per_seat": _empty_policy_per_seat_summary(),
            }
            continue
        group_a_mask = policy_a_mask[game_mask]
        group_b_mask = ~group_a_mask
        group_ranks = ranks[game_mask]
        group_scores = scores[game_mask]
        group_order_points = order_points[game_mask]
        a_counts = np.sum(group_a_mask, axis=1).astype(np.float32)
        b_counts = np.sum(group_b_mask, axis=1).astype(np.float32)
        a_rank_mean = np.sum(np.where(group_a_mask, group_ranks, 0.0), axis=1) / a_counts
        b_rank_mean = np.sum(np.where(group_b_mask, group_ranks, 0.0), axis=1) / b_counts
        a_ranks = group_ranks[group_a_mask].astype(np.float32)
        b_ranks = group_ranks[group_b_mask].astype(np.float32)
        payload[str(primary_seat)] = {
            "game_count": int(np.sum(game_mask)),
            "policy_a_avg_rank": float(np.mean(a_ranks)) if a_ranks.size else None,
            "policy_b_avg_rank": float(np.mean(b_ranks)) if b_ranks.size else None,
            "policy_a_minus_policy_b_avg_rank_delta": float(np.mean(a_rank_mean - b_rank_mean)),
            "policy_a_last_rate": _rank_rate(a_ranks, 4.0),
            "policy_b_last_rate": _rank_rate(b_ranks, 4.0),
            "policy_a_per_seat": _policy_per_seat_summary(
                group_a_mask,
                group_ranks,
                group_scores,
                group_order_points,
            ),
            "policy_b_per_seat": _policy_per_seat_summary(
                group_b_mask,
                group_ranks,
                group_scores,
                group_order_points,
            ),
        }
    return payload


def _empty_policy_per_seat_summary() -> dict[str, dict]:
    return {
        str(seat): {
            "count": 0,
            "avg_rank": None,
            "top_rate": None,
            "last_rate": None,
            "avg_raw_score_delta": None,
            "avg_order_points": None,
        }
        for seat in range(4)
    }


def _rate(numerator: int, denominator: int) -> float | None:
    if int(denominator) <= 0:
        return None
    return float(int(numerator) / int(denominator))


def _decision_family_summary(
    selected: dict[str, np.ndarray],
    legal: dict[str, np.ndarray],
    *,
    actor_is_a: np.ndarray,
    current_player: np.ndarray,
    active: np.ndarray,
) -> dict[str, dict]:
    actor_is_a = np.asarray(actor_is_a, dtype=bool)
    current_player = np.asarray(current_player, dtype=np.int32)
    active = np.asarray(active, dtype=bool)

    def summarize(mask: np.ndarray) -> dict:
        mask = np.asarray(mask, dtype=bool) & active
        out: dict[str, object] = {"decision_count": int(np.sum(mask))}
        for family in sorted(selected):
            selected_mask = np.asarray(selected[family], dtype=bool) & mask
            legal_mask = np.asarray(legal[family], dtype=bool) & mask
            selected_count = int(np.sum(selected_mask))
            legal_count = int(np.sum(legal_mask))
            out[family] = {
                "selected_count": selected_count,
                "legal_count": legal_count,
                "selected_rate": _rate(selected_count, int(np.sum(mask))),
                "selected_when_legal_rate": _rate(int(np.sum(selected_mask & legal_mask)), legal_count),
            }
        return out

    payload = {
        "policy_a": summarize(actor_is_a),
        "policy_b": summarize(~actor_is_a),
        "all": summarize(np.ones_like(active, dtype=bool)),
        "policy_a_by_actor_seat": {},
        "policy_b_by_actor_seat": {},
        "all_by_actor_seat": {},
    }
    for seat in range(4):
        seat_mask = current_player == seat
        payload["policy_a_by_actor_seat"][str(seat)] = summarize(actor_is_a & seat_mask)
        payload["policy_b_by_actor_seat"][str(seat)] = summarize((~actor_is_a) & seat_mask)
        payload["all_by_actor_seat"][str(seat)] = summarize(seat_mask)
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


def _block_until_ready_tree(value):
    leaves = jax.tree_util.tree_leaves(value)
    if leaves:
        jax.block_until_ready(leaves[0])
    return value


def _policy_fast_path_name(policy_a: LoadedArenaPolicy, policy_b: LoadedArenaPolicy, config: ArenaConfig) -> str:
    shared_neural = (
        policy_a.kind == "neural"
        and policy_b.kind == "neural"
        and bool(policy_a.spec)
        and policy_a.spec == policy_b.spec
        and policy_a.model is not None
        and policy_b.model is not None
        and tuple(policy_a.model.config.context_feature_path_order)
        == tuple(policy_b.model.config.context_feature_path_order)
    )
    if shared_neural and config.policy_a_action_filter == config.policy_b_action_filter:
        return "shared_logits_same_filter"
    if shared_neural:
        return "shared_logits_different_filter"
    return "none"


def _accounted_timing_sum(timing: dict[str, float]) -> float:
    derived_keys = {
        "chunks_run",
        "chunk_loop_sec",
        "eval_compile_execute_sec",
        "outer_wall_sec",
        "accounted_wall_sec",
        "unaccounted_wall_sec",
        "accounted_wall_ratio",
    }
    return float(sum(value for key, value in timing.items() if key not in derived_keys and value is not None))


def _chunk_refill_mask(active, remaining: int):
    if int(remaining) <= 0:
        return None, 0
    active_np = np.asarray(jax.device_get(active), dtype=bool).reshape((-1,))
    inactive_ix = np.flatnonzero(~active_np)
    refill_n = min(int(remaining), int(inactive_ix.size))
    if refill_n <= 0:
        return None, 0
    mask = np.zeros_like(active_np, dtype=bool)
    mask[inactive_ix[:refill_n]] = True
    return jnp.asarray(mask), refill_n


def _empty_reduced_acc(config: ArenaConfig):
    target = int(config.num_games)
    return {
        "count": jnp.asarray(0, dtype=jnp.int32),
        "terminal_seen_count": jnp.asarray(0, dtype=jnp.int32),
        "scores": jnp.zeros((target, 4), dtype=jnp.float32),
        "ranks": jnp.zeros((target, 4), dtype=jnp.float32),
        "order_points": jnp.zeros((target, 4), dtype=jnp.float32),
        "policy_a_mask": jnp.zeros((target, 4), dtype=jnp.int32),
        "policy_a_seat": jnp.zeros((target,), dtype=jnp.int32),
        "truncated_count": jnp.asarray(0, dtype=jnp.int32),
        "illegal_count": jnp.asarray(0, dtype=jnp.int32),
        "all_false_count": jnp.asarray(0, dtype=jnp.int32),
        "active_env_step_rows": jnp.asarray(0, dtype=jnp.int32),
        "action_filter_changed_count": jnp.asarray(0, dtype=jnp.int32),
        "policy_a_action_filter_changed_count": jnp.asarray(0, dtype=jnp.int32),
        "policy_b_action_filter_changed_count": jnp.asarray(0, dtype=jnp.int32),
        "batched_init_call": jnp.asarray(0, dtype=jnp.int32),
        "batched_init_rows": jnp.asarray(0, dtype=jnp.int32),
        "scan_refill_count": jnp.asarray(0, dtype=jnp.int32),
        "model_apply_calls": jnp.asarray(0, dtype=jnp.int32),
        "model_apply_rows": jnp.asarray(0, dtype=jnp.int32),
        "policy_row_pack_overflow": jnp.asarray(0, dtype=jnp.int32),
    }


def _combine_reduced_metrics(metric_list: list[dict]):
    if not metric_list:
        return None
    array_keys = ["scores", "ranks", "order_points", "policy_a_mask", "policy_a_seat"]
    scalar_keys = [
        "count",
        "terminal_seen_count",
        "truncated_count",
        "illegal_count",
        "all_false_count",
        "active_env_step_rows",
        "action_filter_changed_count",
        "policy_a_action_filter_changed_count",
        "policy_b_action_filter_changed_count",
        "batched_init_call",
        "batched_init_rows",
        "scan_refill_count",
        "model_apply_calls",
        "model_apply_rows",
        "policy_row_pack_overflow",
    ]
    combined = {}
    for key in array_keys:
        parts = []
        for metrics in metric_list:
            count = int(jax.device_get(metrics["count"]))
            parts.append(metrics[key][:count])
        combined[key] = jnp.concatenate(parts, axis=0) if parts else jnp.asarray([])
    for key in scalar_keys:
        combined[key] = sum((metrics[key] for metrics in metric_list[1:]), metric_list[0][key])
    return combined


def _run_prepared_arena_loop(
    *,
    state,
    active,
    chunk_rng,
    chunk,
    lane_policy_a_mask,
    lane_policy_a_primary_seat,
    lane_game_id,
    lane_local_step,
    next_game_index,
    refill_base_rng,
    refill_state_fn,
    config: ArenaConfig,
    policy_a: str,
    policy_b: str,
    loaded_policy_a: LoadedArenaPolicy,
    loaded_policy_b: LoadedArenaPolicy,
):
    chunks = []
    completed = 0
    env_steps = 0
    start = time.perf_counter()
    run_status = "max_chunks"
    first_chunk_sec = 0.0
    steady_chunk_sec = 0.0
    chunks_run = 0
    chunk_refill_starts = 0
    chunk_refill_sec = 0.0
    reduced_acc = _empty_reduced_acc(config) if config.summary_mode == "reduced" else None
    latest_metrics = None
    params_a_arg = loaded_policy_a.params if loaded_policy_a.params is not None else jnp.asarray(0, dtype=jnp.int32)
    params_b_arg = loaded_policy_b.params if loaded_policy_b.params is not None else jnp.asarray(0, dtype=jnp.int32)
    for chunk_ix in range(config.max_chunks):
        t0 = time.perf_counter()
        if config.summary_mode == "reduced":
            if config.policy_param_mode == "dynamic":
                (
                    state,
                    chunk_rng,
                    active,
                    reduced_acc,
                    lane_policy_a_mask,
                    lane_policy_a_primary_seat,
                    lane_game_id,
                    lane_local_step,
                    next_game_index,
                ), metrics = chunk(
                    state,
                    chunk_rng,
                    active,
                    reduced_acc,
                    lane_policy_a_mask,
                    lane_policy_a_primary_seat,
                    lane_game_id,
                    lane_local_step,
                    next_game_index,
                    refill_base_rng,
                    params_a_arg,
                    params_b_arg,
                )
            else:
                (
                    state,
                    chunk_rng,
                    active,
                    reduced_acc,
                    lane_policy_a_mask,
                    lane_policy_a_primary_seat,
                    lane_game_id,
                    lane_local_step,
                    next_game_index,
                ), metrics = chunk(
                    state,
                    chunk_rng,
                    active,
                    reduced_acc,
                    lane_policy_a_mask,
                    lane_policy_a_primary_seat,
                    lane_game_id,
                    lane_local_step,
                    next_game_index,
                    refill_base_rng,
                )
            jax.block_until_ready(metrics["count"])
        else:
            if config.policy_param_mode == "dynamic":
                (state, chunk_rng, active), metrics = chunk(
                    state,
                    chunk_rng,
                    active,
                    lane_policy_a_mask,
                    lane_policy_a_primary_seat,
                    params_a_arg,
                    params_b_arg,
                )
            else:
                (state, chunk_rng, active), metrics = chunk(
                    state,
                    chunk_rng,
                    active,
                    lane_policy_a_mask,
                    lane_policy_a_primary_seat,
                )
            jax.block_until_ready(metrics["terminal"])
        chunk_sec = time.perf_counter() - t0
        if chunk_ix == 0:
            first_chunk_sec += chunk_sec
        else:
            steady_chunk_sec += chunk_sec
        chunks_run += 1
        latest_metrics = metrics
        if config.summary_mode == "reduced":
            completed = int(jax.device_get(metrics["terminal_seen_count"]))
        else:
            chunks.append(metrics)
            completed += int(jnp.sum(metrics["terminal"]))
        env_steps += config.batch_size * config.rollout_len
        if completed >= config.num_games:
            run_status = "ok"
            break
        if env_steps >= config.max_env_steps:
            run_status = "max_env_steps"
            break
        if config.refill_mode == "chunk":
            refill_t0 = time.perf_counter()
            refill_mask, refill_n = _chunk_refill_mask(active, int(config.num_games) - completed)
            if refill_n:
                chunk_rng, refill_rng = jax.random.split(chunk_rng)
                reset_state = refill_state_fn(refill_rng)
                state = tree_where(refill_mask, reset_state, state)
                _block_until_ready_tree(state)
                active = active | refill_mask
                chunk_refill_starts += int(refill_n)
            chunk_refill_sec += time.perf_counter() - refill_t0
    elapsed = time.perf_counter() - start
    t0 = time.perf_counter()
    if config.summary_mode == "reduced":
        if latest_metrics is None:
            latest_metrics = reduced_acc
        merged = latest_metrics
    else:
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
    merge_summary_sec = time.perf_counter() - t0
    summary["policy_a"] = policy_a
    summary["policy_b"] = policy_b
    summary["policy_fast_path"] = _policy_fast_path_name(loaded_policy_a, loaded_policy_b, config)
    summary["same_policy_fast_path_used"] = summary["policy_fast_path"] != "none"
    summary["policy_param_mode"] = config.policy_param_mode
    summary["refill_mode"] = config.refill_mode
    summary["chunk_refill_starts"] = chunk_refill_starts
    loop_timing = {
        "first_chunk_compile_execute_sec": first_chunk_sec,
        "steady_chunk_sec": steady_chunk_sec,
        "chunk_loop_sec": elapsed,
        "chunks_run": float(chunks_run),
        "chunk_refill_sec": chunk_refill_sec,
        "merge_summary_sec": merge_summary_sec,
    }
    return summary, loop_timing, state, active, chunk_rng, merged


def run_arena(policy_a: str, policy_b: str, *, config: ArenaConfig, out_path: str | Path | None = None):
    outer_start = time.perf_counter()
    timing: dict[str, float] = {}
    if config.paired_seed_rotation and config.batch_size % 4 != 0:
        raise ValueError("paired_seed_rotation requires batch_size to be divisible by 4")
    t0 = time.perf_counter()
    env = make_env(
        config.env_id,
        config.round_mode,
        config.observe_type,
        next_round_style=normalize_next_round_style(config.next_round_style),
    )
    timing["env_create_sec"] = time.perf_counter() - t0
    init_rng, policy_rng, chunk_rng = split_arena_seed_key(jax.random.PRNGKey(config.seed))
    del policy_rng
    initial_game_ids = jnp.arange(config.batch_size, dtype=jnp.int32)
    init_keys = (
        logical_game_seed_keys(
            init_rng,
            initial_game_ids,
            paired_seed_rotation=config.paired_seed_rotation,
        )
        if config.refill_mode == "scan"
        else (
            paired_seed_keys(init_rng, config.batch_size)
            if config.paired_seed_rotation
            else jax.random.split(init_rng, config.batch_size)
        )
    )
    t0 = time.perf_counter()
    state = jax.vmap(env.init)(init_keys)
    _block_until_ready_tree(state)
    timing["init_state_sec"] = time.perf_counter() - t0

    def refill_state_fn(refill_rng):
        reset_keys = paired_seed_keys(refill_rng, config.batch_size) if config.paired_seed_rotation else jax.random.split(refill_rng, config.batch_size)
        return jax.vmap(env.init)(reset_keys)

    active = jnp.ones((config.batch_size,), dtype=jnp.bool_)
    lane_policy_a_mask, lane_policy_a_primary_seat = initial_lane_metadata(config.batch_size, config.mode)
    lane_game_id = initial_game_ids
    lane_local_step = jnp.zeros((config.batch_size,), dtype=jnp.int32)
    next_game_index = jnp.asarray(config.batch_size, dtype=jnp.int32)
    t0 = time.perf_counter()
    obs = jax.vmap(build_observer(env))(state)
    _block_until_ready_tree(obs)
    timing["initial_observe_sec"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    loaded_policy_a = load_policy(policy_a, config.env_id, obs)
    _block_until_ready_tree(loaded_policy_a.params)
    timing["policy_a_load_sec"] = time.perf_counter() - t0
    if policy_a == policy_b:
        loaded_policy_b = loaded_policy_a
        timing["policy_b_load_sec"] = 0.0
    else:
        t0 = time.perf_counter()
        loaded_policy_b = load_policy(policy_b, config.env_id, obs)
        _block_until_ready_tree(loaded_policy_b.params)
        timing["policy_b_load_sec"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    chunk = make_arena_chunk(env, loaded_policy_a, loaded_policy_b, config)
    timing["chunk_build_sec"] = time.perf_counter() - t0

    summary, loop_timing, _state, _active, _chunk_rng, _compact_metrics = _run_prepared_arena_loop(
        state=state,
        active=active,
        chunk_rng=chunk_rng,
        chunk=chunk,
        lane_policy_a_mask=lane_policy_a_mask,
        lane_policy_a_primary_seat=lane_policy_a_primary_seat,
        lane_game_id=lane_game_id,
        lane_local_step=lane_local_step,
        next_game_index=next_game_index,
        refill_base_rng=init_rng,
        refill_state_fn=refill_state_fn,
        config=config,
        policy_a=policy_a,
        policy_b=policy_b,
        loaded_policy_a=loaded_policy_a,
        loaded_policy_b=loaded_policy_b,
    )
    timing.update(loop_timing)
    timing["json_write_sec"] = 0.0
    outer_before_write = time.perf_counter() - outer_start
    timing["outer_wall_sec"] = outer_before_write
    accounted_before_write = _accounted_timing_sum(timing)
    timing["accounted_wall_sec"] = accounted_before_write
    timing["unaccounted_wall_sec"] = outer_before_write - accounted_before_write
    timing["accounted_wall_ratio"] = accounted_before_write / outer_before_write if outer_before_write > 0 else None
    summary["phase_timing_sec"] = timing
    summary["outer_wall_sec"] = outer_before_write
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        timing["json_write_sec"] = time.perf_counter() - t0
        outer_after_write = time.perf_counter() - outer_start
        timing["outer_wall_sec"] = outer_after_write
        accounted = _accounted_timing_sum(timing)
        timing["accounted_wall_sec"] = accounted
        timing["unaccounted_wall_sec"] = outer_after_write - accounted
        timing["accounted_wall_ratio"] = accounted / outer_after_write if outer_after_write > 0 else None
        summary["outer_wall_sec"] = outer_after_write
        out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def run_arena_eval(policy_a: str, policy_b: str, *, config: ArenaConfig, out_path: str | Path | None = None):
    if config.summary_mode != "reduced":
        raise ValueError("run_arena_eval currently supports summary_mode='reduced' only")
    eval_config = replace(config, policy_param_mode="dynamic")
    outer_start = time.perf_counter()
    timing: dict[str, float] = {}
    if eval_config.paired_seed_rotation and eval_config.batch_size % 4 != 0:
        raise ValueError("paired_seed_rotation requires batch_size to be divisible by 4")
    t0 = time.perf_counter()
    env = make_env(
        eval_config.env_id,
        eval_config.round_mode,
        eval_config.observe_type,
        next_round_style=normalize_next_round_style(eval_config.next_round_style),
    )
    timing["env_create_sec"] = time.perf_counter() - t0
    eval_rng = jax.random.PRNGKey(eval_config.seed)
    obs_rng, policy_rng, _chunk_rng = split_arena_seed_key(eval_rng)
    del policy_rng, _chunk_rng
    obs_keys = (
        paired_seed_keys(obs_rng, eval_config.batch_size)
        if eval_config.paired_seed_rotation
        else jax.random.split(obs_rng, eval_config.batch_size)
    )
    t0 = time.perf_counter()
    obs_state = jax.vmap(env.init)(obs_keys)
    _block_until_ready_tree(obs_state)
    timing["init_state_for_obs_sec"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    obs = jax.vmap(build_observer(env))(obs_state)
    _block_until_ready_tree(obs)
    timing["initial_observe_sec"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    loaded_policy_a = load_policy(policy_a, eval_config.env_id, obs)
    _block_until_ready_tree(loaded_policy_a.params)
    timing["policy_a_load_sec"] = time.perf_counter() - t0
    if policy_a == policy_b:
        loaded_policy_b = loaded_policy_a
        timing["policy_b_load_sec"] = 0.0
    else:
        t0 = time.perf_counter()
        loaded_policy_b = load_policy(policy_b, eval_config.env_id, obs)
        _block_until_ready_tree(loaded_policy_b.params)
        timing["policy_b_load_sec"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    eval_fn = make_arena_eval_fn(env, loaded_policy_a, loaded_policy_b, eval_config)
    timing["eval_fn_build_sec"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    eval_out = eval_fn(eval_rng, loaded_policy_a.params, loaded_policy_b.params)
    jax.block_until_ready(eval_out["metrics"]["count"])
    timing["eval_compile_execute_sec"] = time.perf_counter() - t0
    timing["first_eval_compile_execute_sec"] = timing["eval_compile_execute_sec"]
    timing["steady_eval_execute_sec"] = 0.0
    t0 = time.perf_counter()
    terminal_seen = int(jax.device_get(eval_out["terminal_seen_count"]))
    env_steps = int(jax.device_get(eval_out["env_steps"]))
    chunks_run = int(jax.device_get(eval_out["chunks_run"]))
    run_status = "ok" if terminal_seen >= int(eval_config.num_games) else (
        "max_env_steps" if env_steps >= int(eval_config.max_env_steps) else "max_chunks"
    )
    summary = _summarize_reduced(
        eval_out["metrics"],
        config=eval_config,
        elapsed_sec=timing["eval_compile_execute_sec"],
        completed_games=min(terminal_seen, int(eval_config.num_games)),
        env_steps=env_steps,
        run_status=run_status,
    )
    timing["merge_summary_sec"] = time.perf_counter() - t0
    summary["policy_a"] = policy_a
    summary["policy_b"] = policy_b
    summary["policy_fast_path"] = _policy_fast_path_name(loaded_policy_a, loaded_policy_b, eval_config)
    summary["same_policy_fast_path_used"] = summary["policy_fast_path"] != "none"
    summary["policy_param_mode"] = "dynamic"
    summary["runner_mode"] = "eval_fn"
    summary["eval_fn_kind"] = "reduced_single_batch"
    summary["eval_seed_mode"] = "loop_compatible_split4"
    summary["refill_mode"] = eval_config.refill_mode
    summary["chunk_refill_starts"] = 0
    timing["chunks_run"] = float(chunks_run)
    timing["json_write_sec"] = 0.0
    outer_before_write = time.perf_counter() - outer_start
    timing["outer_wall_sec"] = outer_before_write
    accounted_before_write = _accounted_timing_sum(timing)
    timing["accounted_wall_sec"] = accounted_before_write
    timing["unaccounted_wall_sec"] = outer_before_write - accounted_before_write
    timing["accounted_wall_ratio"] = accounted_before_write / outer_before_write if outer_before_write > 0 else None
    summary["phase_timing_sec"] = timing
    summary["outer_wall_sec"] = outer_before_write
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        timing["json_write_sec"] = time.perf_counter() - t0
        outer_after_write = time.perf_counter() - outer_start
        timing["outer_wall_sec"] = outer_after_write
        accounted = _accounted_timing_sum(timing)
        timing["accounted_wall_sec"] = accounted
        timing["unaccounted_wall_sec"] = outer_after_write - accounted
        timing["accounted_wall_ratio"] = accounted / outer_after_write if outer_after_write > 0 else None
        summary["outer_wall_sec"] = outer_after_write
        out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def _sum_summary_field(summaries: list[dict], key: str) -> int:
    return int(sum(int(summary.get(key) or 0) for summary in summaries))


def _sum_nested_counts(summaries: list[dict], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for summary in summaries:
        for item_key, item_value in (summary.get(key) or {}).items():
            counts[item_key] = counts.get(item_key, 0) + int(item_value or 0)
    return counts


def _copy_combined_terminal_summary(summary: dict, combined_terminal_summary: dict) -> None:
    formal_keys = [
        "terminal_compact_count",
        "action_filter_changed_count",
        "action_filter_changed_rate",
        "policy_a_action_filter_changed_count",
        "policy_b_action_filter_changed_count",
        "order_points_available",
        "learning_conclusion_allowed",
        "policy_a_avg_rank",
        "policy_a_avg_rank_stderr",
        "policy_a_top_rate",
        "policy_a_last_rate",
        "policy_a_avg_score_delta",
        "policy_a_avg_score_delta_stderr",
        "policy_a_avg_order_points",
        "policy_a_avg_order_points_stderr",
        "policy_a_rank_distribution",
        "policy_b_avg_rank",
        "policy_b_avg_rank_stderr_naive",
        "policy_b_top_rate",
        "policy_b_last_rate",
        "policy_b_avg_score_delta",
        "policy_b_avg_score_delta_stderr_naive",
        "policy_b_avg_order_points",
        "policy_b_avg_order_points_stderr_naive",
        "policy_b_rank_distribution",
        "policy_a_minus_policy_b_avg_rank_delta",
        "policy_a_minus_policy_b_avg_rank_delta_stderr",
        "policy_a_minus_policy_b_avg_rank_delta_bootstrap_stderr",
        "policy_a_minus_policy_b_avg_rank_delta_bootstrap_ci95",
        "policy_a_minus_policy_b_avg_score_delta",
        "policy_a_minus_policy_b_avg_score_delta_stderr",
        "policy_a_minus_policy_b_avg_score_delta_bootstrap_stderr",
        "policy_a_minus_policy_b_avg_score_delta_bootstrap_ci95",
        "policy_a_minus_policy_b_avg_order_points_delta",
        "policy_a_minus_policy_b_avg_order_points_delta_stderr",
        "policy_a_minus_policy_b_avg_order_points_delta_bootstrap_stderr",
        "policy_a_minus_policy_b_avg_order_points_delta_bootstrap_ci95",
        "seat_assignment_counts",
        "policy_a_seat_distribution",
        "policy_a_per_seat",
        "policy_b_per_seat",
        "primary_policy_a_seat_breakdown",
    ]
    for key in formal_keys:
        summary[key] = combined_terminal_summary.get(key)
    summary["combined_terminal_summary_source"] = "compact_terminal_deltas"


def run_arena_eval_repeated(
    policy_a: str,
    policy_b: str,
    *,
    config: ArenaConfig,
    repeats: int,
    out_path: str | Path | None = None,
):
    if int(repeats) <= 0:
        raise ValueError("repeats must be positive")
    if config.summary_mode != "reduced":
        raise ValueError("run_arena_eval_repeated currently supports summary_mode='reduced' only")
    eval_config = replace(config, policy_param_mode="dynamic")
    if eval_config.refill_mode != "none":
        raise ValueError("run_arena_eval_repeated currently supports refill_mode='none' only")
    if eval_config.paired_seed_rotation and eval_config.batch_size % 4 != 0:
        raise ValueError("paired_seed_rotation requires batch_size to be divisible by 4")

    outer_start = time.perf_counter()
    timing: dict[str, float] = {}
    t0 = time.perf_counter()
    env = make_env(
        eval_config.env_id,
        eval_config.round_mode,
        eval_config.observe_type,
        next_round_style=normalize_next_round_style(eval_config.next_round_style),
    )
    timing["env_create_sec"] = time.perf_counter() - t0

    obs_rng, policy_rng, _chunk_rng = split_arena_seed_key(jax.random.PRNGKey(eval_config.seed))
    del policy_rng, _chunk_rng
    obs_keys = (
        paired_seed_keys(obs_rng, eval_config.batch_size)
        if eval_config.paired_seed_rotation
        else jax.random.split(obs_rng, eval_config.batch_size)
    )
    t0 = time.perf_counter()
    obs_state = jax.vmap(env.init)(obs_keys)
    _block_until_ready_tree(obs_state)
    timing["init_state_for_obs_sec"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    obs = jax.vmap(build_observer(env))(obs_state)
    _block_until_ready_tree(obs)
    timing["initial_observe_sec"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    loaded_policy_a = load_policy(policy_a, eval_config.env_id, obs)
    _block_until_ready_tree(loaded_policy_a.params)
    timing["policy_a_load_sec"] = time.perf_counter() - t0
    if policy_a == policy_b:
        loaded_policy_b = loaded_policy_a
        timing["policy_b_load_sec"] = 0.0
    else:
        t0 = time.perf_counter()
        loaded_policy_b = load_policy(policy_b, eval_config.env_id, obs)
        _block_until_ready_tree(loaded_policy_b.params)
        timing["policy_b_load_sec"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    eval_fn = make_arena_eval_fn(env, loaded_policy_a, loaded_policy_b, eval_config)
    timing["eval_fn_build_sec"] = time.perf_counter() - t0

    repeat_summaries = []
    repeat_metrics = []
    first_eval_sec = 0.0
    steady_eval_sec = 0.0
    total_chunks_run = 0
    for repeat_ix in range(int(repeats)):
        repeat_seed = int(eval_config.seed + repeat_ix)
        repeat_rng = jax.random.PRNGKey(repeat_seed)
        t0 = time.perf_counter()
        eval_out = eval_fn(repeat_rng, loaded_policy_a.params, loaded_policy_b.params)
        jax.block_until_ready(eval_out["metrics"]["count"])
        eval_sec = time.perf_counter() - t0
        if repeat_ix == 0:
            first_eval_sec += eval_sec
        else:
            steady_eval_sec += eval_sec
        terminal_seen = int(jax.device_get(eval_out["terminal_seen_count"]))
        env_steps = int(jax.device_get(eval_out["env_steps"]))
        chunks_run = int(jax.device_get(eval_out["chunks_run"]))
        total_chunks_run += chunks_run
        run_status = "ok" if terminal_seen >= int(eval_config.num_games) else (
            "max_env_steps" if env_steps >= int(eval_config.max_env_steps) else "max_chunks"
        )
        t_summary = time.perf_counter()
        repeat_summary = _summarize_reduced(
            eval_out["metrics"],
            config=replace(eval_config, seed=repeat_seed),
            elapsed_sec=eval_sec,
            completed_games=min(terminal_seen, int(eval_config.num_games)),
            env_steps=env_steps,
            run_status=run_status,
        )
        timing["repeat_merge_summary_sec"] = timing.get("repeat_merge_summary_sec", 0.0) + (
            time.perf_counter() - t_summary
        )
        repeat_summary["policy_a"] = policy_a
        repeat_summary["policy_b"] = policy_b
        repeat_summary["policy_fast_path"] = _policy_fast_path_name(loaded_policy_a, loaded_policy_b, eval_config)
        repeat_summary["same_policy_fast_path_used"] = repeat_summary["policy_fast_path"] != "none"
        repeat_summary["policy_param_mode"] = "dynamic"
        repeat_summary["runner_mode"] = "eval_fn"
        repeat_summary["eval_fn_kind"] = "reduced_single_batch"
        repeat_summary["eval_seed_mode"] = "loop_compatible_split4"
        repeat_summary["refill_mode"] = eval_config.refill_mode
        repeat_summary["chunk_refill_starts"] = 0
        repeat_summary["repeat_index"] = repeat_ix
        repeat_summary["repeat_seed"] = repeat_seed
        repeat_summary["phase_timing_sec"] = {
            "eval_compile_execute_sec": eval_sec,
            "chunks_run": float(chunks_run),
        }
        repeat_summaries.append(repeat_summary)
        repeat_metrics.append(eval_out["metrics"])

    timing["first_eval_compile_execute_sec"] = first_eval_sec
    timing["steady_eval_execute_sec"] = steady_eval_sec
    timing["eval_compile_execute_sec"] = first_eval_sec + steady_eval_sec
    timing["chunks_run"] = float(total_chunks_run)

    total_requested = int(eval_config.num_games) * int(repeats)
    total_terminal = _sum_summary_field(repeat_summaries, "terminal_count")
    total_elapsed = float(sum(float(summary.get("elapsed_sec") or 0.0) for summary in repeat_summaries))
    total_env_steps = _sum_summary_field(repeat_summaries, "env_steps")
    total_padded_rows = _sum_summary_field(repeat_summaries, "padded_env_step_rows")
    total_active_rows = _sum_summary_field(repeat_summaries, "active_env_step_rows")
    inactive_or_padded_rows = total_padded_rows - total_active_rows
    run_status = "ok" if all(summary.get("run_status") == "ok" for summary in repeat_summaries) else "repeat_partial"
    strict_gate_pass = bool(all(summary.get("strict_gate_pass") for summary in repeat_summaries))

    t0 = time.perf_counter()
    combined_metrics = _combine_reduced_metrics(repeat_metrics)
    combined_terminal_summary = None
    if combined_metrics is not None:
        combined_terminal_summary = _summarize_reduced(
            combined_metrics,
            config=replace(eval_config, num_games=total_requested),
            elapsed_sec=total_elapsed,
            completed_games=total_terminal,
            env_steps=total_env_steps,
            run_status=run_status,
        )
    timing["combined_terminal_summary_sec"] = time.perf_counter() - t0

    summary = {
        "env": eval_config.env_id,
        "env_id": eval_config.env_id,
        "round_mode": eval_config.round_mode,
        "observe_type": eval_config.observe_type,
        **next_round_style_report(eval_config.next_round_style),
        "mode": eval_config.mode,
        "batch_size": eval_config.batch_size,
        "rollout_len": eval_config.rollout_len,
        "repeats": int(repeats),
        "requested_num_games_per_repeat": int(eval_config.num_games),
        "requested_num_games": total_requested,
        "terminal_count": total_terminal,
        "run_status": run_status,
        "strict_gate_pass": strict_gate_pass,
        "arena_pairing": arena_pairing_name(eval_config.mode),
        "paired_seed": int(eval_config.seed),
        "paired_seed_rotation": bool(eval_config.paired_seed_rotation),
        "policy_a": policy_a,
        "policy_b": policy_b,
        "policy_a_action_filter": eval_config.policy_a_action_filter,
        "policy_b_action_filter": eval_config.policy_b_action_filter,
        "refill_mode": eval_config.refill_mode,
        "policy_param_mode": "dynamic",
        "policy_row_pack_mode": eval_config.policy_row_pack_mode,
        "runner_mode": "eval_fn",
        "eval_fn_kind": "reduced_repeated",
        "eval_seed_mode": "loop_compatible_split4",
        "policy_fast_path": _policy_fast_path_name(loaded_policy_a, loaded_policy_b, eval_config),
        "same_policy_fast_path_used": _policy_fast_path_name(loaded_policy_a, loaded_policy_b, eval_config) != "none",
        "summary_mode": "reduced_repeated",
        "reduced_terminal_accumulator": "jit_compact_first_n_repeated",
        "repeated_terminal_aggregation": (
            "combined_compact_terminal_deltas" if combined_terminal_summary is not None else None
        ),
        "terminal_compact_count": _sum_summary_field(repeat_summaries, "terminal_compact_count"),
        "seat_assignment_counts": _sum_nested_counts(repeat_summaries, "seat_assignment_counts"),
        "env_steps": total_env_steps,
        "decisions": total_padded_rows,
        "padded_env_step_rows": total_padded_rows,
        "active_env_step_rows": total_active_rows,
        "active_decisions": total_active_rows,
        "inactive_or_padded_rows": inactive_or_padded_rows,
        "padded_over_active": _rate(inactive_or_padded_rows, total_active_rows),
        "batched_init_calls_estimate": _sum_summary_field(repeat_summaries, "batched_init_calls_estimate"),
        "batched_init_row_estimate": _sum_summary_field(repeat_summaries, "batched_init_row_estimate"),
        "scan_refill_count": _sum_summary_field(repeat_summaries, "scan_refill_count"),
        "model_apply_calls_estimate": _sum_summary_field(repeat_summaries, "model_apply_calls_estimate"),
        "model_apply_row_estimate": _sum_summary_field(repeat_summaries, "model_apply_row_estimate"),
        "policy_row_pack_overflow_count": _sum_summary_field(repeat_summaries, "policy_row_pack_overflow_count"),
        "chunk_refill_starts": 0,
        "elapsed_sec": total_elapsed,
        "completed_kyoku_per_sec": total_terminal / total_elapsed if total_elapsed > 0 and eval_config.round_mode == "single" else None,
        "completed_hanchan_per_sec": total_terminal / total_elapsed if total_elapsed > 0 and eval_config.round_mode == "half" else None,
        "round_like_per_sec": total_terminal / total_elapsed if total_elapsed > 0 and eval_config.round_mode == "single" else None,
        "repeat_summaries": repeat_summaries,
    }
    if combined_terminal_summary is not None:
        _copy_combined_terminal_summary(summary, combined_terminal_summary)

    timing["json_write_sec"] = 0.0
    outer_before_write = time.perf_counter() - outer_start
    timing["outer_wall_sec"] = outer_before_write
    accounted_before_write = _accounted_timing_sum(timing)
    timing["accounted_wall_sec"] = accounted_before_write
    timing["unaccounted_wall_sec"] = outer_before_write - accounted_before_write
    timing["accounted_wall_ratio"] = accounted_before_write / outer_before_write if outer_before_write > 0 else None
    summary["phase_timing_sec"] = timing
    summary["outer_wall_sec"] = outer_before_write
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        timing["json_write_sec"] = time.perf_counter() - t0
        outer_after_write = time.perf_counter() - outer_start
        timing["outer_wall_sec"] = outer_after_write
        accounted = _accounted_timing_sum(timing)
        timing["accounted_wall_sec"] = accounted
        timing["unaccounted_wall_sec"] = outer_after_write - accounted
        timing["accounted_wall_ratio"] = accounted / outer_after_write if outer_after_write > 0 else None
        summary["outer_wall_sec"] = outer_after_write
        out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def run_arena_repeated(
    policy_a: str,
    policy_b: str,
    *,
    config: ArenaConfig,
    repeats: int,
    out_path: str | Path | None = None,
):
    if int(repeats) <= 0:
        raise ValueError("repeats must be positive")
    outer_start = time.perf_counter()
    timing: dict[str, float] = {}
    if config.paired_seed_rotation and config.batch_size % 4 != 0:
        raise ValueError("paired_seed_rotation requires batch_size to be divisible by 4")

    t0 = time.perf_counter()
    env = make_env(
        config.env_id,
        config.round_mode,
        config.observe_type,
        next_round_style=normalize_next_round_style(config.next_round_style),
    )
    timing["env_create_sec"] = time.perf_counter() - t0

    def init_for_seed(seed: int):
        init_rng, policy_rng, chunk_rng = split_arena_seed_key(jax.random.PRNGKey(int(seed)))
        del policy_rng
        initial_game_ids = jnp.arange(config.batch_size, dtype=jnp.int32)
        init_keys = (
            logical_game_seed_keys(
                init_rng,
                initial_game_ids,
                paired_seed_rotation=config.paired_seed_rotation,
            )
            if config.refill_mode == "scan"
            else (
                paired_seed_keys(init_rng, config.batch_size)
                if config.paired_seed_rotation
                else jax.random.split(init_rng, config.batch_size)
            )
        )
        state = jax.vmap(env.init)(init_keys)
        _block_until_ready_tree(state)
        active = jnp.ones((config.batch_size,), dtype=jnp.bool_)
        return state, active, chunk_rng, init_rng

    def refill_state_fn(refill_rng):
        reset_keys = paired_seed_keys(refill_rng, config.batch_size) if config.paired_seed_rotation else jax.random.split(refill_rng, config.batch_size)
        return jax.vmap(env.init)(reset_keys)

    t0 = time.perf_counter()
    state, active, chunk_rng, init_rng = init_for_seed(config.seed)
    lane_policy_a_mask, lane_policy_a_primary_seat = initial_lane_metadata(config.batch_size, config.mode)
    lane_game_id = jnp.arange(config.batch_size, dtype=jnp.int32)
    lane_local_step = jnp.zeros((config.batch_size,), dtype=jnp.int32)
    next_game_index = jnp.asarray(config.batch_size, dtype=jnp.int32)
    timing["init_state_sec"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    obs = jax.vmap(build_observer(env))(state)
    _block_until_ready_tree(obs)
    timing["initial_observe_sec"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    loaded_policy_a = load_policy(policy_a, config.env_id, obs)
    _block_until_ready_tree(loaded_policy_a.params)
    timing["policy_a_load_sec"] = time.perf_counter() - t0
    if policy_a == policy_b:
        loaded_policy_b = loaded_policy_a
        timing["policy_b_load_sec"] = 0.0
    else:
        t0 = time.perf_counter()
        loaded_policy_b = load_policy(policy_b, config.env_id, obs)
        _block_until_ready_tree(loaded_policy_b.params)
        timing["policy_b_load_sec"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    chunk = make_arena_chunk(env, loaded_policy_a, loaded_policy_b, config)
    timing["chunk_build_sec"] = time.perf_counter() - t0

    repeat_summaries = []
    repeat_reduced_metrics = []
    repeat_init_state_sec = 0.0
    loop_timing_totals: dict[str, float] = {}
    for repeat_ix in range(int(repeats)):
        repeat_seed = int(config.seed + repeat_ix)
        repeat_config = replace(config, seed=repeat_seed)
        if repeat_ix > 0:
            t0 = time.perf_counter()
            state, active, chunk_rng, init_rng = init_for_seed(repeat_seed)
            repeat_init_state_sec += time.perf_counter() - t0
        repeat_summary, loop_timing, _state, _active, _chunk_rng, repeat_metrics = _run_prepared_arena_loop(
            state=state,
            active=active,
            chunk_rng=chunk_rng,
            chunk=chunk,
            lane_policy_a_mask=lane_policy_a_mask,
            lane_policy_a_primary_seat=lane_policy_a_primary_seat,
            lane_game_id=lane_game_id,
            lane_local_step=lane_local_step,
            next_game_index=next_game_index,
            refill_base_rng=init_rng,
            refill_state_fn=refill_state_fn,
            config=repeat_config,
            policy_a=policy_a,
            policy_b=policy_b,
            loaded_policy_a=loaded_policy_a,
            loaded_policy_b=loaded_policy_b,
        )
        repeat_summary["repeat_index"] = repeat_ix
        repeat_summary["repeat_seed"] = repeat_seed
        repeat_summaries.append(repeat_summary)
        if config.summary_mode == "reduced":
            repeat_reduced_metrics.append(repeat_metrics)
        for key, value in loop_timing.items():
            loop_timing_totals[key] = loop_timing_totals.get(key, 0.0) + float(value)
    timing["repeat_init_state_sec"] = repeat_init_state_sec
    timing.update(loop_timing_totals)

    total_requested = int(config.num_games) * int(repeats)
    total_terminal = _sum_summary_field(repeat_summaries, "terminal_count")
    total_elapsed = float(sum(float(summary.get("elapsed_sec") or 0.0) for summary in repeat_summaries))
    total_env_steps = _sum_summary_field(repeat_summaries, "env_steps")
    total_padded_rows = _sum_summary_field(repeat_summaries, "padded_env_step_rows")
    total_active_rows = _sum_summary_field(repeat_summaries, "active_env_step_rows")
    inactive_or_padded_rows = total_padded_rows - total_active_rows
    run_status = "ok" if all(summary.get("run_status") == "ok" for summary in repeat_summaries) else "repeat_partial"
    strict_gate_pass = bool(all(summary.get("strict_gate_pass") for summary in repeat_summaries))
    combined_terminal_summary = None
    timing["combined_terminal_summary_sec"] = 0.0
    if config.summary_mode == "reduced":
        t0 = time.perf_counter()
        combined_metrics = _combine_reduced_metrics(repeat_reduced_metrics)
        if combined_metrics is not None:
            combined_terminal_summary = _summarize_reduced(
                combined_metrics,
                config=replace(config, num_games=total_requested),
                elapsed_sec=total_elapsed,
                completed_games=total_terminal,
                env_steps=total_env_steps,
                run_status=run_status,
            )
        timing["combined_terminal_summary_sec"] = time.perf_counter() - t0
    summary = {
        "env": config.env_id,
        "env_id": config.env_id,
        "round_mode": config.round_mode,
        "observe_type": config.observe_type,
        **next_round_style_report(config.next_round_style),
        "mode": config.mode,
        "batch_size": config.batch_size,
        "rollout_len": config.rollout_len,
        "repeats": int(repeats),
        "requested_num_games_per_repeat": int(config.num_games),
        "requested_num_games": total_requested,
        "terminal_count": total_terminal,
        "run_status": run_status,
        "strict_gate_pass": strict_gate_pass,
        "arena_pairing": arena_pairing_name(config.mode),
        "paired_seed": int(config.seed),
        "paired_seed_rotation": bool(config.paired_seed_rotation),
        "policy_a": policy_a,
        "policy_b": policy_b,
        "policy_a_action_filter": config.policy_a_action_filter,
        "policy_b_action_filter": config.policy_b_action_filter,
        "refill_mode": config.refill_mode,
        "policy_param_mode": config.policy_param_mode,
        "policy_row_pack_mode": config.policy_row_pack_mode,
        "policy_fast_path": _policy_fast_path_name(loaded_policy_a, loaded_policy_b, config),
        "same_policy_fast_path_used": _policy_fast_path_name(loaded_policy_a, loaded_policy_b, config) != "none",
        "summary_mode": f"{config.summary_mode}_repeated",
        "reduced_terminal_accumulator": (
            "jit_compact_first_n_repeated" if config.summary_mode == "reduced" else None
        ),
        "repeated_terminal_aggregation": (
            "combined_compact_terminal_deltas" if combined_terminal_summary is not None else None
        ),
        "terminal_compact_count": _sum_summary_field(repeat_summaries, "terminal_compact_count"),
        "seat_assignment_counts": _sum_nested_counts(repeat_summaries, "seat_assignment_counts"),
        "env_steps": total_env_steps,
        "decisions": total_padded_rows,
        "padded_env_step_rows": total_padded_rows,
        "active_env_step_rows": total_active_rows,
        "active_decisions": total_active_rows,
        "inactive_or_padded_rows": inactive_or_padded_rows,
        "padded_over_active": _rate(inactive_or_padded_rows, total_active_rows),
        "batched_init_calls_estimate": _sum_summary_field(repeat_summaries, "batched_init_calls_estimate"),
        "batched_init_row_estimate": _sum_summary_field(repeat_summaries, "batched_init_row_estimate"),
        "scan_refill_count": _sum_summary_field(repeat_summaries, "scan_refill_count"),
        "model_apply_calls_estimate": _sum_summary_field(repeat_summaries, "model_apply_calls_estimate"),
        "model_apply_row_estimate": _sum_summary_field(repeat_summaries, "model_apply_row_estimate"),
        "policy_row_pack_overflow_count": _sum_summary_field(repeat_summaries, "policy_row_pack_overflow_count"),
        "chunk_refill_starts": _sum_summary_field(repeat_summaries, "chunk_refill_starts"),
        "elapsed_sec": total_elapsed,
        "completed_kyoku_per_sec": total_terminal / total_elapsed if total_elapsed > 0 and config.round_mode == "single" else None,
        "completed_hanchan_per_sec": total_terminal / total_elapsed if total_elapsed > 0 and config.round_mode == "half" else None,
        "round_like_per_sec": total_terminal / total_elapsed if total_elapsed > 0 and config.round_mode == "single" else None,
        "repeat_summaries": repeat_summaries,
    }
    if combined_terminal_summary is not None:
        _copy_combined_terminal_summary(summary, combined_terminal_summary)
    timing["json_write_sec"] = 0.0
    outer_before_write = time.perf_counter() - outer_start
    timing["outer_wall_sec"] = outer_before_write
    accounted_before_write = _accounted_timing_sum(timing)
    timing["accounted_wall_sec"] = accounted_before_write
    timing["unaccounted_wall_sec"] = outer_before_write - accounted_before_write
    timing["accounted_wall_ratio"] = accounted_before_write / outer_before_write if outer_before_write > 0 else None
    summary["phase_timing_sec"] = timing
    summary["outer_wall_sec"] = outer_before_write
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        timing["json_write_sec"] = time.perf_counter() - t0
        outer_after_write = time.perf_counter() - outer_start
        timing["outer_wall_sec"] = outer_after_write
        accounted = _accounted_timing_sum(timing)
        timing["accounted_wall_sec"] = accounted
        timing["unaccounted_wall_sec"] = outer_after_write - accounted
        timing["accounted_wall_ratio"] = accounted / outer_after_write if outer_after_write > 0 else None
        summary["outer_wall_sec"] = outer_after_write
        out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
