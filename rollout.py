from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp

from mahjax_native._local import ensure_local_mahjax_on_path
from mahjax_native.action_filters import ActionFilterName, action_filter_allowed_mask, apply_action_filter_to_legal_mask
from mahjax_native.obs import build_observer

ensure_local_mahjax_on_path()


@dataclass(frozen=True)
class RolloutConfig:
    env_id: str
    round_mode: str
    observe_type: str
    batch_size: int
    rollout_len: int
    next_round_style: str = "auto"
    temperature: float = 1.0
    mode: Literal["sample", "argmax"] = "sample"
    action_filter: ActionFilterName = "none"


@dataclass(frozen=True)
class RolloutMetrics:
    steps: int
    terminal_count: int
    illegal_count: int
    all_false_mask_count: int


def make_env(
    env_id: str,
    round_mode: str = "half",
    observe_type: str = "dict",
    next_round_style: str | None = None,
):
    import mahjax

    kwargs = {"round_mode": round_mode, "observe_type": observe_type}
    style = normalize_next_round_style(next_round_style)
    if style:
        kwargs["next_round_style"] = style
    return mahjax.make(env_id, **kwargs)


def normalize_next_round_style(next_round_style: str | None) -> str | None:
    if next_round_style is None:
        return None
    value = str(next_round_style).strip()
    if value in {"", "auto"}:
        return None
    return value


def resolve_next_round_style(next_round_style: str | None) -> str:
    return normalize_next_round_style(next_round_style) or "mahjax_default"


def next_round_style_report(next_round_style: str | None) -> dict[str, str]:
    requested = "auto" if next_round_style is None or str(next_round_style).strip() == "" else str(next_round_style)
    return {
        "next_round_style_requested": requested,
        "next_round_style_resolved": resolve_next_round_style(next_round_style),
    }


def split_batch_keys(rng, batch_size: int):
    return jax.random.split(rng, batch_size)


def make_batched_env_fns(env):
    return {
        "init": jax.jit(jax.vmap(env.init)),
        "observe": jax.vmap(env.observe),
        "step": jax.vmap(env.step),
    }


def tree_where(mask, a, b):
    """Select between State pytrees with scalar or batched boolean masks."""

    mask = jnp.asarray(mask)

    def select(x, y):
        m = mask
        while m.ndim < x.ndim:
            m = jnp.expand_dims(m, axis=-1)
        return jnp.where(m, x, y)

    return jax.tree_util.tree_map(select, a, b)


def count_terminal(raw_next_state):
    return raw_next_state.terminated | raw_next_state.truncated


def make_step_with_autoreset_and_terminal(env):
    def step_with_autoreset_and_terminal(state, action, step_key, reset_key):
        raw_next = env.step(state, action, step_key)
        terminal = count_terminal(raw_next)
        reset_state = env.init(reset_key)
        next_state = tree_where(terminal, reset_state, raw_next)
        return next_state, terminal

    return step_with_autoreset_and_terminal


def make_policy_rollout_chunk(env, model, config: RolloutConfig):
    from mahjax_native.half_context_obs import inject_runtime_context_obs
    from mahjax_native.model import apply_policy

    from mahjax_native.action_spec import decode_action, get_action_dim

    observer = build_observer(env)
    observe_fn = jax.vmap(observer)
    batched_step = jax.vmap(make_step_with_autoreset_and_terminal(env))
    batch_size = int(config.batch_size)
    rollout_len = int(config.rollout_len)
    action_dim = get_action_dim(config.env_id)
    call_mask = []
    pass_mask = []
    riichi_mask = []
    ron_mask = []
    agari_mask = []
    kan_mask = []
    open_kan_mask = []
    self_kan_mask = []
    for action_id in range(action_dim):
        spec = decode_action(config.env_id, action_id)
        is_open_kan = spec.family == "kan" and spec.variant == "open"
        is_self_kan = spec.family == "kan" and spec.variant != "open"
        call_mask.append(spec.family in {"chi", "pon"} or is_open_kan)
        pass_mask.append(spec.family == "pass")
        riichi_mask.append(spec.family == "riichi")
        ron_mask.append(spec.family == "ron")
        agari_mask.append(spec.family in {"ron", "tsumo"})
        kan_mask.append(spec.family == "kan")
        open_kan_mask.append(is_open_kan)
        self_kan_mask.append(is_self_kan)
    call_mask = jnp.asarray(call_mask, dtype=jnp.bool_)
    pass_mask = jnp.asarray(pass_mask, dtype=jnp.bool_)
    riichi_mask = jnp.asarray(riichi_mask, dtype=jnp.bool_)
    ron_mask = jnp.asarray(ron_mask, dtype=jnp.bool_)
    agari_mask = jnp.asarray(agari_mask, dtype=jnp.bool_)
    kan_mask = jnp.asarray(kan_mask, dtype=jnp.bool_)
    open_kan_mask = jnp.asarray(open_kan_mask, dtype=jnp.bool_)
    self_kan_mask = jnp.asarray(self_kan_mask, dtype=jnp.bool_)
    filter_allowed = action_filter_allowed_mask(config.env_id, config.action_filter)

    def chunk(params, state, rng):
        def body(carry, _):
            state, rng = carry
            rng, policy_rng, step_rng, reset_rng = jax.random.split(rng, 4)
            step_keys = jax.random.split(step_rng, batch_size)
            reset_keys = jax.random.split(reset_rng, batch_size)
            obs = inject_runtime_context_obs(
                observe_fn(state),
                state,
                model.config.context_feature_path_order,
            )
            legal = state.legal_action_mask.astype(jnp.bool_)
            effective_legal, action_filter_changed = apply_action_filter_to_legal_mask(legal, filter_allowed)
            legal_count = legal.sum(axis=-1)
            all_false = legal_count == 0
            legal_has_call = jnp.any(legal & call_mask[None, :], axis=-1)
            legal_has_pass = jnp.any(legal & pass_mask[None, :], axis=-1)
            legal_has_ron = jnp.any(legal & ron_mask[None, :], axis=-1)
            legal_has_agari = jnp.any(legal & agari_mask[None, :], axis=-1)
            legal_has_riichi = jnp.any(legal & riichi_mask[None, :], axis=-1)
            legal_has_kan = jnp.any(legal & kan_mask[None, :], axis=-1)
            legal_has_open_kan = jnp.any(legal & open_kan_mask[None, :], axis=-1)
            legal_has_self_kan = jnp.any(legal & self_kan_mask[None, :], axis=-1)
            legal_reaction = legal_has_call | legal_has_pass | legal_has_ron
            action, _logp, _value, _behavior_logits = apply_policy(
                model,
                params,
                obs,
                effective_legal,
                policy_rng,
                mode=config.mode,
                temperature=config.temperature,
            )
            chosen_legal = jnp.take_along_axis(legal, action[:, None], axis=-1).squeeze(-1)
            illegal = ~chosen_legal
            selected_call = call_mask[action]
            selected_pass = pass_mask[action]
            selected_ron = ron_mask[action]
            selected_agari = agari_mask[action]
            selected_riichi = riichi_mask[action]
            selected_kan = kan_mask[action]
            selected_open_kan = open_kan_mask[action]
            selected_self_kan = self_kan_mask[action]
            next_state, terminal = batched_step(state, action, step_keys, reset_keys)
            metrics = {
                "terminal": terminal,
                "illegal": illegal,
                "all_false_mask": all_false,
                "action_filter_changed": action_filter_changed,
                "action": action,
                "legal_reaction": legal_reaction,
                "legal_has_call": legal_has_call,
                "legal_has_agari": legal_has_agari,
                "legal_has_riichi": legal_has_riichi,
                "legal_has_kan": legal_has_kan,
                "legal_has_open_kan": legal_has_open_kan,
                "legal_has_self_kan": legal_has_self_kan,
                "selected_call": selected_call,
                "selected_pass": selected_pass,
                "selected_ron": selected_ron,
                "selected_agari": selected_agari,
                "selected_riichi": selected_riichi,
                "selected_kan": selected_kan,
                "selected_open_kan": selected_open_kan,
                "selected_self_kan": selected_self_kan,
            }
            return (next_state, rng), metrics

        (next_state, next_rng), metrics = jax.lax.scan(body, (state, rng), None, length=rollout_len)
        action_flat = metrics["action"].reshape((-1,))
        reduced = {
            "steps": jnp.asarray(batch_size * rollout_len, dtype=jnp.int32),
            "terminal_count": jnp.sum(metrics["terminal"]).astype(jnp.int32),
            "illegal_count": jnp.sum(metrics["illegal"]).astype(jnp.int32),
            "all_false_mask_count": jnp.sum(metrics["all_false_mask"]).astype(jnp.int32),
            "action_filter_changed_count": jnp.sum(metrics["action_filter_changed"]).astype(jnp.int32),
            "action_counts": jnp.bincount(action_flat, length=action_dim).astype(jnp.int32),
            "reaction_count": jnp.sum(metrics["legal_reaction"]).astype(jnp.int32),
            "call_legal_count": jnp.sum(metrics["legal_has_call"]).astype(jnp.int32),
            "selected_call_count": jnp.sum(metrics["selected_call"]).astype(jnp.int32),
            "selected_call_when_call_legal_count": jnp.sum(
                metrics["legal_has_call"] & metrics["selected_call"]
            ).astype(jnp.int32),
            "selected_pass_when_call_legal_count": jnp.sum(
                metrics["legal_has_call"] & metrics["selected_pass"]
            ).astype(jnp.int32),
            "agari_legal_count": jnp.sum(metrics["legal_has_agari"]).astype(jnp.int32),
            "selected_agari_when_agari_legal_count": jnp.sum(
                metrics["legal_has_agari"] & metrics["selected_agari"]
            ).astype(jnp.int32),
            "selected_ron_when_agari_legal_count": jnp.sum(
                metrics["legal_has_agari"] & metrics["selected_ron"]
            ).astype(jnp.int32),
            "riichi_legal_count": jnp.sum(metrics["legal_has_riichi"]).astype(jnp.int32),
            "selected_riichi_when_riichi_legal_count": jnp.sum(
                metrics["legal_has_riichi"] & metrics["selected_riichi"]
            ).astype(jnp.int32),
            "kan_legal_count": jnp.sum(metrics["legal_has_kan"]).astype(jnp.int32),
            "selected_kan_when_kan_legal_count": jnp.sum(
                metrics["legal_has_kan"] & metrics["selected_kan"]
            ).astype(jnp.int32),
            "open_kan_legal_count": jnp.sum(metrics["legal_has_open_kan"]).astype(jnp.int32),
            "selected_open_kan_when_open_kan_legal_count": jnp.sum(
                metrics["legal_has_open_kan"] & metrics["selected_open_kan"]
            ).astype(jnp.int32),
            "self_kan_legal_count": jnp.sum(metrics["legal_has_self_kan"]).astype(jnp.int32),
            "selected_self_kan_when_self_kan_legal_count": jnp.sum(
                metrics["legal_has_self_kan"] & metrics["selected_self_kan"]
            ).astype(jnp.int32),
        }
        return (next_state, next_rng), reduced

    return jax.jit(chunk)


def _current_player_legal_mask(state):
    batch_ix = jnp.arange(state.legal_action_mask.shape[0])
    return state.players.legal_action_mask[batch_ix, state.current_player.astype(jnp.int32)]


def _history_tail(action_history, step_count, width: int = 13):
    max_start = action_history.shape[1] - width
    start = jnp.clip(step_count.astype(jnp.int32) - (width - 1), 0, max_start)
    return jax.lax.dynamic_slice(action_history, (0, start), (3, width)), start


def make_policy_all_false_capture_chunk(env, model, config: RolloutConfig):
    """Compile a policy rollout chunk that captures the first all-false mask row."""

    from mahjax_native.half_context_obs import inject_runtime_context_obs
    from mahjax_native.model import apply_policy

    observer = build_observer(env)
    observe_fn = jax.vmap(observer)
    batched_step = jax.vmap(make_step_with_autoreset_and_terminal(env))
    batch_size = int(config.batch_size)
    rollout_len = int(config.rollout_len)

    from mahjax_native.action_spec import get_action_dim

    action_dim = get_action_dim(config.env_id)

    def empty_capture():
        return {
            "found": jnp.asarray(False),
            "scan_step_index": jnp.asarray(-1, dtype=jnp.int32),
            "batch_env_index": jnp.asarray(-1, dtype=jnp.int32),
            "state_current_player": jnp.asarray(-1, dtype=jnp.int32),
            "state_terminated": jnp.asarray(False),
            "state_truncated": jnp.asarray(False),
            "raw_legal_action_mask": jnp.zeros((action_dim,), dtype=jnp.bool_),
            "current_player_legal_action_mask": jnp.zeros((action_dim,), dtype=jnp.bool_),
            "current_player_legal_count": jnp.asarray(0, dtype=jnp.int32),
            "top_level_legal_count": jnp.asarray(0, dtype=jnp.int32),
            "top_level_matches_current_player_mask": jnp.asarray(False),
            "selected_action": jnp.asarray(-1, dtype=jnp.int32),
            "previous_terminal_flag": jnp.asarray(False),
            "just_reset": jnp.asarray(False),
            "round_state_terminated_round": jnp.asarray(False),
            "round_state_round": jnp.asarray(-1, dtype=jnp.int32),
            "round_state_dummy_count": jnp.asarray(-1, dtype=jnp.int32),
            "round_state_draw_next": jnp.asarray(False),
            "round_state_last_player": jnp.asarray(-1, dtype=jnp.int32),
            "round_state_target": jnp.asarray(-1, dtype=jnp.int32),
            "round_state_next_deck_ix": jnp.asarray(-1, dtype=jnp.int32),
            "round_state_last_deck_ix": jnp.asarray(-1, dtype=jnp.int32),
            "all_players_legal_counts": jnp.zeros((4,), dtype=jnp.int32),
            "step_count": jnp.asarray(-1, dtype=jnp.int32),
            "action_history_tail_start": jnp.asarray(-1, dtype=jnp.int32),
            "action_history_tail": jnp.full((3, 13), -1, dtype=jnp.int8),
            "hand_counts": jnp.zeros((4,), dtype=jnp.int32),
            "discard_counts": jnp.zeros((4,), dtype=jnp.int32),
            "meld_counts": jnp.zeros((4,), dtype=jnp.int32),
            "riichi": jnp.zeros((4,), dtype=jnp.bool_),
            "ippatsu": jnp.zeros((4,), dtype=jnp.bool_),
            "furiten_by_pass": jnp.zeros((4,), dtype=jnp.bool_),
            "furiten_by_discard": jnp.zeros((4,), dtype=jnp.bool_),
            "previous_action_id": jnp.asarray(-1, dtype=jnp.int32),
            "previous_policy_step_index": jnp.asarray(-1, dtype=jnp.int32),
            "previous_current_player": jnp.asarray(-1, dtype=jnp.int32),
            "previous_legal_count": jnp.asarray(0, dtype=jnp.int32),
            "previous_legal_action_mask": jnp.zeros((action_dim,), dtype=jnp.bool_),
            "previous_state_terminated": jnp.asarray(False),
            "previous_state_truncated": jnp.asarray(False),
            "previous_round_state_target": jnp.asarray(-1, dtype=jnp.int32),
            "previous_round_state_draw_next": jnp.asarray(False),
            "previous_round_state_last_draw": jnp.asarray(-1, dtype=jnp.int32),
            "previous_round_state_last_player": jnp.asarray(-1, dtype=jnp.int32),
            "previous_round_state_next_deck_ix": jnp.asarray(-1, dtype=jnp.int32),
            "previous_round_state_last_deck_ix": jnp.asarray(-1, dtype=jnp.int32),
            "previous_round_state_terminated_round": jnp.asarray(False),
            "previous_round_state_is_abortive_draw_normal": jnp.asarray(False),
            "previous_round_state_kan_declared": jnp.asarray(False),
            "previous_round_state_can_after_kan": jnp.asarray(False),
            "previous_round_state_can_robbing_kan": jnp.asarray(False),
            "previous_round_state_dummy_count": jnp.asarray(-1, dtype=jnp.int32),
            "previous_all_players_legal_counts": jnp.zeros((4,), dtype=jnp.int32),
            "previous_hand_counts": jnp.zeros((4,), dtype=jnp.int32),
            "previous_discard_counts": jnp.zeros((4,), dtype=jnp.int32),
            "previous_meld_counts": jnp.zeros((4,), dtype=jnp.int32),
            "previous_riichi": jnp.zeros((4,), dtype=jnp.bool_),
            "previous_ippatsu": jnp.zeros((4,), dtype=jnp.bool_),
            "previous_furiten_by_pass": jnp.zeros((4,), dtype=jnp.bool_),
            "previous_furiten_by_discard": jnp.zeros((4,), dtype=jnp.bool_),
            "previous_action_history_tail_start": jnp.asarray(-1, dtype=jnp.int32),
            "previous_action_history_tail": jnp.full((3, 13), -1, dtype=jnp.int8),
        }

    def chunk(params, state, rng, prev_terminal):
        initial_capture = empty_capture()
        prev_action = jnp.full((batch_size,), -1, dtype=jnp.int32)
        prev_policy_step = jnp.full((batch_size,), -1, dtype=jnp.int32)

        def body(carry, step_ix):
            state, rng, prev_terminal, prev_state, prev_action, prev_policy_step, found, capture = carry
            rng, policy_rng, step_rng, reset_rng = jax.random.split(rng, 4)
            step_keys = jax.random.split(step_rng, batch_size)
            reset_keys = jax.random.split(reset_rng, batch_size)
            obs = inject_runtime_context_obs(
                observe_fn(state),
                state,
                model.config.context_feature_path_order,
            )
            legal = state.legal_action_mask.astype(jnp.bool_)
            player_legal = _current_player_legal_mask(state).astype(jnp.bool_)
            legal_count = legal.sum(axis=-1).astype(jnp.int32)
            player_legal_count = player_legal.sum(axis=-1).astype(jnp.int32)
            all_false = legal_count == 0
            action, _logp, _value, _behavior_logits = apply_policy(
                model,
                params,
                obs,
                legal,
                policy_rng,
                mode=config.mode,
                temperature=config.temperature,
            )
            first_in_step = jnp.any(all_false) & ~found
            batch_ix = jnp.argmax(all_false.astype(jnp.int32)).astype(jnp.int32)
            masks_match = jnp.all(legal[batch_ix] == player_legal[batch_ix])
            history_tail, history_tail_start = _history_tail(
                state.round_state.action_history[batch_ix],
                state.step_count[batch_ix],
            )
            previous_history_tail, previous_history_tail_start = _history_tail(
                prev_state.round_state.action_history[batch_ix],
                prev_state.step_count[batch_ix],
            )
            candidate = {
                "found": jnp.asarray(True),
                "scan_step_index": step_ix.astype(jnp.int32),
                "batch_env_index": batch_ix,
                "state_current_player": state.current_player[batch_ix].astype(jnp.int32),
                "state_terminated": state.terminated[batch_ix].astype(jnp.bool_),
                "state_truncated": state.truncated[batch_ix].astype(jnp.bool_),
                "raw_legal_action_mask": legal[batch_ix],
                "current_player_legal_action_mask": player_legal[batch_ix],
                "current_player_legal_count": player_legal_count[batch_ix],
                "top_level_legal_count": legal_count[batch_ix],
                "top_level_matches_current_player_mask": masks_match,
                "selected_action": action[batch_ix].astype(jnp.int32),
                "previous_terminal_flag": prev_terminal[batch_ix].astype(jnp.bool_),
                "just_reset": prev_terminal[batch_ix].astype(jnp.bool_),
                "round_state_terminated_round": state.round_state.terminated_round[batch_ix].astype(jnp.bool_),
                "round_state_round": state.round_state.round[batch_ix].astype(jnp.int32),
                "round_state_dummy_count": state.round_state.dummy_count[batch_ix].astype(jnp.int32),
                "round_state_draw_next": state.round_state.draw_next[batch_ix].astype(jnp.bool_),
                "round_state_last_player": state.round_state.last_player[batch_ix].astype(jnp.int32),
                "round_state_target": state.round_state.target[batch_ix].astype(jnp.int32),
                "round_state_next_deck_ix": state.round_state.next_deck_ix[batch_ix].astype(jnp.int32),
                "round_state_last_deck_ix": state.round_state.last_deck_ix[batch_ix].astype(jnp.int32),
                "all_players_legal_counts": state.players.legal_action_mask[batch_ix].sum(axis=-1).astype(jnp.int32),
                "step_count": state.step_count[batch_ix].astype(jnp.int32),
                "action_history_tail_start": history_tail_start,
                "action_history_tail": history_tail,
                "hand_counts": state.players.hand_counts[batch_ix].astype(jnp.int32),
                "discard_counts": state.players.discard_counts[batch_ix].astype(jnp.int32),
                "meld_counts": state.players.meld_counts[batch_ix].astype(jnp.int32),
                "riichi": state.players.riichi[batch_ix].astype(jnp.bool_),
                "ippatsu": state.players.ippatsu[batch_ix].astype(jnp.bool_),
                "furiten_by_pass": state.players.furiten_by_pass[batch_ix].astype(jnp.bool_),
                "furiten_by_discard": state.players.furiten_by_discard[batch_ix].astype(jnp.bool_),
                "previous_action_id": prev_action[batch_ix].astype(jnp.int32),
                "previous_policy_step_index": prev_policy_step[batch_ix].astype(jnp.int32),
                "previous_current_player": prev_state.current_player[batch_ix].astype(jnp.int32),
                "previous_legal_count": prev_state.legal_action_mask[batch_ix].sum().astype(jnp.int32),
                "previous_legal_action_mask": prev_state.legal_action_mask[batch_ix].astype(jnp.bool_),
                "previous_state_terminated": prev_state.terminated[batch_ix].astype(jnp.bool_),
                "previous_state_truncated": prev_state.truncated[batch_ix].astype(jnp.bool_),
                "previous_round_state_target": prev_state.round_state.target[batch_ix].astype(jnp.int32),
                "previous_round_state_draw_next": prev_state.round_state.draw_next[batch_ix].astype(jnp.bool_),
                "previous_round_state_last_draw": prev_state.round_state.last_draw[batch_ix].astype(jnp.int32),
                "previous_round_state_last_player": prev_state.round_state.last_player[batch_ix].astype(jnp.int32),
                "previous_round_state_next_deck_ix": prev_state.round_state.next_deck_ix[batch_ix].astype(jnp.int32),
                "previous_round_state_last_deck_ix": prev_state.round_state.last_deck_ix[batch_ix].astype(jnp.int32),
                "previous_round_state_terminated_round": prev_state.round_state.terminated_round[batch_ix].astype(jnp.bool_),
                "previous_round_state_is_abortive_draw_normal": prev_state.round_state.is_abortive_draw_normal[batch_ix].astype(jnp.bool_),
                "previous_round_state_kan_declared": prev_state.round_state.kan_declared[batch_ix].astype(jnp.bool_),
                "previous_round_state_can_after_kan": prev_state.round_state.can_after_kan[batch_ix].astype(jnp.bool_),
                "previous_round_state_can_robbing_kan": prev_state.round_state.can_robbing_kan[batch_ix].astype(jnp.bool_),
                "previous_round_state_dummy_count": prev_state.round_state.dummy_count[batch_ix].astype(jnp.int32),
                "previous_all_players_legal_counts": prev_state.players.legal_action_mask[batch_ix].sum(axis=-1).astype(jnp.int32),
                "previous_hand_counts": prev_state.players.hand_counts[batch_ix].astype(jnp.int32),
                "previous_discard_counts": prev_state.players.discard_counts[batch_ix].astype(jnp.int32),
                "previous_meld_counts": prev_state.players.meld_counts[batch_ix].astype(jnp.int32),
                "previous_riichi": prev_state.players.riichi[batch_ix].astype(jnp.bool_),
                "previous_ippatsu": prev_state.players.ippatsu[batch_ix].astype(jnp.bool_),
                "previous_furiten_by_pass": prev_state.players.furiten_by_pass[batch_ix].astype(jnp.bool_),
                "previous_furiten_by_discard": prev_state.players.furiten_by_discard[batch_ix].astype(jnp.bool_),
                "previous_action_history_tail_start": previous_history_tail_start,
                "previous_action_history_tail": previous_history_tail,
            }

            next_capture = tree_where(first_in_step, candidate, capture)
            next_state, terminal = batched_step(state, action, step_keys, reset_keys)
            return (
                next_state,
                rng,
                terminal,
                state,
                action,
                jnp.full((batch_size,), step_ix, dtype=jnp.int32),
                found | first_in_step,
                next_capture,
            ), None

        (next_state, next_rng, next_prev_terminal, _prev_state, _prev_action, _prev_policy_step, found, capture), _ = jax.lax.scan(
            body,
            (
                state,
                rng,
                prev_terminal,
                state,
                prev_action,
                prev_policy_step,
                jnp.asarray(False),
                initial_capture,
            ),
            jnp.arange(rollout_len, dtype=jnp.int32),
            length=rollout_len,
        )
        del found, _prev_state, _prev_action, _prev_policy_step
        return (next_state, next_rng, next_prev_terminal), capture

    return jax.jit(chunk)
