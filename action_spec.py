from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np

from mahjax_native._local import ensure_local_mahjax_on_path

ensure_local_mahjax_on_path()

ActionFamily: TypeAlias = Literal[
    "discard",
    "kan",
    "tsumogiri",
    "riichi",
    "tsumo",
    "ron",
    "pon",
    "chi",
    "pass",
    "ryukyoku",
    "dummy",
]


@dataclass(frozen=True)
class ActionSpec:
    """State-free action-id descriptor.

    This round-trips action ids losslessly, but reaction calls are not semantically
    complete from the id alone. Use ActionInstance/decode_action_with_state for
    future audit code that needs target tile or consumed tile information.
    """

    action_id: int
    family: ActionFamily
    variant: str | None = None
    tile: int | None = None


@dataclass(frozen=True)
class ActionInstance:
    """State-aware action descriptor placeholder for dataset/debug/audit work."""

    action_id: int
    family: ActionFamily
    actor: int
    target_tile: int | None = None
    consumed: tuple[int, ...] = ()
    variant: str | None = None


def get_action_cls(env_id: str):
    if env_id == "red_mahjong":
        from mahjax.red_mahjong.action import Action

        return Action
    if env_id == "no_red_mahjong":
        from mahjax.no_red_mahjong.action import Action

        return Action
    raise ValueError(f"unsupported env_id: {env_id!r}")


def get_action_dim(env_id: str) -> int:
    return int(get_action_cls(env_id).NUM_ACTION)


def _discard_count(env_id: str) -> int:
    return 37 if env_id == "red_mahjong" else 34


def decode_action(env_id: str, action_id: int) -> ActionSpec:
    action = get_action_cls(env_id)
    action_id = int(action_id)
    if action_id < 0 or action_id >= int(action.NUM_ACTION):
        raise ValueError(f"action_id {action_id} outside [0, {int(action.NUM_ACTION)})")

    discard_count = _discard_count(env_id)
    if action_id < discard_count:
        return ActionSpec(action_id, "discard", tile=action_id)
    if action_id < int(action.TSUMOGIRI):
        return ActionSpec(action_id, "kan", variant="self", tile=action_id - discard_count)

    by_id = {
        int(action.TSUMOGIRI): ActionSpec(action_id, "tsumogiri"),
        int(action.RIICHI): ActionSpec(action_id, "riichi"),
        int(action.TSUMO): ActionSpec(action_id, "tsumo"),
        int(action.RON): ActionSpec(action_id, "ron"),
        int(action.PON): ActionSpec(action_id, "pon"),
        int(action.OPEN_KAN): ActionSpec(action_id, "kan", variant="open"),
        int(action.PASS): ActionSpec(action_id, "pass"),
        int(action.DUMMY): ActionSpec(action_id, "dummy"),
    }
    if env_id == "red_mahjong":
        by_id.update(
            {
                int(action.PON_RED): ActionSpec(action_id, "pon", variant="red"),
                int(action.CHI_L): ActionSpec(action_id, "chi", variant="left"),
                int(action.CHI_L_RED): ActionSpec(action_id, "chi", variant="left_red"),
                int(action.CHI_M): ActionSpec(action_id, "chi", variant="middle"),
                int(action.CHI_M_RED): ActionSpec(action_id, "chi", variant="middle_red"),
                int(action.CHI_R): ActionSpec(action_id, "chi", variant="right"),
                int(action.CHI_R_RED): ActionSpec(action_id, "chi", variant="right_red"),
                int(action.KYUUSHU): ActionSpec(action_id, "ryukyoku", variant="kyuushu"),
            }
        )
    else:
        by_id.update(
            {
                int(action.CHI_L): ActionSpec(action_id, "chi", variant="left"),
                int(action.CHI_M): ActionSpec(action_id, "chi", variant="middle"),
                int(action.CHI_R): ActionSpec(action_id, "chi", variant="right"),
            }
        )
    return by_id[action_id]


def encode_action(env_id: str, spec: ActionSpec) -> int:
    decoded = decode_action(env_id, spec.action_id)
    if decoded != spec:
        raise ValueError(f"spec does not match decoded action: {spec!r} != {decoded!r}")
    return int(spec.action_id)


def validate_legal_mask_shape(env_id: str, legal_mask) -> None:
    arr = np.asarray(legal_mask)
    action_dim = get_action_dim(env_id)
    if arr.ndim not in (1, 2) or arr.shape[-1] != action_dim:
        raise ValueError(
            f"legal_mask must have shape [A] or [B,A] with A={action_dim}; got {arr.shape}"
        )


def legal_action_ids(legal_mask) -> list[int] | list[list[int]]:
    arr = np.asarray(legal_mask, dtype=bool)
    if arr.ndim == 1:
        return np.flatnonzero(arr).astype(int).tolist()
    if arr.ndim == 2:
        return [np.flatnonzero(row).astype(int).tolist() for row in arr]
    raise ValueError(f"legal_mask must be rank 1 or 2; got rank {arr.ndim}")


def legal_action_specs(
    env_id: str, legal_mask, actor: int | None = None
) -> list[ActionSpec] | list[list[ActionSpec]]:
    del actor
    validate_legal_mask_shape(env_id, legal_mask)
    ids = legal_action_ids(legal_mask)
    if ids and isinstance(ids[0], list):
        return [[decode_action(env_id, action_id) for action_id in row] for row in ids]  # type: ignore[index]
    return [decode_action(env_id, action_id) for action_id in ids]  # type: ignore[arg-type]


def decode_action_with_state(env_id: str, state, action_id: int) -> ActionInstance:
    del env_id, state, action_id
    raise NotImplementedError("state-aware action decode is reserved for dataset/audit tasks")
