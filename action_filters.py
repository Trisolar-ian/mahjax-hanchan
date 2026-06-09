from __future__ import annotations

from typing import Literal

import jax.numpy as jnp

from mahjax_native.action_spec import decode_action, get_action_dim


ActionFilterName = Literal["none", "no_riichi", "no_kan", "no_riichi_kan"]


def action_filter_allowed_mask(env_id: str, action_filter: ActionFilterName):
    action_dim = get_action_dim(env_id)
    allowed = []
    for action_id in range(action_dim):
        spec = decode_action(env_id, action_id)
        blocked = False
        if action_filter in {"no_riichi", "no_riichi_kan"} and spec.family == "riichi":
            blocked = True
        if action_filter in {"no_kan", "no_riichi_kan"} and spec.family == "kan":
            blocked = True
        allowed.append(not blocked)
    if action_filter not in {"none", "no_riichi", "no_kan", "no_riichi_kan"}:
        raise ValueError(f"unsupported action filter: {action_filter!r}")
    return jnp.asarray(allowed, dtype=jnp.bool_)


def apply_action_filter_to_legal_mask(legal, allowed_mask):
    filtered = legal & allowed_mask[None, :]
    has_filtered_legal = jnp.any(filtered, axis=-1)
    effective = jnp.where(has_filtered_legal[:, None], filtered, legal)
    changed = jnp.any(effective != legal, axis=-1)
    return effective, changed
