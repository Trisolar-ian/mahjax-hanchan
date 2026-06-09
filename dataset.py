from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import jax
import jax.numpy as jnp
import numpy as np

from mahjax_native.action_spec import decode_action, get_action_dim
from mahjax_native.rollout import next_round_style_report

ACTION_SPEC_VERSION = "mahjax_native_action_spec_v1"

WINDOW_TYPES = {
    "self_turn": 0,
    "reaction": 1,
    "terminal_or_special": 2,
}
WINDOW_TYPE_NAMES = {value: key for key, value in WINDOW_TYPES.items()}

ACTION_FAMILIES = {
    "discard": 0,
    "tsumogiri": 1,
    "riichi": 2,
    "chi": 3,
    "pon": 4,
    "kan": 5,
    "ron": 6,
    "tsumo": 7,
    "pass": 8,
    "kyuushu": 9,
    "ryukyoku": 9,
    "dummy": 10,
}
ACTION_FAMILY_NAMES = {
    0: "discard",
    1: "tsumogiri",
    2: "riichi",
    3: "chi",
    4: "pon",
    5: "kan",
    6: "ron",
    7: "tsumo",
    8: "pass",
    9: "kyuushu",
    10: "dummy",
}


@dataclass(frozen=True)
class NativeDecisionRow:
    decision_id: int
    run_id: str
    game_id: int
    kyoku_index: int
    step_index: int
    event_index: int
    actor: int
    seat: int
    relative_seat: int
    dealer: int
    teacher_action_id: int
    mahjax_action_id: int
    legal_mask: np.ndarray
    obs: dict[str, np.ndarray]
    source: int = 0
    context: dict[str, Any] | None = None


CONTEXT_FIELDS: dict[str, tuple[Any, Any]] = {
    "round_index": (np.int16, -1),
    "honba_count": (np.int16, -1),
    "kyotaku_count": (np.int16, -1),
    "actor_score": (np.float32, np.nan),
    "actor_rank": (np.float32, np.nan),
    "score_gap_to_next": (np.float32, np.nan),
    "opponent_riichi": (np.int8, -1),
}


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected object row")
            rows.append(row)
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def flatten_obs_to_numpy(obs: Any) -> dict[str, np.ndarray]:
    leaves = jax.tree_util.tree_flatten_with_path(obs)[0]
    flat: dict[str, np.ndarray] = {}
    for path, leaf in leaves:
        parts: list[str] = []
        for key in path:
            name = getattr(key, "name", None)
            idx = getattr(key, "idx", None)
            key_value = getattr(key, "key", None)
            if name is not None:
                parts.append(str(name))
            elif idx is not None:
                parts.append(str(idx))
            elif key_value is not None:
                parts.append(str(key_value))
            else:
                parts.append(str(key))
        flat[".".join(parts) if parts else "<root>"] = np.asarray(jax.device_get(leaf))
    return flat


def obs_schema_hash_from_flat(flat_obs: dict[str, np.ndarray]) -> str:
    payload = [
        {"path": key, "shape": list(value.shape), "dtype": str(value.dtype)}
        for key, value in sorted(flat_obs.items())
    ]
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def legal_mask_hash(legal_mask: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(legal_mask, dtype=np.bool_).tobytes()).hexdigest()


def _is_reaction_call_spec(env_id: str, action_id: int) -> bool:
    spec = decode_action(env_id, int(action_id))
    return spec.family in {"chi", "pon"} or (spec.family == "kan" and spec.variant == "open")


def classify_window_and_family(env_id: str, action_id: int, legal_mask: np.ndarray) -> tuple[int, int]:
    spec = decode_action(env_id, int(action_id))
    family_name = "kyuushu" if spec.family == "ryukyoku" else spec.family
    family = ACTION_FAMILIES.get(family_name, ACTION_FAMILIES["dummy"])
    legal_ids = np.flatnonzero(np.asarray(legal_mask, dtype=np.bool_))
    legal_specs = [decode_action(env_id, int(idx)) for idx in legal_ids]
    legal_families = {spec.family for spec in legal_specs}
    legal_has_reaction_call = any(
        legal_spec.family in {"chi", "pon"} or (legal_spec.family == "kan" and legal_spec.variant == "open")
        for legal_spec in legal_specs
    )
    if legal_has_reaction_call or {"ron", "pass"} & legal_families:
        window = WINDOW_TYPES["reaction"]
    elif _is_reaction_call_spec(env_id, int(action_id)):
        window = WINDOW_TYPES["reaction"]
    elif spec.family in {"ron", "pass"}:
        window = WINDOW_TYPES["reaction"]
    elif spec.family in {"dummy"}:
        window = WINDOW_TYPES["terminal_or_special"]
    else:
        window = WINDOW_TYPES["self_turn"]
    return window, family


def row_feature_flags(env_id: str, legal_mask: np.ndarray) -> dict[str, Any]:
    legal_ids = np.flatnonzero(np.asarray(legal_mask, dtype=np.bool_))
    specs = [decode_action(env_id, int(idx)) for idx in legal_ids]
    families = {spec.family for spec in specs}
    return {
        "legal_has_call": any(
            spec.family in {"chi", "pon"} or (spec.family == "kan" and spec.variant == "open")
            for spec in specs
        ),
        "legal_has_pass": bool("pass" in families),
        "legal_has_riichi": bool("riichi" in families),
        "legal_has_agari": bool({"ron", "tsumo"} & families),
        "legal_has_kan": bool("kan" in families),
        "num_legal_actions": int(len(legal_ids)),
    }


def validate_decision_row(env_id: str, row: NativeDecisionRow) -> dict[str, Any] | None:
    action_dim = get_action_dim(env_id)
    legal = np.asarray(row.legal_mask, dtype=np.bool_)
    if legal.shape != (action_dim,):
        return {"reason": "bad_legal_mask_shape", "shape": list(legal.shape), "decision_id": row.decision_id}
    if int(legal.sum()) == 0:
        return {"reason": "all_false_mask", "decision_id": row.decision_id}
    if row.teacher_action_id != row.mahjax_action_id:
        return {"reason": "action_id_mismatch", "decision_id": row.decision_id}
    if not 0 <= int(row.teacher_action_id) < action_dim:
        return {"reason": "action_id_out_of_range", "action_id": row.teacher_action_id, "decision_id": row.decision_id}
    if not bool(legal[int(row.teacher_action_id)]):
        return {
            "reason": "illegal_label",
            "action_id": int(row.teacher_action_id),
            "legal_ids": np.flatnonzero(legal).astype(int).tolist(),
            "decision_id": row.decision_id,
        }
    if not 0 <= int(row.actor) <= 3:
        return {"reason": "bad_actor", "actor": int(row.actor), "decision_id": row.decision_id}
    return None


def invalid_active_state(state, *, expected_shapes: Any | None = None) -> dict[str, Any] | None:
    terminated = bool(jnp.asarray(state.terminated | state.truncated).item())
    current_player = int(jnp.asarray(state.current_player).item())
    if current_player < 0 or current_player > 3:
        return {"reason": "invalid_current_player", "current_player": current_player}
    leaves = jax.tree_util.tree_leaves(state)
    for index, leaf in enumerate(leaves):
        arr = jnp.asarray(leaf)
        if jnp.issubdtype(arr.dtype, jnp.floating) and bool(jnp.any(~jnp.isfinite(arr))):
            return {"reason": "non_finite_state_leaf", "leaf_index": index}
    if hasattr(state, "round_state") and hasattr(state.round_state, "score"):
        score = jnp.asarray(state.round_state.score)
        if bool(jnp.any(~jnp.isfinite(score))):
            return {"reason": "non_finite_scores"}
    if not terminated:
        legal = jnp.asarray(state.legal_action_mask).astype(jnp.bool_)
        if int(jnp.sum(legal)) == 0:
            return {"reason": "active_all_false_legal_mask"}
    if expected_shapes is not None:
        shapes = jax.tree_util.tree_map(lambda leaf: tuple(jnp.asarray(leaf).shape), state)
        if shapes != expected_shapes:
            return {"reason": "state_shape_drift"}
    return None


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
    except Exception:
        return ""


class ShardWriter:
    def __init__(
        self,
        out_dir: str | Path,
        *,
        env_id: str = "red_mahjong",
        source: str = "bridge_run",
        shard_size: int = 50_000,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.env_id = env_id
        self.source = source
        self.shard_size = int(shard_size)
        self.rows: list[dict[str, Any]] = []
        self.shards: list[dict[str, Any]] = []
        self.rejects: list[dict[str, Any]] = []
        self.obs_schema_hash = ""
        self.window_hist: Counter[str] = Counter()
        self.family_hist: Counter[str] = Counter()
        self.illegal_label_count = 0
        self.all_false_mask_count = 0
        self.num_rows = 0

    def add(self, row: NativeDecisionRow) -> None:
        reject = validate_decision_row(self.env_id, row)
        if reject is not None:
            self.rejects.append(reject)
            if reject["reason"] == "illegal_label":
                self.illegal_label_count += 1
            if reject["reason"] == "all_false_mask":
                self.all_false_mask_count += 1
            return
        obs_hash = obs_schema_hash_from_flat(row.obs)
        if not self.obs_schema_hash:
            self.obs_schema_hash = obs_hash
        elif obs_hash != self.obs_schema_hash:
            self.rejects.append({"reason": "obs_schema_hash_mismatch", "decision_id": row.decision_id})
            return
        window, family = classify_window_and_family(self.env_id, row.teacher_action_id, row.legal_mask)
        flags = row_feature_flags(self.env_id, row.legal_mask)
        packed = {
            "obs": row.obs,
            "legal_mask": np.asarray(row.legal_mask, dtype=np.bool_),
            "action_id": np.int16(row.teacher_action_id),
            "window_type": np.int8(window),
            "selected_action_family": np.int8(family),
            "source": np.int8(row.source),
            "actor": np.int8(row.actor),
            "seat": np.int8(row.seat),
            "relative_seat": np.int8(row.relative_seat),
            "dealer": np.int8(row.dealer),
            "game_id": np.int64(row.game_id),
            "run_id_index": np.int32(0),
            "kyoku_index": np.int16(row.kyoku_index),
            "step_index": np.int32(row.step_index),
            "event_index": np.int32(row.event_index),
            **{key: np.asarray(value) for key, value in flags.items()},
        }
        context = row.context or {}
        for key, (dtype, default) in CONTEXT_FIELDS.items():
            packed[key] = np.asarray(context.get(key, default), dtype=dtype)
        self.rows.append(packed)
        self.num_rows += 1
        self.window_hist[WINDOW_TYPE_NAMES[window]] += 1
        self.family_hist[ACTION_FAMILY_NAMES[family]] += 1
        if len(self.rows) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.rows:
            return
        shard_index = len(self.shards)
        shard_name = f"shard_{shard_index:06d}.npz"
        arrays: dict[str, np.ndarray] = {}
        obs_keys = sorted(self.rows[0]["obs"].keys())
        for key in obs_keys:
            arrays[f"obs__{key}"] = np.stack([np.asarray(row["obs"][key]) for row in self.rows], axis=0)
        for key in [
            "legal_mask",
            "action_id",
            "window_type",
            "selected_action_family",
            "source",
            "actor",
            "seat",
            "relative_seat",
            "dealer",
            "game_id",
            "run_id_index",
            "kyoku_index",
            "step_index",
            "event_index",
            "legal_has_call",
            "legal_has_pass",
            "legal_has_riichi",
            "legal_has_agari",
            "legal_has_kan",
            "num_legal_actions",
            *CONTEXT_FIELDS.keys(),
        ]:
            arrays[key] = np.asarray([row[key] for row in self.rows])
        for key, value in arrays.items():
            if value.dtype == np.dtype("O"):
                raise ValueError(f"{key} would be written with object dtype")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.out_dir / shard_name, **arrays)
        self.shards.append({"path": shard_name, "num_rows": len(self.rows)})
        self.rows = []

    def finish(self, *, extra_manifest: dict[str, Any] | None = None) -> dict[str, Any]:
        self.flush()
        if self.rejects:
            write_jsonl(self.out_dir / "rejects.jsonl", self.rejects)
        manifest = {
            "source": self.source,
            "env": self.env_id,
            "round_mode": "unknown",
            "observe_type": "dict",
            "next_round_style": "auto",
            **next_round_style_report("auto"),
            "action_dim": get_action_dim(self.env_id),
            "num_rows": self.num_rows,
            "num_shards": len(self.shards),
            "illegal_label_count": self.illegal_label_count,
            "all_false_mask_count": self.all_false_mask_count,
            "window_type_histogram": dict(sorted(self.window_hist.items())),
            "selected_action_family_histogram": dict(sorted(self.family_hist.items())),
            "mahjax_commit": "",
            "project_git_commit": _git_commit(),
            "mortal_checkpoint": "",
            "teacher_mode": "argmax",
            "teacher_temperature": 0.0,
            "bridge_run_id": "",
            "obs_schema_hash": self.obs_schema_hash,
            "action_spec_version": ACTION_SPEC_VERSION,
            "chi_no_discardable_call_fix": True,
            "train_split_game_ids": "",
            "val_split_game_ids": "",
            "shards": self.shards,
        }
        if extra_manifest:
            manifest.update(extra_manifest)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return manifest


def load_manifest(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected manifest object")
    return payload


def load_shards(manifest_path: str | Path, *, split: str | None = None) -> dict[str, np.ndarray]:
    manifest_path = Path(manifest_path)
    manifest = load_manifest(manifest_path)
    base = manifest_path.parent
    chunks: dict[str, list[np.ndarray]] = {}
    for shard in manifest.get("shards", []):
        path = base / shard["path"]
        with np.load(path) as data:
            for key in data.files:
                chunks.setdefault(key, []).append(np.asarray(data[key]))
    arrays = {key: np.concatenate(values, axis=0) for key, values in chunks.items()}
    if split in {"train", "val"} and f"{split}_indices" in manifest:
        indices = np.asarray(manifest[f"{split}_indices"], dtype=np.int64)
        arrays = {key: value[indices] for key, value in arrays.items()}
    return arrays


def arrays_to_obs(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {key.removeprefix("obs__"): value for key, value in arrays.items() if key.startswith("obs__")}
