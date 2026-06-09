from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mahjax_native.dataset import (
    NativeDecisionRow,
    ShardWriter,
    flatten_obs_to_numpy,
    invalid_active_state,
    read_jsonl,
)
from mahjax_native.half_context_obs import CONTEXT_OBS_VERSION, materialize_half_context_obs_dataset
from mahjax_native.obs import build_observer
from mahjax_native.rollout import make_env
from mahjax_native.rollout import next_round_style_report, normalize_next_round_style


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _labels_by_game(labels: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in labels:
        game_id = int(row.get("game", row.get("game_id", 0)))
        grouped.setdefault(game_id, []).append(row)
    for rows in grouped.values():
        rows.sort(key=lambda row: int(row.get("step", row.get("step_index", 0))))
    return grouped


def _trace_actions_by_game(run_path: Path) -> tuple[dict[int, dict[int, int]], dict[int, dict[str, int]]]:
    trace_path = run_path / "trace.jsonl"
    if not trace_path.exists():
        return {}, {}
    traces: dict[int, dict[int, int]] = {}
    game_meta: dict[int, dict[str, int]] = {}
    for row in read_jsonl(trace_path):
        if row.get("type") != "step" or "action_id" not in row:
            continue
        game_id = int(row.get("game", row.get("game_id", 0)))
        step = int(row.get("step", row.get("step_index", 0)))
        traces.setdefault(game_id, {})[step] = int(row["action_id"])
        if game_id not in game_meta and "init_batch_seed" in row and "init_num_envs" in row and "env" in row:
            game_meta[game_id] = {
                "init_batch_seed": int(row["init_batch_seed"]),
                "init_num_envs": int(row["init_num_envs"]),
                "env": int(row["env"]),
            }
    return traces, game_meta


def _init_state_for_game(env, *, base_seed: int, game_id: int, game_meta: dict[int, dict[str, int]]):
    meta = game_meta.get(game_id)
    if meta is None:
        return env.init(jax.random.PRNGKey(base_seed + int(game_id)))
    keys = jax.random.split(jax.random.PRNGKey(meta["init_batch_seed"]), meta["init_num_envs"])
    return env.init(keys[meta["env"]])


def _label_action_id(row: dict[str, Any]) -> int:
    if "mahjax_action_id" in row:
        return int(row["mahjax_action_id"])
    if "teacher_action_id" in row:
        return int(row["teacher_action_id"])
    return int(row["action_id"])


def _label_actor(row: dict[str, Any], state) -> int:
    if "actor" in row:
        return int(row["actor"])
    if "seat" in row:
        return int(row["seat"])
    return int(state.current_player)


def _decision_context(state, actor: int) -> dict[str, Any]:
    scores = np.asarray(jax.device_get(state.round_state.score), dtype=np.float32) * 100.0
    actor_score = float(scores[int(actor)])
    higher = int(np.sum(scores > actor_score))
    equal = int(np.sum(scores == actor_score))
    actor_rank = 1.0 + higher + (equal - 1) / 2.0
    above = scores[scores > actor_score]
    if above.size:
        score_gap = float(np.min(above) - actor_score)
    else:
        others = np.delete(scores, int(actor))
        score_gap = float(actor_score - np.max(others)) if others.size else 0.0
    riichi = np.asarray(jax.device_get(state.players.riichi), dtype=np.bool_)
    opponent_riichi = bool(np.any(np.delete(riichi, int(actor)))) if riichi.shape[0] == 4 else False
    return {
        "round_index": int(jax.device_get(state.round_state.round)),
        "honba_count": int(jax.device_get(state.round_state.honba)),
        "kyotaku_count": int(jax.device_get(state.round_state.kyotaku)),
        "actor_score": actor_score,
        "actor_rank": actor_rank,
        "score_gap_to_next": score_gap,
        "opponent_riichi": int(opponent_riichi),
    }


def collect_bridge_run_dataset(
    *,
    run_dir: str | Path,
    labels_path: str | Path | None,
    out_dir: str | Path,
    env_id: str = "red_mahjong",
    round_mode: str | None = None,
    shard_size: int = 50_000,
    max_rows: int | None = None,
    val_ratio: float = 0.05,
    split_key: str = "game_id",
    seed: int | None = None,
    include_context_obs: bool = False,
    context_obs_version: str = CONTEXT_OBS_VERSION,
    workers: int = 1,
) -> dict[str, Any]:
    if int(workers) != 1:
        raise NotImplementedError(
            "collect_bridge_run_dataset internal workers are not implemented; "
            "run multiple conversion processes with BLAS/JAX thread limits and merge manifests instead"
        )
    run_path = Path(run_dir)
    labels_file = Path(labels_path) if labels_path else run_path / "mortal_action_labels.jsonl"
    labels = read_jsonl(labels_file)
    summary = _read_json(run_path / "summary.json")
    config_json = _read_json(run_path / "config.json")
    round_mode = round_mode or str(summary.get("round_mode") or config_json.get("round_mode") or "single")
    next_round_style = str(
        summary.get("next_round_style_requested")
        or config_json.get("next_round_style_requested")
        or summary.get("next_round_style")
        or config_json.get("next_round_style")
        or ("dummy_share" if summary.get("mode") == "mahjax_mortal20m_batched" else "auto")
    )
    base_seed = int(seed if seed is not None else config_json.get("seed", summary.get("seed", 0)) or 0)

    env = make_env(env_id, round_mode, "dict", next_round_style=normalize_next_round_style(next_round_style))
    observe = build_observer(env)
    step_fn = jax.jit(env.step)
    writer = ShardWriter(out_dir, env_id=env_id, source="bridge_run", shard_size=shard_size)
    rejects: list[dict[str, Any]] = []
    decision_id = 0
    grouped = _labels_by_game(labels)
    trace_actions, game_meta = _trace_actions_by_game(run_path)
    accepted_game_ids: set[int] = set()

    for game_id, rows in sorted(grouped.items()):
        state = _init_state_for_game(env, base_seed=base_seed, game_id=game_id, game_meta=game_meta)
        expected_shapes = jax.tree_util.tree_map(lambda leaf: tuple(jnp.asarray(leaf).shape), state)
        expected_step = 0
        for row in rows:
            if max_rows is not None and writer.num_rows >= int(max_rows):
                break
            step = int(row.get("step", row.get("step_index", expected_step)))
            while expected_step < step:
                gap_action = trace_actions.get(game_id, {}).get(expected_step)
                if gap_action is None:
                    rejects.append(
                        {
                            "reason": "missing_trace_action_for_unlabeled_step",
                            "game_id": game_id,
                            "expected_step": expected_step,
                            "label_step": step,
                        }
                    )
                    break
                legal = np.asarray(jax.device_get(state.legal_action_mask), dtype=np.bool_)
                if not (0 <= gap_action < legal.shape[0] and bool(legal[gap_action])):
                    rejects.append(
                        {
                            "reason": "illegal_trace_gap_action",
                            "game_id": game_id,
                            "step": expected_step,
                            "action_id": gap_action,
                            "legal_ids": np.flatnonzero(legal).astype(int).tolist(),
                        }
                    )
                    break
                state = step_fn(state, jnp.int32(gap_action))
                invalid = invalid_active_state(state, expected_shapes=expected_shapes)
                if invalid is not None:
                    rejects.append({**invalid, "game_id": game_id, "step": expected_step, "action_id": gap_action})
                    break
                expected_step += 1
            if rejects and rejects[-1].get("game_id") == game_id and rejects[-1].get("label_step") == step:
                break
            if step != expected_step:
                rejects.append(
                    {
                        "reason": "non_contiguous_bridge_steps",
                        "game_id": game_id,
                        "expected_step": expected_step,
                        "label_step": step,
                    }
                )
                break
            legal = np.asarray(jax.device_get(state.legal_action_mask), dtype=np.bool_)
            current_player_legal = np.asarray(
                jax.device_get(state.players.legal_action_mask[int(state.current_player)]),
                dtype=np.bool_,
            )
            if not np.array_equal(legal, current_player_legal):
                rejects.append(
                    {
                        "reason": "top_level_legal_mask_mismatch",
                        "game_id": game_id,
                        "step": step,
                        "actor": int(state.current_player),
                    }
                )
                break
            action_id = _label_action_id(row)
            actor = _label_actor(row, state)
            if actor != int(state.current_player):
                rejects.append(
                    {
                        "reason": "actor_mismatch",
                        "game_id": game_id,
                        "step": step,
                        "label_actor": actor,
                        "state_current_player": int(state.current_player),
                    }
                )
                break
            obs = flatten_obs_to_numpy(observe(state))
            dealer = int(getattr(state.round_state, "oya", getattr(state.round_state, "dealer", 0)))
            if 0 <= action_id < legal.shape[0] and bool(legal[action_id]):
                next_state = step_fn(state, jnp.int32(action_id))
                invalid = invalid_active_state(next_state, expected_shapes=expected_shapes)
                if invalid is not None:
                    rejects.append(
                        {
                            **invalid,
                            "game_id": game_id,
                            "step": step,
                            "action_id": action_id,
                        }
                    )
                    break
            else:
                rejects.append(
                    {
                        "reason": "cannot_replay_illegal_label",
                        "game_id": game_id,
                        "step": step,
                        "action_id": action_id,
                        "legal_ids": np.flatnonzero(legal).astype(int).tolist(),
                    }
                )
                break
            native_row = NativeDecisionRow(
                decision_id=decision_id,
                run_id=str(run_path),
                game_id=game_id,
                kyoku_index=int(getattr(state.round_state, "round", 0)),
                step_index=step,
                event_index=int(row.get("event_index", -1)),
                actor=actor,
                seat=int(row.get("seat", actor)),
                relative_seat=0,
                dealer=dealer,
                teacher_action_id=action_id,
                mahjax_action_id=action_id,
                legal_mask=legal,
                obs=obs,
                context=_decision_context(state, actor),
            )
            writer.add(native_row)
            if writer.num_rows > decision_id:
                accepted_game_ids.add(game_id)
            decision_id += 1
            state = next_state
            expected_step += 1
        if max_rows is not None and writer.num_rows >= int(max_rows):
            break

    game_ids = sorted(accepted_game_ids)
    val_count = int(round(len(game_ids) * float(val_ratio))) if game_ids else 0
    if val_ratio > 0 and len(game_ids) > 1:
        val_count = max(1, val_count)
    val_games = set(game_ids[-val_count:]) if val_count else set()
    train_games = [gid for gid in game_ids if gid not in val_games]
    train_hanchan = set(train_games)
    val_hanchan = set(val_games)
    hanchan_overlap = train_hanchan & val_hanchan
    total_hanchan = int(summary.get("num_envs", 0) or 0) * int(summary.get("num_batches", 0) or 0)
    completed_hanchan = int(summary.get("terminated_count", 0) or 0)
    truncated_hanchan = int(summary.get("truncated_count", 0) or 0)
    incomplete_hanchan = max(0, total_hanchan - completed_hanchan - truncated_hanchan) if total_hanchan else 0
    all_accepted_games_completed = bool(game_ids) and completed_hanchan >= len(game_ids) and incomplete_hanchan == 0
    manifest = writer.finish(
        extra_manifest={
            "round_mode": round_mode,
            "next_round_style": next_round_style_report(next_round_style)["next_round_style_resolved"],
            **next_round_style_report(next_round_style),
            "bridge_run_id": str(run_path),
            "source_label_path": str(labels_file),
            "num_games": len(game_ids),
            "num_completed_hanchan": completed_hanchan,
            "num_incomplete_hanchan": incomplete_hanchan,
            "num_truncated_hanchan": truncated_hanchan,
            "rows_from_completed_hanchan": writer.num_rows if all_accepted_games_completed else None,
            "rows_from_incomplete_hanchan": 0 if all_accepted_games_completed else None,
            "used_for_bc_rows": writer.num_rows,
            "used_for_terminal_stats": 0,
            "used_for_reward_training": 0,
            "terminal_accounting_schema_version": "none_bc_actions_only",
            "teacher_action_in_legal_rate": (
                (writer.num_rows - writer.illegal_label_count) / writer.num_rows if writer.num_rows else None
            ),
            "split_unit": "hanchan_id",
            "game_id_semantics": "hanchan_id",
            "train_split_game_ids": ",".join(map(str, train_games)),
            "val_split_game_ids": ",".join(map(str, sorted(val_games))),
            "split_key": split_key,
            "num_unique_hanchan_train": len(train_hanchan),
            "num_unique_hanchan_val": len(val_hanchan),
            "train_val_hanchan_overlap_count": len(hanchan_overlap),
            "train_val_kyoku_overlap_count": 0 if not hanchan_overlap else None,
            "bridge_reject_count": len(rejects),
            "conversion_workers": int(workers),
            "collection_workers": None,
            "collection_num_envs": summary.get("num_envs"),
            "collection_num_batches": summary.get("num_batches"),
        }
    )
    if rejects:
        reject_path = Path(out_dir) / "bridge_replay_rejects.jsonl"
        reject_path.write_text(
            "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rejects),
            encoding="utf-8",
        )
    if include_context_obs:
        out_path = Path(out_dir)
        with tempfile.TemporaryDirectory(prefix=f"{out_path.name}_context_", dir=str(out_path.parent)) as tmp:
            tmp_path = Path(tmp)
            context_manifest = materialize_half_context_obs_dataset(
                out_path / "manifest.json",
                tmp_path,
                context_obs_version=context_obs_version,
                seed=base_seed,
            )
            for extra in out_path.glob("*.jsonl"):
                shutil.copy2(extra, tmp_path / extra.name)
            shutil.rmtree(out_path)
            shutil.move(str(tmp_path), str(out_path))
            manifest = context_manifest
    return manifest
