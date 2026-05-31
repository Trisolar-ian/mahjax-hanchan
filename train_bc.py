from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mahjax_native.action_spec import decode_action
from mahjax_native.dataset import ACTION_FAMILY_NAMES, WINDOW_TYPES, arrays_to_obs, load_manifest, load_shards
from mahjax_native.model import MortalJaxPolicy20M, PolicyConfig, mask_logits

try:
    from flax import serialization
except ImportError as exc:  # pragma: no cover
    raise ImportError("mahjax_native.train_bc requires flax") from exc


@dataclass(frozen=True)
class TrainBCConfig:
    env_id: str = "red_mahjong"
    hidden_dim: int = 128
    num_layers: int = 2
    embedding_dim: int = 128
    dtype: str = "float32"
    learning_rate: float = 1e-3
    batch_size: int = 128
    epochs: int = 3
    entropy_coef: float = 0.0
    call_binary_loss_weight: float = 0.0
    seed: int = 0
    sampler: dict[str, Any] | None = None


def legal_masked_ce(logits, legal_mask, action_id):
    masked = mask_logits(logits, legal_mask)
    labels = jax.nn.one_hot(action_id.astype(jnp.int32), masked.shape[-1])
    logp = jax.nn.log_softmax(masked, axis=-1)
    return -jnp.sum(labels * logp, axis=-1)


def policy_entropy(logits, legal_mask):
    masked = mask_logits(logits, legal_mask)
    probs = jax.nn.softmax(masked, axis=-1)
    logp = jax.nn.log_softmax(masked, axis=-1)
    return -jnp.sum(jnp.where(legal_mask, probs * logp, 0.0), axis=-1)


def _slice_batch(arrays: dict[str, np.ndarray], indices: np.ndarray) -> dict[str, jnp.ndarray]:
    return {key: jnp.asarray(value[indices]) for key, value in arrays.items()}


def _split_by_game(arrays: dict[str, np.ndarray], val_ratio: float = 0.05):
    game_ids = np.asarray(arrays["game_id"])
    unique = np.unique(game_ids)
    if unique.size <= 1:
        return np.arange(game_ids.shape[0]), np.arange(0, dtype=np.int64)
    val_count = max(1, int(round(unique.size * val_ratio)))
    val_games = set(unique[-val_count:].tolist())
    val_mask = np.asarray([gid in val_games for gid in game_ids], dtype=bool)
    return np.flatnonzero(~val_mask), np.flatnonzero(val_mask)


def _split_from_manifest(arrays: dict[str, np.ndarray], manifest: dict[str, Any]):
    train_ids = _parse_id_list(str(manifest.get("train_split_game_ids", "")))
    val_ids = _parse_id_list(str(manifest.get("val_split_game_ids", "")))
    if not train_ids and not val_ids:
        return _split_by_game(arrays)
    game_ids = np.asarray(arrays["game_id"])
    train_mask = np.isin(game_ids, np.asarray(sorted(train_ids), dtype=game_ids.dtype))
    val_mask = np.isin(game_ids, np.asarray(sorted(val_ids), dtype=game_ids.dtype))
    if not np.any(train_mask):
        train_mask = ~val_mask
    return np.flatnonzero(train_mask), np.flatnonzero(val_mask)


def _parse_id_list(value: str) -> set[int]:
    if not value:
        return set()
    return {int(part) for part in value.split(",") if part.strip()}


def _action_category(env_id: str, action_id: int) -> str:
    spec = decode_action(env_id, int(action_id))
    if spec.family == "ryukyoku":
        return "kyuushu"
    if spec.family == "kan" and spec.variant == "open":
        return "open_kan"
    if spec.family == "kan":
        return "self_kan"
    return str(spec.family)


def _is_call_category(category: str) -> bool:
    return category in {"chi", "pon", "open_kan"}


def _action_categories(env_id: str, action_ids: np.ndarray) -> np.ndarray:
    return np.asarray([_action_category(env_id, int(action_id)) for action_id in action_ids], dtype=object)


def _reaction_confusion_category(category: str) -> str:
    if category == "open_kan":
        return "kan"
    if category in {"pass", "chi", "pon", "ron"}:
        return category
    return "other"


def _call_action_mask(env_id: str, action_dim: int) -> np.ndarray:
    return np.asarray([_is_call_category(_action_category(env_id, action_id)) for action_id in range(action_dim)], dtype=bool)


def _pass_action_mask(env_id: str, action_dim: int) -> np.ndarray:
    return np.asarray([_action_category(env_id, action_id) == "pass" for action_id in range(action_dim)], dtype=bool)


def _legal_has_call(env_id: str, legal_mask: np.ndarray) -> np.ndarray:
    legal = np.asarray(legal_mask, dtype=bool)
    call_mask = _call_action_mask(env_id, legal.shape[-1])
    return np.any(legal & call_mask[None, :], axis=-1)


def _event_balanced_epoch_indices(
    arrays: dict[str, np.ndarray],
    train_idx: np.ndarray,
    *,
    env_id: str,
    rng: np.random.Generator,
    sampler: dict[str, Any] | None,
) -> np.ndarray:
    if not sampler or sampler.get("mode", "natural") != "event_balanced":
        shuffled = np.array(train_idx, copy=True)
        rng.shuffle(shuffled)
        return shuffled
    buckets = dict(sampler.get("buckets") or {})
    max_oversample = float(sampler.get("max_oversample_ratio", 5.0))
    window = np.asarray(arrays["window_type"])[train_idx]
    family = np.asarray(arrays["selected_action_family"])[train_idx]
    action = np.asarray(arrays["action_id"])[train_idx]
    action_category = _action_categories(env_id, action)
    true_call = np.asarray([_is_call_category(str(category)) for category in action_category], dtype=bool)
    true_open_kan = action_category == "open_kan"
    legal_call = _legal_has_call(env_id, np.asarray(arrays["legal_mask"])[train_idx])
    reaction = window == WINDOW_TYPES["reaction"]
    bucket_masks = {
        "self_turn_discard": (window == WINDOW_TYPES["self_turn"]) & np.isin(family, [0, 1]),
        "self_turn_riichi_legal": (window == WINDOW_TYPES["self_turn"]) & np.asarray(arrays["legal_has_riichi"])[train_idx].astype(bool),
        "self_turn_agari_legal": (window == WINDOW_TYPES["self_turn"]) & np.asarray(arrays["legal_has_agari"])[train_idx].astype(bool),
        "reaction_call_pass": reaction & np.isin(family, [3, 4, 5, 8]),
        "reaction_pass_no_call": reaction & (family == 8) & ~legal_call,
        "reaction_pass_with_call_legal": reaction & (family == 8) & legal_call,
        "reaction_selected_chi": reaction & (action_category == "chi"),
        "reaction_selected_pon": reaction & (action_category == "pon"),
        "reaction_selected_open_kan": reaction & true_open_kan,
        "reaction_selected_call": reaction & true_call,
        "reaction_ron": reaction & (action_category == "ron"),
        "kan_other": (family == 5) & ~true_open_kan,
        "riichi_agari_kan_rare": np.isin(family, [2, 5, 6, 7, 9]),
        "rare": np.isin(family, [2, 5, 6, 7, 9]),
    }
    target_total = train_idx.size
    sampled: list[np.ndarray] = []
    for bucket_name, weight in buckets.items():
        candidates = train_idx[bucket_masks.get(bucket_name, np.zeros_like(window, dtype=bool))]
        if candidates.size == 0 or float(weight) <= 0:
            continue
        target = max(1, int(round(target_total * float(weight))))
        max_target = max(candidates.size, int(candidates.size * max_oversample))
        target = min(target, max_target)
        sampled.append(rng.choice(candidates, size=target, replace=target > candidates.size))
    if not sampled:
        shuffled = np.array(train_idx, copy=True)
        rng.shuffle(shuffled)
        return shuffled
    combined = np.concatenate(sampled)
    rng.shuffle(combined)
    return combined


def _action_families(env_id: str, action_ids: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            {"ryukyoku": "kyuushu"}.get(decode_action(env_id, int(action_id)).family, decode_action(env_id, int(action_id)).family)
            for action_id in action_ids
        ],
        dtype=object,
    )


def _metrics_for_arrays(model, params, arrays: dict[str, np.ndarray], indices: np.ndarray) -> dict[str, Any]:
    if indices.size == 0:
        return {}
    batch = _slice_batch(arrays, indices)
    obs = {key.removeprefix("obs__"): value for key, value in batch.items() if key.startswith("obs__")}
    logits, _value = model.apply({"params": params}, obs, train=False)
    legal = batch["legal_mask"].astype(jnp.bool_)
    action = batch["action_id"].astype(jnp.int32)
    ce = legal_masked_ce(logits, legal, action)
    masked = mask_logits(logits, legal)
    pred = jnp.argmax(masked, axis=-1).astype(jnp.int32)
    top3 = jnp.argsort(masked, axis=-1)[:, -3:]
    top10 = jnp.argsort(masked, axis=-1)[:, -10:]
    illegal = ~jnp.take_along_axis(legal, pred[:, None], axis=-1).squeeze(-1)
    result: dict[str, Any] = {
        "loss_ce": float(jnp.mean(ce)),
        "overall_action_acc": float(jnp.mean(pred == action)),
        "exact_action_acc": float(jnp.mean(pred == action)),
        "teacher_agreement": float(jnp.mean(pred == action)),
        "top3_action_acc": float(jnp.mean(jnp.any(top3 == action[:, None], axis=-1))),
        "illegal_action_rate": float(jnp.mean(illegal)),
        "policy_entropy": float(jnp.mean(policy_entropy(logits, legal))),
    }
    window = np.asarray(batch["window_type"])
    family = np.asarray(batch["selected_action_family"])
    pred_host = np.asarray(jax.device_get(pred))
    action_host = np.asarray(jax.device_get(action))
    legal_host = np.asarray(jax.device_get(legal)).astype(bool)
    masked_host = np.asarray(jax.device_get(masked))
    top3_host = np.asarray(jax.device_get(jnp.any(top3 == action[:, None], axis=-1)))
    top10_host = np.asarray(jax.device_get(jnp.any(top10 == action[:, None], axis=-1)))
    entropy_host = np.asarray(jax.device_get(policy_entropy(logits, legal)))
    env_id = str(model.config.env_id)
    pred_category = _action_categories(env_id, pred_host)
    action_category = _action_categories(env_id, action_host)
    true_call_mask = np.asarray([_is_call_category(str(category)) for category in action_category], dtype=bool)
    pred_call_mask = np.asarray([_is_call_category(str(category)) for category in pred_category], dtype=bool)
    legal_call_mask = _legal_has_call(env_id, legal_host)
    true_pass_mask = action_category == "pass"
    pred_pass_mask = pred_category == "pass"
    true_ron_mask = action_category == "ron"
    if action_host.size:
        row = np.arange(action_host.shape[0])
        label_logits = masked_host[row, action_host]
        label_rank = 1 + np.sum(masked_host > label_logits[:, None], axis=-1)
        other_logits = np.array(masked_host, copy=True)
        other_logits[row, action_host] = -np.inf
        label_logit_margin = label_logits - np.max(other_logits, axis=-1)
    else:
        label_rank = np.asarray([], dtype=np.int32)
        label_logit_margin = np.asarray([], dtype=np.float32)
    top3_by_window_type: dict[str, float] = {}
    entropy_by_window_type: dict[str, float] = {}
    for value, name in {0: "self_turn", 1: "reaction", 2: "terminal_or_special"}.items():
        mask = window == value
        if np.any(mask):
            result[f"{name}_acc"] = float(np.mean(pred_host[mask] == action_host[mask]))
            top3_by_window_type[name] = float(np.mean(top3_host[mask]))
            entropy_by_window_type[name] = float(np.mean(entropy_host[mask]))
    for value, name in ACTION_FAMILY_NAMES.items():
        mask = family == value
        if np.any(mask):
            result[f"{name}_acc"] = float(np.mean(pred_host[mask] == action_host[mask]))
    pass_mask = true_pass_mask
    riichi_label = action_category == "riichi"
    riichi_pred = pred_category == "riichi"
    call_exact = float(np.mean(pred_host[true_call_mask] == action_host[true_call_mask])) if np.any(true_call_mask) else None
    result["call_acc"] = call_exact
    result["call_when_teacher_called_exact_acc"] = call_exact
    result["call_when_teacher_called_family_recall"] = _recall(pred_call_mask, true_call_mask)
    result["call_precision"] = _precision(pred_call_mask, true_call_mask)
    result["call_precision_when_pred_call"] = result["call_precision"]
    result["call_false_positive_rate_on_not_teacher_call"] = _false_positive_rate(pred_call_mask, true_call_mask)
    result["call_false_positive_rate_on_teacher_pass"] = _rate_on_mask(pred_call_mask, true_pass_mask)
    result["call_false_negative_rate_on_teacher_call"] = _false_negative_rate(pred_call_mask, true_call_mask)
    result["call_f1"] = _f1(result["call_precision"], result["call_when_teacher_called_family_recall"])
    result["call_top3_exact_acc"] = float(np.mean(top3_host[true_call_mask])) if np.any(true_call_mask) else None
    result["call_top10_exact_acc"] = float(np.mean(top10_host[true_call_mask])) if np.any(true_call_mask) else None
    result["call_label_mean_rank"] = float(np.mean(label_rank[true_call_mask])) if np.any(true_call_mask) else None
    result["call_label_mean_logit_margin"] = (
        float(np.mean(label_logit_margin[true_call_mask])) if np.any(true_call_mask) else None
    )
    result["pass_acc"] = float(np.mean(pred_host[pass_mask] == action_host[pass_mask])) if np.any(pass_mask) else None
    result["reaction_window_acc"] = result.get("reaction_acc", None)
    result["self_turn_acc"] = result.get("self_turn_acc", None)
    result["semantic_action_acc"] = result["exact_action_acc"]
    result["n_reaction"] = int(np.sum(window == WINDOW_TYPES["reaction"]))
    result["n_legal_call"] = int(np.sum(legal_call_mask))
    result["n_true_call"] = int(np.sum(true_call_mask))
    result["n_true_chi"] = int(np.sum(action_category == "chi"))
    result["n_true_pon"] = int(np.sum(action_category == "pon"))
    result["n_true_open_kan"] = int(np.sum(action_category == "open_kan"))
    result["n_true_self_kan"] = int(np.sum(action_category == "self_kan"))
    result["n_true_pass"] = int(np.sum(true_pass_mask))
    result["n_true_ron"] = int(np.sum(true_ron_mask))
    result["n_pred_call"] = int(np.sum(pred_call_mask))
    result["n_pred_open_kan"] = int(np.sum(pred_category == "open_kan"))
    result["n_pred_self_kan"] = int(np.sum(pred_category == "self_kan"))
    result["n_pred_pass"] = int(np.sum(pred_pass_mask))
    result["n_true_call_and_pred_call"] = int(np.sum(true_call_mask & pred_call_mask))
    result["n_true_call_and_pred_exact"] = int(np.sum(true_call_mask & (pred_host == action_host)))
    result["teacher_call_rate_when_call_legal"] = (
        float(np.sum(true_call_mask & legal_call_mask) / np.sum(legal_call_mask)) if np.any(legal_call_mask) else None
    )
    result["model_call_rate_when_call_legal"] = (
        float(np.sum(pred_call_mask & legal_call_mask) / np.sum(legal_call_mask)) if np.any(legal_call_mask) else None
    )
    result["pass_on_call_legal_window_rate"] = (
        float(np.sum(pred_pass_mask & legal_call_mask) / np.sum(legal_call_mask)) if np.any(legal_call_mask) else None
    )
    rows = ["pass", "chi", "pon", "kan", "ron", "other"]
    reaction_mask = window == WINDOW_TYPES["reaction"]
    label_conf = np.asarray([_reaction_confusion_category(str(category)) for category in action_category], dtype=object)
    pred_conf = np.asarray([_reaction_confusion_category(str(category)) for category in pred_category], dtype=object)
    result["reaction_confusion_matrix"] = {
        label_name: {
            pred_name: int(np.sum(reaction_mask & (label_conf == label_name) & (pred_conf == pred_name)))
            for pred_name in rows
        }
        for label_name in rows
    }
    result["call_pass_precision"] = result["call_precision"]
    result["call_pass_recall"] = result["call_when_teacher_called_family_recall"]
    result["riichi_precision"] = _precision(riichi_pred, riichi_label)
    result["riichi_recall"] = _recall(riichi_pred, riichi_label)
    result["riichi_when_legal_acc"] = _when_legal_acc(batch, pred_host, action_host, "legal_has_riichi")
    result["agari_when_legal_acc"] = _when_legal_acc(batch, pred_host, action_host, "legal_has_agari")
    result["kan_when_legal_acc"] = _when_legal_acc(batch, pred_host, action_host, "legal_has_kan")
    result["top3_by_window_type"] = top3_by_window_type
    result["entropy_by_window_type"] = entropy_by_window_type
    result["policy_entropy_by_family"] = {
        name: float(np.mean(entropy_host[family == value]))
        for value, name in ACTION_FAMILY_NAMES.items()
        if np.any(family == value)
    }
    return result


def _precision(pred: np.ndarray, label: np.ndarray) -> float | None:
    denom = int(np.sum(pred))
    if denom == 0:
        return None
    return float(np.sum(pred & label) / denom)


def _recall(pred: np.ndarray, label: np.ndarray) -> float | None:
    denom = int(np.sum(label))
    if denom == 0:
        return None
    return float(np.sum(pred & label) / denom)


def _false_positive_rate(pred: np.ndarray, label: np.ndarray) -> float | None:
    negative = ~label
    denom = int(np.sum(negative))
    if denom == 0:
        return None
    return float(np.sum(pred & negative) / denom)


def _false_negative_rate(pred: np.ndarray, label: np.ndarray) -> float | None:
    denom = int(np.sum(label))
    if denom == 0:
        return None
    return float(np.sum((~pred) & label) / denom)


def _rate_on_mask(pred: np.ndarray, mask: np.ndarray) -> float | None:
    denom = int(np.sum(mask))
    if denom == 0:
        return None
    return float(np.sum(pred & mask) / denom)


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None or precision + recall == 0:
        return None
    return 2.0 * precision * recall / (precision + recall)


def _when_legal_acc(batch: dict[str, jnp.ndarray], pred: np.ndarray, action: np.ndarray, key: str) -> float | None:
    mask = np.asarray(jax.device_get(batch[key])).astype(bool)
    if not np.any(mask):
        return None
    return float(np.mean(pred[mask] == action[mask]))


def save_checkpoint(
    out_dir: str | Path,
    *,
    params,
    config: TrainBCConfig,
    dataset_manifest: dict[str, Any],
    eval_summary: dict[str, Any],
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "params.msgpack").write_bytes(serialization.to_bytes(params))
    try:
        import yaml

        (out / "config.yaml").write_text(yaml.safe_dump(asdict(config), sort_keys=True), encoding="utf-8")
    except Exception:
        pass
    (out / "config.json").write_text(json.dumps(asdict(config), indent=2, sort_keys=True) + "\n")
    (out / "dataset_manifest.json").write_text(json.dumps(dataset_manifest, indent=2, sort_keys=True) + "\n")
    (out / "eval_summary.json").write_text(json.dumps(eval_summary, indent=2, sort_keys=True) + "\n")
    (out / "obs_schema_hash.txt").write_text(str(dataset_manifest.get("obs_schema_hash", "")) + "\n")
    (out / "action_spec_version.txt").write_text(str(dataset_manifest.get("action_spec_version", "")) + "\n")


def load_checkpoint(checkpoint_dir: str | Path, obs_example: Any, *, env_id: str = "red_mahjong"):
    checkpoint_dir = Path(checkpoint_dir)
    if (checkpoint_dir / "config.yaml").exists():
        import yaml

        config_payload = yaml.safe_load((checkpoint_dir / "config.yaml").read_text(encoding="utf-8")) or {}
    else:
        config_payload = json.loads((checkpoint_dir / "config.json").read_text(encoding="utf-8"))
    policy_config = PolicyConfig(
        env_id=str(config_payload.get("env_id", env_id)),
        hidden_dim=int(config_payload.get("hidden_dim", 128)),
        num_layers=int(config_payload.get("num_layers", 2)),
        embedding_dim=int(config_payload.get("embedding_dim", 128)),
        dtype=str(config_payload.get("dtype", "float32")),
    )
    model = MortalJaxPolicy20M(policy_config)
    init_params = model.init(jax.random.PRNGKey(0), obs_example, train=False)["params"]
    params = serialization.from_bytes(init_params, (checkpoint_dir / "params.msgpack").read_bytes())
    return model, params, policy_config


def train_bc(
    *,
    dataset_manifest_path: str | Path,
    out_dir: str | Path,
    config: TrainBCConfig,
) -> dict[str, Any]:
    manifest = load_manifest(dataset_manifest_path)
    arrays = load_shards(dataset_manifest_path)
    if not arrays:
        raise ValueError("dataset has no shard arrays")
    illegal = ~arrays["legal_mask"][np.arange(arrays["action_id"].shape[0]), arrays["action_id"].astype(np.int64)]
    if bool(np.any(illegal)):
        raise ValueError("dataset contains illegal action labels")
    train_idx, val_idx = _split_from_manifest(arrays, manifest)
    obs = arrays_to_obs(arrays)
    obs_init = {key: jnp.asarray(value[:1]) for key, value in obs.items()}
    model = MortalJaxPolicy20M(
        PolicyConfig(
            env_id=config.env_id,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            embedding_dim=config.embedding_dim,
            dtype=config.dtype,
        )
    )
    params = model.init(jax.random.PRNGKey(config.seed), obs_init, train=False)["params"]
    random_baseline_params = model.init(jax.random.PRNGKey(config.seed + 10001), obs_init, train=False)["params"]
    eval_idx = val_idx if val_idx.size else train_idx
    random_baseline = _metrics_for_arrays(model, random_baseline_params, arrays, eval_idx)
    action_dim = int(arrays["legal_mask"].shape[-1])
    call_action_mask = jnp.asarray(_call_action_mask(config.env_id, action_dim))
    pass_action_mask = jnp.asarray(_pass_action_mask(config.env_id, action_dim))

    @jax.jit
    def train_step(params, batch):
        obs_batch = {key.removeprefix("obs__"): value for key, value in batch.items() if key.startswith("obs__")}

        def loss_fn(p):
            logits, _value = model.apply({"params": p}, obs_batch, train=True)
            ce = legal_masked_ce(logits, batch["legal_mask"], batch["action_id"].astype(jnp.int32))
            ent = policy_entropy(logits, batch["legal_mask"])
            loss = jnp.mean(ce) - config.entropy_coef * jnp.mean(ent)
            if config.call_binary_loss_weight > 0:
                legal = batch["legal_mask"].astype(jnp.bool_)
                action = batch["action_id"].astype(jnp.int32)
                selected_call = call_action_mask[action]
                selected_pass = pass_action_mask[action]
                legal_call = jnp.any(legal & call_action_mask[None, :], axis=-1)
                legal_pass = jnp.any(legal & pass_action_mask[None, :], axis=-1)
                binary_mask = legal_call & legal_pass & (selected_call | selected_pass)
                call_logits = jax.nn.logsumexp(
                    jnp.where(legal & call_action_mask[None, :], logits, -1.0e30),
                    axis=-1,
                )
                pass_logits = jax.nn.logsumexp(
                    jnp.where(legal & pass_action_mask[None, :], logits, -1.0e30),
                    axis=-1,
                )
                binary_logits = jnp.stack([pass_logits, call_logits], axis=-1)
                binary_labels = selected_call.astype(jnp.int32)
                binary_logp = jax.nn.log_softmax(binary_logits, axis=-1)
                binary_ce = -jnp.take_along_axis(binary_logp, binary_labels[:, None], axis=-1).squeeze(-1)
                denom = jnp.maximum(jnp.sum(binary_mask.astype(jnp.float32)), 1.0)
                loss = loss + config.call_binary_loss_weight * (
                    jnp.sum(jnp.where(binary_mask, binary_ce, 0.0)) / denom
                )
            return loss

        loss, grads = jax.value_and_grad(loss_fn)(params)
        next_params = jax.tree_util.tree_map(lambda p, g: p - config.learning_rate * g, params, grads)
        return next_params, loss

    rng = np.random.default_rng(config.seed)
    metrics_path = Path(out_dir) / "metrics.jsonl"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    metrics_path.write_text("", encoding="utf-8")
    steps = 0
    for epoch in range(config.epochs):
        shuffled = _event_balanced_epoch_indices(
            arrays,
            train_idx,
            env_id=config.env_id,
            rng=rng,
            sampler=config.sampler,
        )
        losses = []
        for start in range(0, shuffled.size, config.batch_size):
            idx = shuffled[start : start + config.batch_size]
            if idx.size == 0:
                continue
            batch = _slice_batch(arrays, idx)
            params, loss = train_step(params, batch)
            losses.append(float(loss))
            steps += 1
        val_metrics = _metrics_for_arrays(model, params, arrays, eval_idx)
        row = {"epoch": epoch, "step": steps, "train_loss": float(np.mean(losses)) if losses else None, **val_metrics}
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    eval_summary = _metrics_for_arrays(model, params, arrays, eval_idx)
    train_eval_summary = _metrics_for_arrays(model, params, arrays, train_idx)
    eval_summary["validation_metrics"] = dict(eval_summary)
    eval_summary["train_metrics"] = train_eval_summary
    for key in [
        "call_when_teacher_called_exact_acc",
        "call_when_teacher_called_family_recall",
        "call_top3_exact_acc",
        "call_top10_exact_acc",
        "call_label_mean_rank",
        "model_call_rate_when_call_legal",
        "teacher_call_rate_when_call_legal",
    ]:
        if key in train_eval_summary:
            eval_summary[f"train_{key}"] = train_eval_summary[key]
        if key in eval_summary["validation_metrics"]:
            eval_summary[f"val_{key}"] = eval_summary["validation_metrics"][key]
    eval_summary["random_init_baseline"] = random_baseline
    eval_summary["top1_acc_delta_vs_random"] = (
        eval_summary.get("exact_action_acc", 0.0) - random_baseline.get("exact_action_acc", 0.0)
    )
    eval_summary["top3_acc_delta_vs_random"] = (
        eval_summary.get("top3_action_acc", 0.0) - random_baseline.get("top3_action_acc", 0.0)
    )
    eval_summary["train_rows"] = int(train_idx.size)
    eval_summary["val_rows"] = int(val_idx.size)
    save_checkpoint(out_dir, params=params, config=config, dataset_manifest=manifest, eval_summary=eval_summary)
    return eval_summary
