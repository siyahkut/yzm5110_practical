"""Local, completed best checkpoints only. No model imports during discovery."""

import json
from types import SimpleNamespace

from ..dataset.validation import file_hash
from ..domain.serialization import VERSION
from ..features.cache_keys import encoder_settings
from ..paths import repo_path
from ..training.metrics import LABELS

MODELS = ("rof_v1", "rof_single_head")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validate(meta, summary, name, seed):
    config = meta["training_config"]
    v, t = (meta["feature_settings"][k] for k in ("visual", "text"))
    checks = (
        name in MODELS, meta.get("model_id", "rof_v1") == config.get("model_id", "rof_v1") == name,
        summary.get("model_id", "rof_v1") == name,
        meta["seed"] == config["seed"] == summary["seed"] == seed,
        summary["checkpoint_predictions_verified"] is True,
        0 < meta["epoch"] == summary["best_epoch"] <= summary["final_epoch"],
        summary["index_sha256"] == meta["index_sha256"],
        summary["feature_settings"] == meta["feature_settings"],
        summary["training_config"] == config,
        meta["architecture"] == config["architecture"] == dict(visual_dim=768, text_dim=1024,
                                                               hidden=256, heads=8, dropout=0),
        meta["labels"] == list(LABELS), config["precision"] == "float32",
        meta["trainable_parameters"] == (854786 if name == "rof_v1" else 855043),
        v["encoder"]["name"] == "dinov3-vitb16", v["encoder"]["image_size"] == 448,
        v["grid"] == [28, 28], v["patch_size"] == 16, v["shape"] == [784, 768],
        t["encoder"]["model_id"] == "BAAI/bge-m3", t["encoder"]["pooling"] == "cls",
        t["encoder"]["normalize"] is True, t["shape"] == [1024],
        t["serialization_mode"] == "natural", t["serialization_version"] == VERSION,
        all(0 <= config[k + "_threshold"] <= 1 for k in ("observability", "compliance")),
    )
    if not all(checks):
        raise ValueError("incompatible")


def discover(seeds, root=None):
    root = root or repo_path("results/experiments")
    available = {}
    for name in MODELS:
        for seed in seeds:
            folder = root / f"{name}_natural_seed{seed}"
            path = folder / "checkpoints/best.safetensors"
            try:
                if not path.resolve().is_relative_to(root) or not path.is_file():
                    continue
                meta = read(path.with_suffix(".json"))
                validate(meta, read(folder / "training_summary.json"), name, seed)
                if file_hash(path) == meta["sha256"]:
                    available[name, seed] = dict(meta, model_id=name, path=path)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
    return available


def verify_features(settings):
    for kind, spec in settings.items():
        enc = spec["encoder"]
        opts = SimpleNamespace(image_size=448, storage_dtype="float32", serialization_mode="natural")
        actual = encoder_settings(kind, enc, opts, {enc["name"]: spec["weights"]})
        if actual != spec:
            raise ValueError("incompatible")
