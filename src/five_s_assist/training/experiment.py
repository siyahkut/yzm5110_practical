"""Split-safe adapters for the existing ROF-V1 engine."""

import json
import math
from collections import defaultdict
from copy import copy
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from ..dataset.registry import DomainRegistry
from ..dataset.schema import Sample, json_lines
from ..features.dataset import CachedFeatureDataset
from ..paths import ROOT, repo_path
from .engine import evaluate, run_epoch
from .metrics import LABELS
from .baselines import summarize

SPLITS = ("train", "val", "test")
DEFAULT = "configs/training/rof_experiment_v1.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validate(config):
    fixed = dict(training_mode="supervised_experiment", train_split="train", evaluation_split="val",
                 test_split="test", optimizer="AdamW", precision="float32", observability_loss_weight=1,
                 checkpoint_selection_metric="validation.audit.macro_f1", checkpoint_selection_mode="max",
                 tie_breaker="lower_validation_total_loss",
                 architecture=dict(visual_dim=768, text_dim=1024, hidden=256, heads=8, dropout=0))
    for key, value in fixed.items():
        if config.get(key) != value:
            raise ValueError(f"Expected {key}={value}")
    for key in ("epochs", "batch_size", "patience", "seed", "workers"):
        minimum = 0 if key in ("seed", "workers") else 1
        if type(config.get(key)) is not int or config[key] < minimum:
            raise ValueError(f"Invalid {key}")
    if config["seed"] >= 2**32 or type(config.get("early_stopping")) is not bool:
        raise ValueError("Invalid seed or early_stopping")
    for key in ("learning_rate", "weight_decay", "lambda_compliance", "min_delta",
                "observability_threshold", "compliance_threshold"):
        v = config.get(key)
        if type(v) not in (float, int) or not math.isfinite(v) or v < 0:
            raise ValueError(f"Invalid {key}")
        if (key == "learning_rate" and not v) or ((key.endswith("threshold") or key == "min_delta") and v > 1):
            raise ValueError(f"Invalid {key}")
    if config.get("device") not in ("auto", "cpu", "cuda"):
        raise ValueError("Invalid device")
    for key in ("index", "output_dir"):
        if not config.get(key) or repo_path(config[key]) == ROOT:
            raise ValueError(f"Invalid {key}")


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    return torch.device(name)


def destination(name, overwrite):
    path = repo_path(name)
    if path == ROOT or not path.is_relative_to(ROOT / "results") or path == ROOT / "results":
        raise ValueError("Use a dedicated directory under results/")
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists: {path}")
        for entry in path.rglob("*"):
            if entry.is_symlink() or entry.resolve() != entry:
                raise ValueError(f"Unsafe output link: {entry}")
    path.mkdir(parents=True, exist_ok=overwrite)
    return path


def integrity(rows):
    groups = {name: [] for name in SPLITS}
    owners = {}
    ids = set()
    required = ("scene_group", "semantic_group", "visual_cache_key")
    for row in rows:
        split, sid = row.get("split"), row.get("sample_id")
        if split not in groups or not sid or sid in ids:
            raise ValueError(f"Invalid split or duplicate/missing sample: {sid}, {split}")
        ids.add(sid)
        groups[split].append(row)
        for field in (*required, "image_id", "image", "image_path", "image_hash", "image_sha256"):
            value = row.get(field)
            if value is None and field not in required:
                continue
            if not str(value or "").strip():
                raise ValueError(f"Missing {field} for {sid}")
            kind = {"image_sha256": "image_hash", "image_path": "image"}.get(field, field)
            key = (kind, str(value).strip().replace(chr(92), "/").casefold())
            owner = owners.setdefault(key, split)
            if owner != split:
                raise ValueError(f"{field} leakage between {owner} and {split}: {value}")
    if not all(groups.values()):
        raise ValueError("Require nonempty train, val and test splits")
    return groups


class ExperimentData(CachedFeatureDataset):
    """Read metadata for every split. Only selected views can fetch tensors."""

    def __init__(self, index):
        super().__init__(index)
        options = self.info.get("options", {})
        manifest = {}
        if options.get("manifest"):
            for item in json_lines(options["manifest"]):
                manifest[item["image_path"]] = item
        if options.get("annotations"):
            lookup = {row["sample_id"]: row for row in self.rows}
            seen = set()
            for raw in json_lines(options["annotations"]):
                sid = raw["sample_id"]
                if sid not in lookup:
                    continue
                sample = Sample.parse(raw)
                row = lookup[sid]
                for key in ("split", "scene_group", "semantic_group", "workspace_id", "workspace_revision",
                            "instruction_id", "instruction_revision", "question_id", "requirement_id", "language"):
                    if row[key] != raw[key]:
                        raise ValueError(f"{sid}: inconsistent {key}")
                if (sid in seen or not sample.applicable or sample.observable is not row["observable_target"]
                        or sample.compliant is not row["compliance_target"]):
                    raise ValueError(f"Duplicate annotation or inconsistent labels: {sid}")
                seen.add(sid)
                row["image"] = sample.image
                image = manifest.get(sample.image, {})
                for key in ("image_id", "image_sha256", "image_hash"):
                    if image.get(key) is not None:
                        if key in row and row[key] != image[key]:
                            raise ValueError(f"{sid}: inconsistent {key}")
                        row[key] = image[key]
            if seen != lookup.keys():
                raise ValueError("Missing annotation for cached sample")
        self.groups = integrity(self.rows)
        self.counts = {k: {"samples": len(v), "scenes": len({r["scene_group"] for r in v})}
                       for k, v in self.groups.items()}
        self.split = None

    def __getitem__(self, index):
        row = self.rows[index]
        if self.split is None or row["split"] != self.split:
            raise ValueError("Explicit split required")
        sample = super().__getitem__(index)
        sample["metadata"]["visual_cache_key"] = row["visual_cache_key"]
        return sample

    def loader(self, split, config, shuffle=False):
        if split not in SPLITS or (shuffle and split != "train"):
            raise ValueError("Invalid loader split")
        view = copy(self)
        view.split, view.rows, view.groups = split, self.groups[split], None
        return DataLoader(view, batch_size=config["batch_size"], num_workers=config["workers"],
                          shuffle=shuffle, generator=torch.Generator().manual_seed(config["seed"]))


def optimize(model, loader, device, config, optimizer):
    if loader.dataset.split != "train":
        raise ValueError("Only train can update parameters")
    return run_epoch(model, loader, device, config, optimizer)[0]


def score(model, loader, device, config):
    metrics, rows = evaluate(model, loader, device, config, include_pairs=False)
    if "model_id" in config:
        metrics = dict(summarize(rows, loader.dataset.split), losses=metrics["losses"])
    metrics.update(scope=loader.dataset.split, support=len(rows))
    return metrics, rows


@dataclass
class Selection:
    best: float = -math.inf
    loss: float = math.inf
    epoch: int = 0
    anchor: float = -math.inf
    stale: int = 0

    def update(self, epoch, val, config):
        if val["scope"] != "val":
            raise ValueError("Selection requires validation metrics")
        f1, loss = val["audit"]["macro_f1"], val["losses"]["total_loss"]
        if f1 is None or not math.isfinite(f1) or not math.isfinite(loss):
            raise FloatingPointError("Invalid selection metrics")
        improved = (f1, -loss) > (self.best, -self.loss)
        if improved:
            self.best, self.loss, self.epoch = f1, loss, epoch
        if f1 > self.anchor + config["min_delta"]:
            self.anchor, self.stale = f1, 0
        else:
            self.stale += 1
        return improved, config["early_stopping"] and self.stale >= config["patience"]


def compatible(info, data):
    config = info["training_config"]
    validate(config)
    if info["index_sha256"] != data.info["index_sha256"]:
        raise ValueError("Incompatible dataset index SHA256")
    if info["feature_settings"] != data.settings:
        raise ValueError("Incompatible feature settings")
    if info["architecture"] != config["architecture"] or info["labels"] != list(LABELS):
        raise ValueError("Incompatible architecture or labels")


def enrich(rows, data):
    registry = DomainRegistry.from_files(data.info["domains"])
    for row in rows:
        key = (row["workspace_id"], row["instruction_id"], row["instruction_revision"])
        snapshot = (key[0], row["workspace_revision"], *key[1:])
        rule = registry.rules[key][row["requirement_id"]]
        if snapshot not in registry.snapshots or rule.question_id != row["question_id"] or not rule.applicable:
            raise ValueError(f"Inconsistent domain for {row['sample_id']}")
        row["rule"] = {field: getattr(rule, field) for field in ("subject", "predicate", "operator", "value", "zone")}
        row["operator"] = rule.operator


def subgroups(rows, field, split):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    return {key: summarize(group, split)
            for key, group in sorted(groups.items())}
