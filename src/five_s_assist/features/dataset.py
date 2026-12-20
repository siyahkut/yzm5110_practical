"""PyTorch dataset for validated, fixed-resolution cache indexes."""

import json

import torch
from torch.utils.data import Dataset

from ..dataset.schema import json_lines
from ..dataset.validation import file_hash
from ..paths import repo_path
from .cache import load_feature
from .index import feature_path


class CachedFeatureDataset(Dataset):
    def __init__(self, index_path, split=None):
        if split not in (None, "train", "val", "test"):
            raise ValueError("Expected train, val or test")
        path = repo_path(index_path)
        self.root = path.parent.parent
        self.info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if file_hash(path) != self.info["index_sha256"]:
            raise ValueError("Index and metadata checksum mismatch")
        self.settings = self.info["settings"]
        visual = self.settings["visual"]
        height, width = visual["grid"]
        if visual["shape"] != [height * width, 768] or self.settings["text"]["shape"] != [1024]:
            raise ValueError("Invalid cached feature dimensions")
        self.rows = []
        for row in json_lines(index_path):
            observable = row["observable_target"]
            compliant = row["compliance_target"]
            if (type(observable) is not bool or row["observability_loss_mask"] != 1
                    or row["compliance_loss_mask"] != int(observable)
                    or (observable and type(compliant) is not bool)
                    or (not observable and compliant is not None)):
                raise ValueError(f"Invalid targets for {row['sample_id']}")
            if split is None or row["split"] == split:
                self.rows.append(row)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        result = {}
        for kind in ("visual", "text"):
            key = row[f"{kind}_cache_key"]
            settings = self.settings[kind]
            path = feature_path(self.root, settings, key)
            if path != repo_path(row[f"{kind}_feature_path"]):
                raise ValueError(f"Invalid feature path: {path}")
            result[f"{kind}_features"] = torch.from_numpy(load_feature(path, key, settings)).float()
        for name in ("observable_target", "compliance_target", "observability_loss_mask", "compliance_loss_mask"):
            # A masked null becomes a numeric placeholder only for tensor batching.
            result[name] = torch.tensor(0.0 if row[name] is None else float(row[name]))
        result["metadata"] = {name: row[name] for name in (
            "sample_id", "split", "language", "scene_group", "semantic_group", "workspace_id",
            "workspace_revision", "instruction_id", "instruction_revision", "requirement_id", "question_id",
        )}
        return result
