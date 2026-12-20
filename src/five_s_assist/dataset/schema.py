"""Version 2 annotation records and image provenance."""

import json
import re
from dataclasses import dataclass, fields
from datetime import date
from pathlib import Path

from ..domain.models import AuditDecision, LABELS
from ..paths import repo_path


def image_path(value: str) -> Path:
    if not isinstance(value, str) or ".." in Path(value).parts or ":" in value:
        raise ValueError("image: invalid relative path")
    path = repo_path(value)
    root = repo_path("data/images")
    if path == root or not path.is_relative_to(root):
        raise ValueError("image: expected a file inside data/images")
    return path


def json_lines(path):
    with repo_path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path} line {number}: {error}") from error
                if not isinstance(record, dict):
                    raise ValueError(f"{path} line {number}: expected an object")
                yield record


@dataclass(frozen=True)
class Sample:
    schema_version: str
    sample_id: str
    scene_group: str
    semantic_group: str
    image: str
    workspace_id: str
    workspace_revision: str
    instruction_id: str
    instruction_revision: str
    requirement_id: str
    question_id: str
    language: str
    split: str
    applicable: bool
    observable: bool | None
    compliant: bool | None
    annotation_note: str

    @classmethod
    def parse(cls, row):
        for field in fields(cls):
            if field.name not in row:
                raise ValueError(f"{field.name}: missing field")
            value = row[field.name]
            if field.type is str and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{field.name}: expected nonempty text")
        extra = row.keys() - cls.__annotations__.keys()
        if extra:
            raise ValueError(f"Unexpected fields: {sorted(extra)}")
        sample = cls(**row)
        if sample.schema_version != "2.0":
            raise ValueError("schema_version: expected 2.0")
        if sample.language not in ("tr", "en"):
            raise ValueError("language: expected tr or en")
        if sample.split not in ("train", "val", "test"):
            raise ValueError("split: expected train, val or test")
        sample.decision()
        return sample

    def decision(self):
        labels = (self.applicable, self.observable, self.compliant)
        for status, expected in LABELS.items():
            if all(a is b for a, b in zip(labels, expected)):
                return AuditDecision(status, *labels)
        raise ValueError("applicable/observable/compliant: inconsistent labels")


def read_manifest(path):
    records = {}
    if path is None:
        return records
    for row in json_lines(path):
        for key in ("image_path", "scene_group", "source_type", "manual_review_status"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Manifest {row.get('image_path')}: invalid {key}")
        image = image_path(row["image_path"])
        if image in records:
            raise ValueError(f"Duplicate image_path: {image}")
        digest = row.get("image_sha256")
        if digest is not None:
            if not isinstance(digest, str) or not re.fullmatch("[0-9a-fA-F]{64}", digest):
                raise ValueError(f"{image}: invalid image_sha256")
            row["image_sha256"] = digest.lower()
        if row.get("creation_date") is not None:
            date.fromisoformat(str(row["creation_date"]))
        records[image] = row
    for image, row in records.items():
        if row.get("parent_image") is not None:
            parent = image_path(row["parent_image"])
            if parent == image or parent not in records or records[parent]["scene_group"] != row["scene_group"]:
                raise ValueError(f"{image}: parent_image must share scene_group and appear in manifest")
    return records
