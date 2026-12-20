"""Whole-dataset validation. Supply all splits in one call."""

import hashlib
from collections import Counter
from dataclasses import dataclass, field

from ..domain.validation import MissingConfiguration
from .loader import load_item
from .schema import Sample, json_lines, read_manifest


@dataclass
class ValidationReport:
    items: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    missing: Counter = field(default_factory=Counter)
    records: Counter = field(default_factory=Counter)

    def require_valid(self):
        if self.errors:
            raise ValueError("\n".join(self.errors))
        return self.items


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_records(rows, registry, check_images=True, provenance=None, mode="natural"):
    report = ValidationReport()
    seen = set()
    hashes = {}
    bindings = {}

    def bind(field_name, key, value):
        previous = bindings.setdefault((field_name, key), (value, sample.sample_id))
        if previous[0] != value:
            raise ValueError(f"{field_name}: conflict with sample_id={previous[1]}")

    for number, row in enumerate(rows, 1):
        identifier = row.get("sample_id", "?")
        split = row.get("split")
        report.records[split if isinstance(split, str) else "?"] += 1
        try:
            sample = Sample.parse(row)
            if identifier in seen:
                raise ValueError("sample_id: duplicate")
            seen.add(identifier)
            item = load_item(sample, registry, mode)
            image = item.image
            manifest = (provenance or {}).get(image)
            if provenance is not None and manifest is None:
                raise ValueError("image: missing provenance record")
            if manifest and manifest["scene_group"] != sample.scene_group:
                raise ValueError("scene_group: conflicts with provenance")
            digest = manifest.get("image_sha256") if manifest else None
            if check_images:
                if not image.is_file():
                    raise ValueError(f"image: missing {sample.image}")
                if image not in hashes:
                    hashes[image] = file_hash(image)
                if digest and digest != hashes[image]:
                    raise ValueError("image_sha256: provenance hash mismatch")
                digest = hashes[image]
            bind("image", image, (split, sample.scene_group))
            if digest:
                bind("image_sha256", digest, (split, sample.scene_group))
            bind("scene_group", sample.scene_group, split)
            semantic_key = (digest or image, item.rule_key)
            bind("semantic_group", sample.semantic_group, (split, semantic_key))
            bind("semantic_group for equivalent image/rule", semantic_key, sample.semantic_group)
            bind("applicable/observable/compliant", semantic_key, sample.decision())
            report.items.append(item)
        except (ValueError, OSError) as error:
            if isinstance(error, MissingConfiguration):
                report.missing[split] += 1
            report.errors.append(f"Record {number} sample_id={identifier}: {error}")
    if not report.records:
        report.errors.append("annotations: empty dataset")
    return report


def validate_dataset(path, registry, check_images=True, manifest=None, mode="natural"):
    return validate_records(json_lines(path), registry, check_images, read_manifest(manifest), mode)
