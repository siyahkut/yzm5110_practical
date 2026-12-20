"""Map validated annotations to content-addressed features."""

import json
import re

from ..dataset.loader import training_items
from ..dataset.validation import file_hash
from ..paths import ROOT
from .cache import atomic_write
from .cache_keys import text_key, visual_key


def feature_path(root, settings, key):
    name = settings["encoder"]["name"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("Invalid model name or cache key")
    folder = root / settings["kind"] / name
    if settings["kind"] == "visual":
        folder /= str(settings["encoder"]["image_size"])
    path = folder / f"{key}.npy"
    if path.resolve() != path or path.with_suffix(".json").is_symlink():
        raise ValueError("Cache path escapes cache directory")
    return path


def plan(items, root, settings):
    pending = {"visual": {}, "text": {}}
    rows = []
    hashes = {}
    for item in training_items(items):
        if item.image not in hashes:
            hashes[item.image] = file_hash(item.image)
        visual = visual_key(hashes[item.image], settings["visual"])
        text = text_key(item.text, settings["text"])
        pending["visual"].setdefault(visual, item.image)
        pending["text"].setdefault(text, item.text)
        row = dict(item.metadata)
        for kind, key in (("visual", visual), ("text", text)):
            path = feature_path(root, settings[kind], key)
            row[f"{kind}_cache_key"] = key
            row[f"{kind}_feature_path"] = path.relative_to(ROOT).as_posix()
        row.update(observable_target=item.targets["observable"], compliance_target=item.targets["compliant"],
                   observability_loss_mask=item.targets["observability_loss_mask"],
                   compliance_loss_mask=item.targets["compliance_loss_mask"])
        rows.append(row)
    return rows, pending


def write_index(path, rows, overwrite=False):
    with atomic_write(path, overwrite=overwrite) as stream:
        for row in rows:
            stream.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
