"""Safetensors model-only checkpoints and JSON provenance."""

import json

from safetensors.torch import load_file, save_file

from ..dataset.validation import file_hash
from ..features.cache import write_json
from ..models import build


def save_checkpoint(path, model, epoch, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {name: value.detach().cpu().contiguous() for name, value in model.state_dict().items()}
    save_file(state, str(path))
    write_json(path.with_suffix(".json"), {**metadata, "epoch": epoch, "sha256": file_hash(path)})


def load_checkpoint(path, device="cpu"):
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if file_hash(path) != metadata["sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    name = metadata.get("model_id", "rof_v1")
    if name != metadata.get("training_config", {}).get("model_id", "rof_v1"):
        raise ValueError("Checkpoint model identifier mismatch")
    model = build(name, metadata["architecture"])
    model.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    return model.to(device).eval()
