"""Content identities for frozen encoder outputs."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

from ..dataset.validation import file_hash
from ..domain.serialization import VERSION
from ..paths import repo_path


def fingerprint(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def visual_key(image_sha256, settings):
    return fingerprint({"image_sha256": image_sha256, "settings": settings})


def text_key(text, settings):
    return fingerprint({"text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "settings": settings})


def weights_hash(folder):
    single = folder / "model.safetensors"
    if single.is_file():
        return file_hash(single)
    index = folder / "model.safetensors.index.json"
    if not index.is_file():
        raise FileNotFoundError(f"Missing {single} or {index}")
    mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"Invalid weight map: {index}")
    shards = {}
    for name in sorted(set(mapping.values())):
        path = (folder / name).resolve()
        if not path.is_relative_to(folder) or path.suffix != ".safetensors":
            raise ValueError(f"Invalid shard path: {name}")
        shards[name] = file_hash(path)
    return fingerprint({"weight_map": mapping, "shards": shards})


def encoder_settings(kind, config, options, expected_hashes):
    folder = repo_path(config["model_path"])
    weights = weights_hash(folder)
    if weights != expected_hashes.get(config["name"]):
        raise ValueError(f"Unexpected {kind} weights for {config['name']}: {weights}")
    if config["frozen"] is not True:
        raise ValueError(f"{kind} encoder must be frozen")
    model = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    source = Path(__file__).resolve().parents[1] / "encoders" / f"{kind}_encoder.py"
    libraries = ["torch", "transformers", "numpy", "safetensors"]
    settings = {
        "schema": "1.0", "kind": kind, "encoder": dict(config), "weights": weights,
        "model_config": fingerprint(model), "implementation": file_hash(source),
        "extraction_dtype": "float32", "storage_dtype": options.storage_dtype,
    }
    if kind == "visual":
        libraries.extend(["torchvision", "Pillow"])
        size = options.image_size
        patch = model["patch_size"]
        if model["model_type"] != "dinov3_vit" or model["hidden_size"] != 768 or size % patch:
            raise ValueError("Incompatible DINOv3 patch configuration")
        grid = size // patch
        settings["encoder"]["image_size"] = size
        settings.update(shape=[grid * grid, model["hidden_size"]], grid=[grid, grid], patch_size=patch,
                        policy="row-major patch_tokens only, unnormalized",
                        preprocessing=file_hash(folder / "preprocessor_config.json"))
    else:
        libraries.append("tokenizers")
        if model["hidden_size"] != 1024 or config["pooling"] != "cls" or config["normalize"] is not True:
            raise ValueError("Expected normalized 1024-dimensional CLS embeddings")
        names = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                 "sentencepiece.bpe.model", "added_tokens.json")
        tokenizer = {name: file_hash(folder / name) for name in names if (folder / name).is_file()}
        settings.update(shape=[model["hidden_size"]], serialization_mode=options.serialization_mode,
                        serialization_version=VERSION, policy="dense CLS L2, no truncation",
                        preprocessing=fingerprint(tokenizer))
    settings["versions"] = {name: version(name) for name in libraries}
    return settings
