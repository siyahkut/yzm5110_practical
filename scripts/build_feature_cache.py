"""Build an offline cache from a complete, validated v2 dataset."""

import argparse
import json
import re
from time import perf_counter

import torch

from five_s_assist.dataset.registry import DomainRegistry
from five_s_assist.dataset.validation import file_hash, validate_dataset
from five_s_assist.features.cache import write_json
from five_s_assist.features.cache_keys import encoder_settings
from five_s_assist.features.extraction import extract_phase
from five_s_assist.features.index import plan, write_index
from five_s_assist.paths import ROOT, repo_path


def read_json(path):
    return json.loads(repo_path(path).read_text(encoding="utf-8-sig"))


def main():
    start = perf_counter()
    config = read_json("configs/feature_cache.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations")
    parser.add_argument("--domain", nargs=3, action="append", metavar=("WORKSPACE", "INSTRUCTIONS", "RULES"))
    parser.add_argument("--manifest")
    parser.add_argument("--serialization-mode", choices=("natural", "structured"))
    parser.add_argument("--image-size", type=int, choices=(224, 448, 512))
    parser.add_argument("--storage-dtype", choices=("float32", "float16"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--visual-batch-size", type=int)
    parser.add_argument("--text-batch-size", type=int)
    parser.add_argument("--cache-dir")
    parser.add_argument("--index-name")
    parser.add_argument("--overwrite-index", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    parser.set_defaults(**config["defaults"])
    args = parser.parse_args()
    if min(args.visual_batch_size, args.text_batch_size) < 1:
        parser.error("Batch sizes must be positive")
    if not re.fullmatch("[A-Za-z0-9_-]+", args.index_name):
        parser.error("Use a simple index name without extension")
    root = repo_path(args.cache_dir)
    index = root / "indexes" / (args.index_name + ".jsonl")
    if root == ROOT or index.resolve() != index or index.with_suffix(".json").is_symlink():
        parser.error("Expected a dedicated cache subdirectory with a local index")
    if not args.overwrite_index and (index.exists() or index.with_suffix(".json").exists()):
        parser.error("Index exists. Use --index-name or --overwrite-index.")

    if args.image_size not in (224, 448, 512) or args.storage_dtype not in ("float32", "float16"):
        parser.error("Invalid cache resolution or storage dtype")
    registry = DomainRegistry.from_files(args.domain or config["pilot_domains"])
    report = validate_dataset(args.annotations, registry, True, args.manifest, args.serialization_mode)
    items = report.require_valid()
    encoders = read_json("configs/encoders.json")
    settings = {kind: encoder_settings(kind, encoders[kind], args, config["expected_weights"])
                for kind in ("visual", "text")}
    rows, sources = plan(items, root, settings)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    torch.set_float32_matmul_precision("highest")
    stats = {
        "validated_annotations": len(items), "applicable_annotations": len(rows),
        "excluded_non_applicable": len(items) - len(rows),
        "unique_images": len(sources["visual"]), "unique_serialized_texts": len(sources["text"]),
        "index_records": len(rows), "device": str(device),
    }
    for kind, size in (("visual", args.visual_batch_size), ("text", args.text_batch_size)):
        print(f"Checking {kind} cache", flush=True)
        stats[kind] = extract_phase(root, settings[kind], sources[kind], size, device, args.rebuild)
        print(kind, stats[kind], flush=True)
    write_index(index, rows, args.overwrite_index)
    stats["feature_cache_bytes"] = sum(path.stat().st_size for kind in settings
                                       for path in (root / kind).rglob("*") if path.is_file())
    metadata = {"settings": settings, "index_sha256": file_hash(index), "statistics": stats,
                "options": vars(args), "domains": args.domain or config["pilot_domains"]}
    stats["total_seconds"] = perf_counter() - start
    write_json(index.with_suffix(".json"), metadata)
    print(json.dumps(stats, indent=2))
    print(index.relative_to(ROOT).as_posix())
    print("Feature Cache Build: SUCCESS")


if __name__ == "__main__":
    main()
