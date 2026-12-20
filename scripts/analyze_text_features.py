"""Explore BGE-M3 sentence geometry without inferring logical equivalence."""

import argparse
import csv
import hashlib
import json
import os
import platform
from pathlib import Path
from importlib.metadata import version
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from five_s_assist.analysis.similarity import cosine_similarity
from five_s_assist.encoders.text_encoder import TextEncoder
from five_s_assist.paths import ROOT, repo_path

EXPECTED_SHA256 = "993b2248881724788dcab8c644a91dfd63584b6e5604ff2037cb5541e1e38e7e"
BATCH_SIZE = 8
FIELDS = ("id", "category", "text_a", "text_b", "expected_logical_relation", "description")


def read_cases(path):
    cases = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("Expected a nonempty JSON array of cases")
    seen = set()
    for index, case in enumerate(cases):
        if not isinstance(case, dict) or not all(
            isinstance(case.get(key), str) and case[key].strip() for key in FIELDS
        ):
            raise ValueError(f"Case {index} requires nonempty strings for {FIELDS}")
        if case["id"] in seen:
            raise ValueError(f"Duplicate case ID: {case['id']}")
        seen.add(case["id"])
    return cases


def encode_sentences(encoder, sentences):
    records, batches = [], []
    for start in range(0, len(sentences), BATCH_SIZE):
        texts = sentences[start:start + BATCH_SIZE]
        result = encoder.encode(texts)
        vectors = result["embeddings"].cpu()
        if vectors.shape != (len(texts), 1024) or not torch.isfinite(vectors).all():
            raise ValueError("Expected one finite 1024-dimensional embedding per sentence")
        norms = torch.linalg.vector_norm(vectors, dim=1)
        torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=1e-5)
        batches.append(vectors)
        for text, ids, mask in zip(texts, result["input_ids"].cpu(), result["attention_mask"].cpu()):
            tokens = encoder.tokenizer.convert_ids_to_tokens(ids[mask.bool()].tolist())
            records.append({
                "id": f"T{len(records) + 1:02d}", "text": text, "tokens": tokens,
                "token_count": len(tokens), "padded_length": len(ids),
            })
    return records, torch.cat(batches)


def compare_pairs(cases, records, vectors, matrix):
    indices = {record["text"]: i for i, record in enumerate(records)}
    rows = []
    for case in cases:
        i, j = indices[case["text_a"]], indices[case["text_b"]]
        a, b = vectors[i], vectors[j]
        cosine = cosine_similarity(a, b)
        distance = torch.linalg.vector_norm(a - b)
        # For unit vectors, expanding the squared norm gives 2 - 2 <a, b>.
        torch.testing.assert_close(distance.square(), 2 - 2 * cosine, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(matrix[i, j], cosine, atol=2e-6, rtol=1e-5)
        row = {key: case[key] for key in FIELDS}
        print(f"\nCase {case['id']} | {case['category']}")
        for side, record in (("a", records[i]), ("b", records[j])):
            row[f"id_{side}"] = record["id"]
            row[f"token_count_{side}"] = record["token_count"]
            print(f"Text {side.upper()} ({record['id']}): {record['text']}")
            print(f"Tokens ({record['token_count']}): {record['tokens']}")
        print(f"Expected logical relation: {case['expected_logical_relation']}")
        row.update(cosine_similarity=cosine.item(), cosine_distance=1 - cosine.item(),
                   euclidean_distance=distance.item())
        print(f"Cosine similarity: {cosine.item():.7f}   Cosine distance: {row['cosine_distance']:.7f}"
              f"   Euclidean distance: {distance.item():.7f}")
        rows.append(row)
    return rows


def color(value):
    # Common blue / neutral / orange scale for both charts.
    endpoint = (27, 78, 145) if value < 0 else (160, 57, 12)
    return tuple(round(248 + abs(value) * (channel - 248)) for channel in endpoint)


def draw_charts(folder, pairs, labels, matrix):
    font = ImageFont.load_default(size=16)
    title = ImageFont.load_default(size=22)
    ink = "#14273b"
    left = max(125, int(max(font.getlength(row["id"]) for row in pairs)) + 45)
    chart = Image.new("RGB", (left + 810, 116 + 46 * len(pairs)), "white")
    draw = ImageDraw.Draw(chart)
    draw.text((22, 14), "BGE-M3  /  Cosine similarity by case", font=title, fill=ink)
    center = left + 340
    for tick in (-1, -0.5, 0, 0.5, 1):
        x = center + int(340 * tick)
        draw.text((x, 62), f"{tick:+.1f}", font=font, anchor="mm", fill=ink)
        draw.line((x, 80, x, chart.height - 22), fill=ink if tick == 0 else "#d7dfe6")
    for i, pair in enumerate(pairs):
        y = 99 + 46 * i
        value = pair["cosine_similarity"]
        x = center + round(340 * value)
        draw.text((22, y), pair["id"], font=font, anchor="lm", fill=ink)
        draw.rectangle((min(x, center), y - 10, max(x, center), y + 10), fill=color(value))
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=ink)
        draw.text((left + 710, y), f"{value:+.5f}", font=font, anchor="lm", fill=ink)
    chart.save(folder / "pair_similarity_chart.png")

    width, height = 78, 42
    image = Image.new("RGB", (max(540, 100 + len(labels) * width), 146 + len(labels) * height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((20, 12), "BGE-M3  /  Pairwise cosine similarity", font=title, fill=ink)
    for step in range(401):
        x = 80 + step
        draw.line((x, 51, x, 64), fill=color(step / 200 - 1))
    for offset, label in ((0, "-1"), (200, "0"), (400, "+1")):
        draw.text((80 + offset, 78), label, fill=ink, font=font, anchor="mm")
    for i, label in enumerate(labels):
        draw.text((80 + width * i + width // 2, 106), label, font=font, anchor="mm", fill=ink)
        draw.text((40, 125 + height * i + height // 2), label, font=font, anchor="mm", fill=ink)
        for j, value in enumerate(matrix[i]):
            x, y = 80 + j * width, 125 + i * height
            draw.rectangle((x, y, x + width - 2, y + height - 2), fill=color(value))
            draw.text((x + width // 2, y + height // 2), f"{value:.3f}", font=font,
                      anchor="mm", fill="white" if abs(value) > 0.65 else ink)
    image.save(folder / "similarity_matrix.png")


def save_results(folder, pairs, records, labels, matrix, metadata):
    for name, data in (("pair_results", pairs), ("all_texts", records), ("metadata", metadata)):
        payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
        (folder / f"{name}.json").write_text(payload + "\n", encoding="utf-8")
    with (folder / "pair_results.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    with (folder / "similarity_matrix.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", *labels])
        for label, values in zip(labels, matrix):
            writer.writerow([label, *values])
    np.save(folder / "similarity_matrix.npy", matrix, allow_pickle=False)
    draw_charts(folder, pairs, labels, matrix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default="configs/experiments/text_similarity_cases.json")
    parser.add_argument("--output-dir", default="results/text_analysis/logical_similarity")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    output = repo_path(args.output_dir)
    cases_path = repo_path(args.cases)
    if output == ROOT or (output.exists() and not output.is_dir()):
        parser.error("Choose a project subdirectory for results")
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        parser.error("Output directory is not empty. Choose another directory or use --overwrite.")
    cases = read_cases(cases_path)
    config = json.loads(repo_path("configs/encoders.json").read_text(encoding="utf-8"))["text"]
    digest = hashlib.sha256()
    with (repo_path(config["model_path"]) / "model.safetensors").open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    print(f"Model SHA-256: {digest.hexdigest()}", flush=True)
    if digest.hexdigest() != EXPECTED_SHA256:
        print("Warning: weights differ from the specified refs/pr/1 checksum.")

    torch.set_float32_matmul_precision("highest")
    encoder = TextEncoder(config["model_path"], max_length=config["max_length"],
                          normalize=config["normalize"], device=None if args.device == "auto" else args.device)
    info = encoder.get_info()
    if not info["frozen"] or not info["normalize"] or info["pooling"] != "cls" or encoder.model.training:
        raise RuntimeError("Expected frozen, normalized CLS embeddings in evaluation mode")
    sentences = list(dict.fromkeys(case[key] for case in cases for key in ("text_a", "text_b")))
    records, vectors = encode_sentences(encoder, sentences)
    # Unit-normalized rows make one matrix multiplication sufficient for all pairs.
    matrix = (vectors @ vectors.T).clamp(-1, 1)
    torch.testing.assert_close(matrix.diagonal(), torch.ones(len(records)), atol=2e-6, rtol=1e-5)
    pairs = compare_pairs(cases, records, vectors, matrix)
    labels = [record["id"] for record in records]
    print("\nCosine matrix (sentence IDs in all_texts.json)")
    print("     " + "".join(f"{label:>9}" for label in labels))
    for label, values in zip(labels, matrix.tolist()):
        print(f"{label:<5}" + "".join(f"{value:9.5f}" for value in values))
    print("Logical relations are supplied annotations. Cosine similarity alone cannot establish equivalence.")
    metadata = {
        "model_id": config["model_id"], "model_info": info, "weights_sha256": digest.hexdigest(),
        "matches_supplied_refs_pr_1_hash": digest.hexdigest() == EXPECTED_SHA256,
        "cases": args.cases, "batch_size": BATCH_SIZE, "matrix_order": labels,
        "sequence_lengths": {r["id"]: r["token_count"] for r in records},
        "preprocessing": {"tokenizer": type(encoder.tokenizer).__name__, "truncation": False,
                          "padding": "longest per batch", "padding_side": encoder.tokenizer.padding_side,
                          "special_tokens_included": True, "max_length": encoder.max_length},
        "versions": {lib: version(lib) for lib in ("torch", "transformers", "tokenizers", "safetensors", "numpy", "Pillow")},
        "python": platform.python_version(), "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(encoder.device) if encoder.device.type == "cuda" else None,
        "matrix_device": str(matrix.device),
        "interpretation": "Similarity alone cannot establish logical equivalence or contradiction.",
    }
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        staging = Path(temporary)
        save_results(staging, pairs, records, labels, matrix.numpy(), metadata)
        for source in staging.iterdir():
            destination = output / source.name
            if destination == cases_path or destination.is_symlink():
                raise ValueError(f"Unsafe destination: {destination}")
            if args.overwrite:
                os.replace(source, destination)
            else:
                os.link(source, destination)
    print(f"Saved results in {output.relative_to(ROOT).as_posix()}")
    print("Text Feature Analysis: SUCCESS")


if __name__ == "__main__":
    main()

