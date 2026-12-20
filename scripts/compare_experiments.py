"""Compare saved predictions without loading any model or feature tensor."""

import argparse
import csv
from types import SimpleNamespace

from PIL import Image, ImageDraw, ImageFont

from five_s_assist.dataset.schema import json_lines
from five_s_assist.dataset.validation import file_hash
from five_s_assist.features.cache import write_json
from five_s_assist.paths import ROOT, repo_path
from five_s_assist.training.baselines import summarize
from five_s_assist.training.experiment import destination, enrich, read
from five_s_assist.training.metrics import pair_metrics


def signature(info, rows, split):
    population = {}
    for row in rows:
        sid = row["sample_id"]
        if row["split"] != split or sid in population:
            raise ValueError(f"Split mismatch or duplicate sample {sid}")
        population[sid] = (row["ground_truth_status"], row["visual_cache_key"], row["semantic_group"],
                           row["language"], row["question_id"], row["requirement_id"])
    if not population or len(population) != info["splits"][split]["samples"]:
        raise ValueError("Incomplete evaluation population")
    return dict(index=info["index_sha256"], settings=info["feature_settings"], split=split, population=population)


def check(reference, current):
    for key in reference:
        if reference[key] != current[key]:
            raise ValueError(f"Incompatible experiments: different {key}")


def extract(folder, split):
    if split == "val":
        info = read(folder / "training_summary.json")
        saved = read(folder / "metrics.best.val.json")
        path = folder / "predictions.best.val.jsonl"
        index = info["training_config"]["index"]
    else:
        info = read(folder / "evaluation_summary.json")
        if info["split"] != split:
            raise ValueError("Expected explicit test evaluation directory")
        saved = read(folder / "metrics.json")
        path = folder / "predictions.jsonl"
        index = info["index"]
    if saved["scope"] != split:
        raise ValueError("Wrong metrics split")
    rows = list(json_lines(path.relative_to(ROOT).as_posix()))
    identity = signature(info, rows, split)
    metrics = summarize(rows, split)
    if metrics["audit"]["confusion_matrix"] != saved["audit"]["confusion_matrix"]:
        raise ValueError(f"Saved metrics disagree with predictions in {folder}")
    if not all("rule" in row for row in rows):
        index_path = repo_path(index)
        metadata = read(index_path.with_suffix(".json"))
        if file_hash(index_path) != identity["index"] or metadata["settings"] != identity["settings"]:
            raise ValueError("Incompatible source index or feature settings")
        enrich(rows, SimpleNamespace(info=metadata))
    pairs = pair_metrics(rows)
    obs = metrics["observability"] or {}
    comp = metrics["conditional_compliance"] or {}
    row = dict(experiment=folder.name, model=info.get("model_id", "rof_v1"), split=split,
               support=len(rows), audit_macro_f1=metrics["audit"]["macro_f1"],
               audit_accuracy=metrics["audit"]["accuracy"], **metrics["diagnostics"],
               observability_accuracy=obs.get("accuracy"), observability_f1=obs.get("f1"),
               observability_macro_f1=obs.get("macro_f1"), compliance_accuracy=comp.get("accuracy"),
               compliance_f1=comp.get("f1"), compliance_support=comp.get("count"),
               bilingual_agreement_percent=pairs["bilingual"]["agreement_percent"],
               parameter_count=info.get("trainable_parameters"))
    for key in ("best_epoch", "training_seconds", "average_epoch_seconds", "gpu_peak_bytes",
                "gpu_peak_reserved_bytes", "total_parameters"):
        row[key] = info.get(key)
    for key, group in pairs.items():
        row[key + "_count"] = group["count"]
        row[key + "_joint_accuracy"] = group["joint_accuracy"]
    for label, stats in metrics["audit"]["per_class"].items():
        for key, value in stats.items():
            row[label.lower() + "_" + key] = value
    return identity, row, dict(metrics=metrics, pairs=pairs)


def chart(output, rows, key):
    image = Image.new("RGB", (1080, 80 + len(rows) * 48), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=16)
    draw.text((20, 16), key.replace("_", " ").title(), fill="black", font=font)
    maximum = max([1] + [r[key] or 0 for r in rows])
    for i, row in enumerate(rows):
        y = 60 + i * 48
        value = row[key]
        draw.text((20, y), row["experiment"], fill="#233853", font=font)
        if value:
            draw.rectangle((430, y, 430 + 520 * value / maximum, y + 19), fill="#287e86")
        label = "N/A" if value is None else str(value) if isinstance(value, int) else f"{value:.5f}"
        draw.text((970, y), label, fill="black", font=font)
    image.save(output / (key + ".png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=["val", "test"])
    parser.add_argument("--experiments", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    rows, details = [], []
    for name in args.experiments:
        identity, row, detail = extract(repo_path(name), args.split)
        if not rows:
            reference = identity
        check(reference, identity)
        rows.append(row)
        details.append(detail)
    output = destination(args.output_dir, False)
    write_json(output / "comparison.json", dict(index_sha256=reference["index"], split=args.split,
                                               feature_settings=reference["settings"], rows=rows, details=details))
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "comparison.md").open("w", encoding="utf-8") as stream:
        stream.write(f"# Saved {args.split} results\n\nN/A means unavailable or undefined.\n\n")
        stream.write("|Metric|" + "|".join(r["experiment"] for r in rows) + "|\n")
        stream.write("|---|" + "---:|" * len(rows) + "\n")
        for key in list(rows[0])[1:]:
            values = ["N/A" if r[key] is None else str(r[key]) for r in rows]
            stream.write("|" + key + "|" + "|".join(values) + "|\n")
    for key in ("audit_macro_f1", "audit_accuracy", "insufficient_evidence_recall",
                "unsupported_decision_rate", "parameter_count"):
        chart(output, rows, key)


if __name__ == "__main__":
    main()
