"""Evaluate one explicit ROF experiment checkpoint on one split."""

import argparse

import torch

from five_s_assist.features.cache import write_json
from five_s_assist.paths import repo_path
from five_s_assist.training.checkpoints import load_checkpoint
from five_s_assist.training.baselines import majority_score, summarize
from five_s_assist.dataset.validation import file_hash
from five_s_assist.training.experiment import (
    SPLITS, ExperimentData, compatible, destination, device_for, enrich, read, score, subgroups,
)
from five_s_assist.training.experiment_reports import predictions
from five_s_assist.training.metrics import pair_metrics
from five_s_assist.training.reproducibility import seed_everything


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--index")
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output-dir")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    path = repo_path(args.checkpoint)
    info = read(path.with_suffix(".json"))
    config = info["training_config"]
    index = args.index or config["index"]
    data = ExperimentData(index)
    compatible(info, data)
    seed_everything(config["seed"])
    device = device_for(args.device)
    majority = info.get("model_id") == "majority_class"
    if majority != (path.suffix == ".json"):
        raise ValueError("Use majority.json or a neural .safetensors checkpoint")
    if not majority:
        model = load_checkpoint(path, device)
    name = args.output_dir or f"results/evaluations/{config['experiment_name']}_{path.stem}_{args.split}"
    output = destination(name, args.overwrite)
    if majority:
        metrics, rows = majority_score(info, data, args.split)
    else:
        metrics, rows = score(model, data.loader(args.split, config), device, config)
        metrics = dict(summarize(rows, args.split), losses=metrics["losses"])
    enrich(rows, data)
    pairs = pair_metrics(rows)
    write_json(output / "metrics.json", metrics)
    predictions(output, metrics, rows)
    fields = dict(workspace="workspace_id", question="question_id", operator="operator",
                  language="language", scene="scene_group")
    for group, field in fields.items():
        write_json(output / f"metrics_by_{group}.json", subgroups(rows, field, args.split))
    write_json(output / "bilingual_consistency.json", pairs.pop("bilingual"))
    write_json(output / "counterfactual_metrics.json", pairs)
    write_json(output / "evaluation_summary.json", dict(
        split=args.split, support=len(rows), checkpoint=args.checkpoint, sha256=file_hash(path),
        model_id=info.get("model_id", "rof_v1"), feature_settings=data.settings,
        epoch=info["epoch"], index=index, index_sha256=info["index_sha256"], device=str(device),
        observability_threshold=None if majority else config["observability_threshold"],
        compliance_threshold=None if majority else config["compliance_threshold"], splits=data.counts))
    print("Completed", args.split, len(rows), output)


if __name__ == "__main__":
    main()
