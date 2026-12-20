"""Re-score saved MNT-001 training predictions without loading model weights."""

import json

from five_s_assist.dataset.schema import json_lines
from five_s_assist.dataset.validation import file_hash
from five_s_assist.paths import repo_path
from five_s_assist.training.metrics import counterfactual_metrics, resolve_pilot

RUN = "results/training/rof_v1_pilot"
INDEX = "data/features/indexes/mnt_001_natural.jsonl"


def main():
    output = repo_path(RUN) / "counterfactual_evaluation.json"
    if output.exists():
        raise FileExistsError(f"Preserving existing report: {output}")
    info = json.loads(repo_path(f"{RUN}/model_info.json").read_text(encoding="utf-8-sig"))
    digest = file_hash(repo_path(INDEX))
    if digest != info["index_sha256"]:
        raise ValueError("Cache index differs from the training run")
    index = {}
    for item in json_lines(INDEX):
        if item["split"] == "train":
            sid = item["sample_id"]
            if sid in index:
                raise ValueError(f"Duplicate cache index entry: {sid}")
            index[sid] = item

    fields = {"sample_id", "visual_cache_key", "ground_truth_status", "predicted_status",
              "workspace_id", "workspace_revision", "language", "question_id", "instruction_id",
              "instruction_revision", "requirement_id", "split", "semantic_group", "scene_group"}
    predictions = {}
    for line, row in enumerate(json_lines(f"{RUN}/predictions.jsonl"), 1):
        missing = sorted(k for k in fields if not isinstance(row.get(k), str) or not row[k].strip())
        if missing:
            raise ValueError(f"Prediction {line}: missing or invalid fields {missing}")
        sid = row["sample_id"]
        if sid not in index or row["visual_cache_key"] != index[sid]["visual_cache_key"]:
            raise ValueError(f"{sid}: sample or visual identity mismatch")
        if predictions.setdefault(sid, row) != row:
            raise ValueError(f"{sid}: conflicting predictions")
    if not index or predictions.keys() != index.keys():
        raise ValueError(f"Empty index or missing predictions: {sorted(index.keys() - predictions.keys())}")

    rows = resolve_pilot(predictions.values())
    for row in rows:
        item = index[row["sample_id"]]
        for field in fields - {"ground_truth_status", "predicted_status"}:
            if row[field] != item[field]:
                raise ValueError(f"{row['sample_id']}: inconsistent index field {field}")
        truth = row["ground_truth_status"]
        observable = truth != "INSUFFICIENT_EVIDENCE"
        compliant = (truth == "COMPLIANT") if observable else None
        if item["observable_target"] is not observable or item["compliance_target"] is not compliant:
            raise ValueError(f"{row['sample_id']}: inconsistent index targets")

    report = {
        "scope": "training_set", "index_sha256": digest, "samples": len(rows),
        "note": "Pairs share samples and images and are not independent statistical observations.",
        "transition_order": "ascending sample_id",
        **counterfactual_metrics(rows),
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    for name in ("counterfactual", "observability_counterfactual"):
        result = report[name]
        print(name, {key: value for key, value in result.items() if not isinstance(value, (dict, list))})
    print(output)


if __name__ == "__main__":
    main()
