"""Statistical baseline and comparable audit diagnostics."""

from ..features.cache import write_json
from .metrics import LABELS, binary, classification, ratio, training_metrics
from .experiment_reports import predictions


def summarize(rows, split):
    majority = rows[0].get("model_id") == "majority_class"
    if majority:
        audit = classification([LABELS.index(r["ground_truth_status"]) for r in rows],
                               [LABELS.index(r["predicted_status"]) for r in rows], LABELS)
        result = dict(audit=audit, observability=None, conditional_compliance=None, losses=None)
    else:
        result = training_metrics(rows, include_pairs=False)
        if rows[0].get("model_id") == "rof_single_head":
            result["observability"] = binary([r["ground_truth_status"] != LABELS[2] for r in rows],
                                              [r["derived_observable"] for r in rows])
            result["diagnostic_source"] = "derived_from_three_class_logits"
    matrix = result["audit"]["confusion_matrix"]
    insufficient, negative = sum(matrix[2]), sum(matrix[1])
    result.update(scope=split, support=len(rows), diagnostics={
        "insufficient_evidence_recall": ratio(matrix[2][2], insufficient),
        "unsupported_decision_rate": ratio(sum(matrix[2][:2]), insufficient),
        "false_approval_rate": ratio(matrix[1][0], negative),
        "insufficient_predicted_compliant": matrix[2][0],
        "insufficient_count": insufficient, "non_compliant_count": negative,
    })
    return result


def majority_score(info, data, split):
    counts = info["class_counts"]
    label = info["selected_class"]
    if (set(counts) != set(LABELS) or any(type(n) is not int or n < 0 for n in counts.values())
            or sum(counts.values()) != data.counts["train"]["samples"] or label != max(LABELS, key=counts.get)):
        raise ValueError("Invalid majority artifact")
    rows = []
    for item in data.groups[split]:
        truth = 2 if not item["observable_target"] else int(not item["compliance_target"])
        row = {k: item[k] for k in ("sample_id", "language", "split", "scene_group", "semantic_group",
                                    "workspace_id", "workspace_revision", "instruction_id", "instruction_revision",
                                    "question_id", "requirement_id", "visual_cache_key")}
        rows.append(dict(row, model_id="majority_class", ground_truth_status=LABELS[truth],
                         predicted_status=label, observability_probability=None, compliance_probability=None))
    return summarize(rows, split), rows


def majority_fit(config, data, output):
    from ..models import build

    model = build("majority_class", config["architecture"]).fit(data.groups["train"])
    info = dict(model_id="majority_class", architecture=config["architecture"], training_config=config,
                trainable_parameters=0, total_parameters=0, class_counts=model.counts, selected_class=model.selected,
                labels=list(LABELS), index_sha256=data.info["index_sha256"], feature_settings=data.settings,
                splits=data.counts, epoch=None, best_epoch=None, loss_function=None)
    write_json(output / "config.resolved.json", config)
    write_json(output / "model_info.json", info)
    write_json(output / "majority.json", info)
    metrics, rows = majority_score(info, data, "val")
    write_json(output / "metrics.best.val.json", metrics)
    predictions(output, metrics, rows, ".best.val")
    write_json(output / "training_summary.json", dict(info, best_validation=metrics))
    print("Training counts", model.counts, "selected", model.selected)
