"""Training-set metrics. Rows are ground truth and columns are predictions."""

from collections import defaultdict
from itertools import combinations, product

LABELS = ("COMPLIANT", "NON_COMPLIANT", "INSUFFICIENT_EVIDENCE")


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def classification(truth, predicted, labels):
    if len(truth) != len(predicted):
        raise ValueError("Mismatched prediction count")
    matrix = [[0] * len(labels) for _ in labels]
    for actual, guess in zip(truth, predicted):
        matrix[actual][guess] += 1
    per_class = {}
    for i, label in enumerate(labels):
        tp = matrix[i][i]
        support = sum(matrix[i])
        positives = sum(row[i] for row in matrix)
        per_class[label] = {
            "support": support, "predicted_count": positives,
            "precision": ratio(tp, positives), "recall": ratio(tp, support),
            "f1": ratio(2 * tp, support + positives),
        }
    f1s = [item["f1"] for item in per_class.values() if item["f1"] is not None]
    return {"count": len(truth), "labels": list(labels), "confusion_matrix": matrix,
            "accuracy": ratio(sum(matrix[i][i] for i in range(len(labels))), len(truth)),
            "per_class": per_class, "macro_f1": ratio(sum(f1s), len(f1s)), "macro_classes": len(f1s)}


def binary(truth, predicted):
    result = classification(truth, predicted, ("negative", "positive"))
    result.update(result["per_class"]["positive"])
    return result


def resolve_pilot(rows):
    """Join prediction metadata to validated pilot annotations without model inputs."""
    from ..dataset.registry import DomainRegistry
    from ..dataset.schema import Sample, json_lines

    bundle = tuple(f"data/domain/{part}/mnt_001.json"
                   for part in ("workspaces", "instructions", "requirements"))
    registry = DomainRegistry.from_files([bundle])
    samples = {}
    for raw in json_lines("data/annotations/mnt_001.jsonl"):
        sample = Sample.parse(raw)
        if sample.sample_id in samples:
            raise ValueError(f"Duplicate annotation: {sample.sample_id}")
        samples[sample.sample_id] = sample

    fields = ("workspace_id", "workspace_revision", "instruction_id", "instruction_revision",
              "question_id", "requirement_id", "language", "split", "scene_group", "semantic_group")
    resolved = []
    for row in rows:
        sid = row["sample_id"]
        if sid not in samples:
            raise ValueError(f"No pilot annotation for {sid}")
        sample = samples[sid]
        for field in fields:
            if row.get(field) != getattr(sample, field):
                raise ValueError(f"{sid}: missing or inconsistent {field}")
        if not sample.applicable or row["ground_truth_status"] != sample.decision().status.value:
            raise ValueError(f"{sid}: inconsistent ground truth")
        _, _, rule = registry.resolve(sample)
        structure = {k: getattr(rule, k) for k in ("subject", "predicate", "zone", "operator", "value")}
        resolved.append(dict(row, rule=structure))
    return resolved


def intervention(a, b):
    # Subject and predicate are held fixed by the grouping key.
    if a["predicate"] == "location" and a["zone"] != b["zone"]:
        if a["operator"] == b["operator"] and a["value"] == b["value"]:
            return "location"
    if a["zone"] != b["zone"]:
        return None
    if a["value"] != b["value"]:
        if a["predicate"] != "quantity":
            return None
        return "quantity" if a["operator"] == b["operator"] else "quantity_and_operator"
    if a["operator"] != b["operator"]:
        return "operator"
    return None


def pair_counts(entries):
    correct = sum(item["jointly_correct"] for item in entries)
    return {"count": len(entries), "jointly_correct": correct,
            "joint_accuracy": ratio(correct, len(entries))}


def contrast_summary(entries):
    def stats(items):
        changes = sum(not item["same_prediction"] for item in items)
        return {**pair_counts(items), "prediction_changes": changes,
                "prediction_change_rate": ratio(changes, len(items))}

    result = {**stats(entries), "pairs": entries}
    for field in ("question_id", "intervention_type", "language", "ground_truth_transition"):
        groups = defaultdict(list)
        for item in entries:
            groups[item[field]].append(item)
        key = "by_question" if field == "question_id" else "by_" + field
        result[key] = {name: stats(items) for name, items in sorted(groups.items())}
    return result


def counterfactual_metrics(rows):
    """Use resolved rules for fixtures or resolve the MNT-001 pilot automatically."""
    unique = {}
    for row in rows:
        sid = row["sample_id"]
        if unique.setdefault(sid, row) != row:
            raise ValueError(f"Conflicting predictions for {sid}")
    ordered = [unique[sid] for sid in sorted(unique)]
    if any("rule" not in row for row in ordered):
        ordered = resolve_pilot(ordered)

    groups = defaultdict(list)
    for row in ordered:
        rule = row["rule"]
        if row["ground_truth_status"] not in LABELS or row["predicted_status"] not in LABELS:
            raise ValueError(f"Invalid status for {row['sample_id']}")
        if not row.get("visual_cache_key"):
            raise ValueError(f"Missing visual_cache_key for {row['sample_id']}")
        key = tuple(row[k] for k in ("visual_cache_key", "workspace_id", "workspace_revision",
                                     "language", "question_id"))
        groups[key, rule["subject"], rule["predicate"]].append(row)

    compliance, visibility = [], []
    for group in groups.values():
        for a, b in combinations(group, 2):
            truth = [a["ground_truth_status"], b["ground_truth_status"]]
            if truth[0] == truth[1]:
                continue
            kind = intervention(a["rule"], b["rule"])
            if not kind:
                continue
            guesses = [a["predicted_status"], b["predicted_status"]]
            # Applicable records have observable=False exactly for insufficient evidence.
            target = visibility if LABELS[2] in truth else compliance
            target.append({
                "samples": [a["sample_id"], b["sample_id"]],
                "requirements": [r["requirement_id"] for r in (a, b)],
                "instructions": [r["instruction_id"] for r in (a, b)],
                "rules": [a["rule"], b["rule"]], "visual_cache_key": a["visual_cache_key"],
                "language": a["language"], "question_id": a["question_id"],
                "intervention_type": kind, "ground_truth_transition": " -> ".join(truth),
                "ground_truth": truth, "predictions": guesses,
                "same_prediction": guesses[0] == guesses[1], "jointly_correct": guesses == truth,
            })
    return {"counterfactual": contrast_summary(compliance),
            "observability_counterfactual": contrast_summary(visibility)}


def pair_metrics(rows):
    bilingual = defaultdict(lambda: defaultdict(list))
    for row in rows:
        bilingual[row["semantic_group"]][row["language"]].append(row)
    pairs = [
        {"samples": [a["sample_id"], b["sample_id"]],
         "same_prediction": a["predicted_status"] == b["predicted_status"],
         "jointly_correct": all(r["predicted_status"] == r["ground_truth_status"] for r in (a, b))}
        for group in bilingual.values() for a, b in product(group["tr"], group["en"])
    ]
    languages = {**pair_counts(pairs), "pairs": pairs}
    languages["agreement_percent"] = ratio(100 * sum(p["same_prediction"] for p in pairs), len(pairs))
    return {"bilingual": languages, **counterfactual_metrics(rows)}


def training_metrics(rows, include_pairs=True):
    visible = [r for r in rows if r["ground_truth_status"] != LABELS[2]]
    result = {
        "scope": "training_set",
        "observability": binary([r["ground_truth_status"] != LABELS[2] for r in rows],
                                [r["predicted_status"] != LABELS[2] for r in rows]),
        "conditional_compliance": binary([r["ground_truth_status"] == LABELS[0] for r in visible],
                                         [r["predicted_compliant"] for r in visible]),
        "audit": classification([LABELS.index(r["ground_truth_status"]) for r in rows],
                                [LABELS.index(r["predicted_status"]) for r in rows], LABELS),
    }
    if include_pairs:
        result.update(pair_metrics(rows))
    return result
