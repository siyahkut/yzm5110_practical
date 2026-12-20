"""Descriptive counts over accepted annotations, plus input and resolution totals."""

from collections import Counter, defaultdict


def _summary(items, total, missing):
    rules = defaultdict(set)
    languages = defaultdict(set)
    for item in items:
        rules[item.image].add(item.rule_key)
        languages[item.metadata["semantic_group"]].add(item.metadata["language"])
    return {
        "total_records": total,
        "accepted_annotations": len(items),
        "missing_configurations": missing,
        "unique_images": len(rules),
        "unique_scene_groups": len({item.metadata["scene_group"] for item in items}),
        "unique_semantic_groups": len(languages),
        "workspace_types": Counter(item.workspace.workspace_type for item in items),
        "production_types": Counter(item.workspace.production_type for item in items),
        "questions": Counter(item.question.id for item in items),
        "operators": Counter(item.requirement.operator for item in items),
        "languages": Counter(item.metadata["language"] for item in items),
        "splits": Counter(item.metadata["split"] for item in items),
        "applicable": sum(item.requirement.applicable for item in items),
        "not_applicable": sum(not item.requirement.applicable for item in items),
        "observable": sum(item.targets["observable"] is True for item in items),
        "insufficient_evidence": sum(item.targets["observable"] is False for item in items),
        "compliant": sum(item.targets["compliant"] is True for item in items),
        "non_compliant": sum(item.targets["compliant"] is False for item in items),
        "counterfactual_image_groups": sum(len(group) > 1 for group in rules.values()),
        "bilingual_semantic_groups": sum(len(group) == 2 for group in languages.values()),
    }


def statistics(report):
    return {
        "overall": _summary(report.items, sum(report.records.values()), sum(report.missing.values())),
        "by_split": {
            split: _summary([item for item in report.items if item.metadata["split"] == split],
                            report.records[split], report.missing[split])
            for split in ("train", "val", "test")
        },
    }
