"""Resolve individual records without loading encoders."""

from dataclasses import dataclass
from pathlib import Path

from ..domain.models import QuestionDefinition, RequirementSpecification, WorkspaceDefinition
from ..domain.serialization import serialize_requirement
from .schema import Sample, image_path


@dataclass(frozen=True)
class DatasetItem:
    image: Path
    workspace: WorkspaceDefinition
    question: QuestionDefinition
    requirement: RequirementSpecification
    text: str
    targets: dict
    metadata: dict

    @property
    def rule_key(self):
        rule = self.requirement
        return (self.workspace.workspace_id, self.workspace.revision, rule.question_id,
                rule.subject, rule.predicate, rule.operator, rule.value, rule.zone)


def load_item(sample: Sample, registry, mode="natural"):
    decision = sample.decision()
    context, question, rule = registry.resolve(sample)
    serialized = serialize_requirement(context, rule.requirement_id, mode, language=sample.language)
    targets = {
        "observable": decision.observable,
        "compliant": decision.compliant,
        "observability_loss_mask": int(decision.applicable),
        "compliance_loss_mask": int(decision.observable is True),
    }
    metadata = {key: getattr(sample, key) for key in (
        "sample_id", "scene_group", "semantic_group", "language", "split", "workspace_id",
        "workspace_revision", "instruction_id", "instruction_revision", "requirement_id", "question_id",
    )}
    metadata["serialization"] = serialized.metadata
    return DatasetItem(image_path(sample.image), context.workspace, question, rule,
                       serialized.text, targets, metadata)


def training_items(items):
    """Filter a validated collection before sampling either neural target."""
    return (item for item in items if item.targets["observability_loss_mask"])
