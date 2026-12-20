"""Runtime declarations and validated audit labels."""

from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True)
class LocalizedText:
    """One or both original strings, without trimming or translation."""

    tr: str | None = None
    en: str | None = None

    def __post_init__(self):
        if self.tr is None and self.en is None:
            raise ValueError("Supply at least one language")
        for value in (self.tr, self.en):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError("Each supplied translation must be nonempty text")


@dataclass(frozen=True)
class QuestionDefinition:
    id: str
    category: str
    question_en: str
    question_tr: str
    requirement_key: str
    evidence_criterion: str
    compliance_criterion: str
    single_image_supported: bool


@dataclass(frozen=True)
class EquipmentDefinition:
    equipment_id: str
    name: LocalizedText
    description: LocalizedText


@dataclass(frozen=True)
class ZoneDefinition:
    zone_id: str
    name: LocalizedText
    description: LocalizedText


@dataclass(frozen=True)
class WorkspaceDefinition:
    workspace_id: str
    name: LocalizedText
    workspace_type: str
    production_type: str
    revision: str
    description: LocalizedText
    equipment: tuple[EquipmentDefinition, ...]
    zones: tuple[ZoneDefinition, ...]
    language: str | None = None


@dataclass(frozen=True)
class WorkInstruction:
    instruction_id: str
    workspace_id: str
    revision: str
    operation: LocalizedText
    original_text: LocalizedText
    language: str | None = None


@dataclass(frozen=True)
class RequirementSpecification:
    requirement_id: str
    question_id: str
    instruction_id: str
    predicate: str
    operator: str
    zone: str
    text: LocalizedText
    applicable: bool
    subject: str | None = None
    value: int | tuple[int, int] | str | None = None


@dataclass(frozen=True)
class AuditContext:
    workspace: WorkspaceDefinition
    questions: tuple[QuestionDefinition, ...]
    instructions: tuple[WorkInstruction, ...]
    requirements: tuple[RequirementSpecification, ...]


class AuditStatus(str, Enum):
    COMPLIANT = "COMPLIANT"
    NON_COMPLIANT = "NON_COMPLIANT"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    NOT_APPLICABLE = "NOT_APPLICABLE"


LABELS = {
    AuditStatus.COMPLIANT: (True, True, True),
    AuditStatus.NON_COMPLIANT: (True, True, False),
    AuditStatus.INSUFFICIENT_EVIDENCE: (True, False, None),
    AuditStatus.NOT_APPLICABLE: (False, None, None),
}


@dataclass(frozen=True)
class AuditDecision:
    status: AuditStatus
    applicable: bool
    observable: bool | None
    compliant: bool | None

    def __post_init__(self):
        if not isinstance(self.status, AuditStatus):
            raise ValueError("Expected an AuditStatus")
        actual = (self.applicable, self.observable, self.compliant)
        if any(a is not b for a, b in zip(actual, LABELS[self.status])):
            raise ValueError(f"Inconsistent labels for {self.status.value}")

    @classmethod
    def from_status(cls, status: AuditStatus):
        return cls(status, *LABELS[status])
