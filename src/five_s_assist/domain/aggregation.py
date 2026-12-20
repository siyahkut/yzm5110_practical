"""Question-level conjunction over a complete set of atomic decisions."""

from collections.abc import Mapping

from .models import AuditContext, AuditDecision, AuditStatus
from .validation import ConfigurationError, MissingConfiguration, requirements_for


def aggregate(context: AuditContext, question_id: str,
              decisions: Mapping[str, AuditDecision]) -> AuditDecision:
    rules = requirements_for(context, question_id)
    if not decisions:
        raise MissingConfiguration("Missing atomic decisions")
    expected = {rule.requirement_id for rule in rules}
    if expected - decisions.keys():
        raise MissingConfiguration("Missing decisions for configured requirements")
    if decisions.keys() - expected:
        raise ConfigurationError("Unexpected decisions for this question")
    statuses = set()
    for rule in rules:
        decision = decisions[rule.requirement_id]
        if not isinstance(decision, AuditDecision) or decision.applicable is not rule.applicable:
            raise ConfigurationError("Decision applicability conflicts with the requirement")
        if rule.applicable:
            statuses.add(decision.status)
    for status in (AuditStatus.NON_COMPLIANT, AuditStatus.INSUFFICIENT_EVIDENCE, AuditStatus.COMPLIANT):
        if status in statuses:
            return AuditDecision.from_status(status)
    return AuditDecision.from_status(AuditStatus.NOT_APPLICABLE)
