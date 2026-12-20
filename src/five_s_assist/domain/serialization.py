"""Canonical localized model input and separate language provenance."""

import json
from dataclasses import dataclass

from .models import AuditContext, LocalizedText
from .validation import ConfigurationError, validate_context

VERSION = "5S-v2"
HEADINGS = {
    "tr": ("Alan", "Ekipman", "Bölge", "Soru", "Gereksinim",
           "Özne", "Yüklem", "İşleç", "Değer", "Bölge kodu"),
    "en": ("Workspace", "Equipment", "Zone", "Question", "Requirement",
           "Subject", "Predicate", "Operator", "Value", "Zone code"),
}


@dataclass(frozen=True)
class SerializedRequirement:
    text: str
    metadata: dict


def serialize_requirement(context: AuditContext, requirement_id: str, mode="natural",
                          *, language: str, allow_fallback: bool = False) -> SerializedRequirement:
    if language not in ("tr", "en") or type(allow_fallback) is not bool:
        raise ValueError("Expected language tr or en and a boolean fallback flag")
    if mode not in ("natural", "structured"):
        raise ValueError("Expected natural or structured")
    validate_context(context)
    rule = next((r for r in context.requirements if r.requirement_id == requirement_id), None)
    if rule is None:
        raise ConfigurationError("Unknown requirement")
    ws = context.workspace
    question = next(q for q in context.questions if q.id == rule.question_id)
    zone = next(z for z in ws.zones if z.zone_id == rule.zone)
    equipment = next((e for e in ws.equipment if e.equipment_id == rule.subject), None)
    fallbacks = {}

    def local(field: str, value: LocalizedText) -> str:
        requested = getattr(value, language)
        if requested is not None:
            return requested
        if not allow_fallback:
            raise ConfigurationError(f"Missing {language} text for {field}")
        other = "en" if language == "tr" else "tr"
        fallbacks[field] = other
        return getattr(value, other)

    def describe(prefix, item):
        name = local(f"{prefix}.name", item.name)
        description = local(f"{prefix}.description", item.description)
        return f"{name} — {description}"

    headings = HEADINGS[language]
    lines = [f"{headings[0]}: {describe('workspace', ws)}"]
    if equipment:
        lines.append(f"{headings[1]}: {describe('equipment', equipment)}")
    lines.extend([
        f"{headings[2]}: {describe('zone', zone)}",
        f"{headings[3]}: {question.question_tr if language == 'tr' else question.question_en}",
        f"{headings[4]}: {local('requirement.text', rule.text)}",
    ])
    if mode == "structured":
        values = (rule.subject or "null", rule.predicate, rule.operator,
                  json.dumps(rule.value, ensure_ascii=False), rule.zone)
        lines.extend(f"{label}: {value}" for label, value in zip(headings[5:], values))
    metadata = {"version": VERSION, "mode": mode, "language": language, "fallbacks": fallbacks}
    return SerializedRequirement("\n".join(lines), metadata)
