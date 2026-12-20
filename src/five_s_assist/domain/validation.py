"""Parse domain JSON and validate a complete runtime snapshot."""

import json
from dataclasses import fields

from ..paths import repo_path
from .models import (
    AuditContext, EquipmentDefinition, LocalizedText, QuestionDefinition, RequirementSpecification,
    WorkInstruction, WorkspaceDefinition, ZoneDefinition,
)


class ConfigurationError(ValueError):
    """Invalid or inconsistent configuration."""


class MissingConfiguration(ConfigurationError):
    """A requested configuration was not supplied."""


RULES = {
    "S1.01": ("presence", {"not_exists"}),
    "S1.02": ("presence", {"exists"}),
    "S1.03": ("quantity", {"eq", "neq", "lt", "lte", "gt", "gte", "between"}),
    "S2.01": ("location", {"located_in"}),
    "S2.02": ("passageway", {"is_clear"}),
    "S3.01": ("cleanliness", {"is_clean"}),
    "S3.02": ("waste", {"located_in"}),
    "S4.01": ("marking", {"exists", "is_legible"}),
    "S4.02": ("layout", {"matches"}),
    "S5.01": ("history", {"matches"}),
}


def _record(cls, data, language=None):
    if not isinstance(data, dict):
        raise ConfigurationError(f"Expected an object for {cls.__name__}")
    try:
        values = data.copy()
        for field in fields(cls):
            if field.type is LocalizedText and field.name in values:
                raw = values[field.name]
                if isinstance(raw, str) and language in ("tr", "en"):
                    raw = {language: raw}
                if not isinstance(raw, dict):
                    raise ConfigurationError(f"Expected localized text for {field.name}")
                values[field.name] = LocalizedText(**raw)
        return cls(**values)
    except (TypeError, ValueError) as error:
        raise ConfigurationError(str(error)) from error


def _array(data, name):
    if not isinstance(data, list):
        raise ConfigurationError(f"{name} must be a JSON array")
    return data


def parse_context(workspace, instructions, requirements, questions):
    if requirements is None or requirements == []:
        raise MissingConfiguration("No atomic requirements configured")
    if not isinstance(workspace, dict):
        raise ConfigurationError("Expected a workspace object")
    data = workspace.copy()
    for key, cls in (("equipment", EquipmentDefinition), ("zones", ZoneDefinition)):
        data[key] = tuple(_record(cls, item, data.get("language")) for item in _array(data.get(key), key))
    parsed_instructions = tuple(
        _record(WorkInstruction, item, item.get("language") if isinstance(item, dict) else None)
        for item in _array(instructions, "instructions")
    )
    languages = {key: item.language for key, item in _index(parsed_instructions, "instruction_id").items()}
    rules = []
    for item in _array(requirements, "requirements"):
        if isinstance(item, dict) and isinstance(item.get("value"), list):
            item = dict(item, value=tuple(item["value"]))
        key = item.get("instruction_id") if isinstance(item, dict) else None
        language = languages.get(key) if isinstance(key, str) else None
        rules.append(_record(RequirementSpecification, item, language))
    context = AuditContext(
        _record(WorkspaceDefinition, data, data.get("language")),
        tuple(_record(QuestionDefinition, q) for q in _array(questions, "questions")),
        parsed_instructions,
        tuple(rules),
    )
    validate_context(context)
    return context


def load_context(workspace, instructions, requirements, questions="configs/questions.json"):
    def read(path):
        try:
            return json.loads(repo_path(path).read_text(encoding="utf-8-sig"))
        except FileNotFoundError as error:
            raise MissingConfiguration(f"Missing file: {path}") from error
        except json.JSONDecodeError as error:
            raise ConfigurationError(f"Invalid JSON in {path}: {error}") from error

    return parse_context(read(workspace), read(instructions), read(requirements), read(questions))


def _index(records, key):
    result = {}
    for record in records:
        for field in fields(record):
            if field.type is LocalizedText and not isinstance(getattr(record, field.name), LocalizedText):
                raise ConfigurationError(f"Expected LocalizedText for {field.name}")
            if field.type is str:
                value = getattr(record, field.name)
                if not isinstance(value, str) or not value.strip():
                    raise ConfigurationError(f"Expected nonempty text for {field.name}")
        identifier = getattr(record, key)
        if identifier in result:
            raise ConfigurationError(f"Duplicate {key}: {identifier}")
        result[identifier] = record
    return result


def _count(value):
    return type(value) is int and value >= 0


def _validate_rule(rule, equipment, zones, instructions, questions):
    if rule.question_id not in questions or rule.question_id not in RULES:
        raise ConfigurationError(f"Unknown question: {rule.question_id}")
    if rule.instruction_id not in instructions:
        raise ConfigurationError(f"Unknown instruction: {rule.instruction_id}")
    if rule.zone not in zones:
        raise ConfigurationError(f"Unknown zone: {rule.zone}")
    if type(rule.applicable) is not bool:
        raise ConfigurationError("applicable must be a boolean")
    predicate, operators = RULES[rule.question_id]
    if rule.predicate != predicate or rule.operator not in operators:
        raise ConfigurationError(f"Incompatible predicate/operator for {rule.question_id}")
    if rule.subject is not None or predicate in {"presence", "quantity", "location", "marking"}:
        if not isinstance(rule.subject, str) or rule.subject not in equipment:
            raise ConfigurationError(f"Unknown or missing equipment: {rule.subject}")
    value = rule.value
    if rule.operator == "between":
        if not (isinstance(value, tuple) and len(value) == 2 and all(map(_count, value))
                and value[0] <= value[1]):
            raise ConfigurationError("Expected inclusive range [min, max] of nonnegative integers")
    elif predicate == "quantity":
        if not _count(value):
            raise ConfigurationError("Quantity must be a nonnegative integer")
    elif rule.operator == "matches":
        if not isinstance(value, str) or not value.strip():
            raise ConfigurationError("matches requires a nonempty textual standard")
    elif value is not None:
        raise ConfigurationError(f"{rule.operator} takes no value")


def validate_context(context: AuditContext):
    ws = context.workspace
    _index([ws], "workspace_id")
    if ws.language not in (None, "tr", "en"):
        raise ConfigurationError("Workspace language must be tr or en")
    zones = _index(ws.zones, "zone_id")
    equipment = _index(ws.equipment, "equipment_id")
    questions = _index(context.questions, "id")
    for q in questions.values():
        if q.id not in RULES or q.single_image_supported is not (q.id != "S5.01"):
            raise ConfigurationError(f"Invalid question or single-image policy: {q.id}")
    instructions = _index(context.instructions, "instruction_id")
    for instruction in instructions.values():
        if instruction.workspace_id != ws.workspace_id or instruction.language not in (None, "tr", "en"):
            raise ConfigurationError("Instruction workspace mismatch or unsupported language")
    if not context.requirements:
        raise MissingConfiguration("No atomic requirements configured")
    for rule in _index(context.requirements, "requirement_id").values():
        _validate_rule(rule, equipment, zones, instructions, questions)


def requirements_for(context: AuditContext, question_id: str):
    validate_context(context)
    if not any(q.id == question_id for q in context.questions):
        raise ConfigurationError(f"Unknown question: {question_id}")
    rules = tuple(r for r in context.requirements if r.question_id == question_id)
    if not rules:
        raise MissingConfiguration(f"No configuration for {question_id}")
    return rules
