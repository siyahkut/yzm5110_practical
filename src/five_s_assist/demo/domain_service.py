"""Read only the allowed split inventory. Never expose labels to the UI."""

import json
import re
from collections import defaultdict
from dataclasses import asdict, replace

from ..dataset.registry import DomainRegistry
from ..dataset.schema import image_path
from ..domain.models import LocalizedText
from ..domain.validation import parse_context, validate_context
from ..paths import repo_path


def inventory(lines):
    allowed = defaultdict(set)
    blocked = set()
    for line in lines:
        split = re.search(r'"split"\s*:\s*"([^"]+)"', line)
        image = re.search(r'"image"\s*:\s*"([^"]+)"', line)
        if not image:
            continue
        if not split or split[1] not in ("train", "val"):
            blocked.add(image[1])
            continue
        ws = re.search(r'"workspace_id"\s*:\s*"([\w-]+)"', line)
        if ws:
            allowed[ws[1]].add(image[1])
    return {k: sorted(v - blocked) for k, v in allowed.items() if v - blocked}


def discover(config):
    with repo_path(config["annotations"]).open(encoding="utf-8-sig") as stream:
        allowed = inventory(stream)
    bundles = [[f"data/domain/{part}/{key}.json" for part in ("workspaces", "instructions", "requirements")]
               for key in sorted(allowed)]
    if not bundles:
        raise ValueError("configuration")
    registry = DomainRegistry.from_files(bundles)
    return {c.workspace.workspace_id: c for c in registry.snapshots.values()}, allowed


def sample(samples, key, path):
    if path not in samples[key]:
        raise ValueError("image")
    return image_path(path).read_bytes()


def local(value, lang):
    return getattr(value, lang) or value.tr or value.en


def rules(context, instruction=None):
    return {r.requirement_id: r for r in context.requirements
            if instruction is None or r.instruction_id == instruction}


def export_context(context):
    data = asdict(context)
    del data["questions"]
    return json.dumps(data, ensure_ascii=False, indent=2)


def imported(raw, original, confirmed):
    if not confirmed or len(raw) > 512000:
        raise ValueError("confirm")
    data = json.loads(raw)
    if set(data) != {"workspace", "instructions", "requirements"}:
        raise ValueError("configuration")
    result = parse_context(**data, questions=[asdict(q) for q in original.questions])
    if result.workspace.workspace_id != original.workspace.workspace_id or not result.instructions:
        raise ValueError("configuration")
    return result


def edited(context, rule, revision, description, confirmed, equipment=None):
    if not confirmed:
        raise ValueError("confirm")
    old = rules(context).get(rule.requirement_id)
    if old and (old.question_id, old.subject, old.operator, old.value, old.zone) != (
            rule.question_id, rule.subject, rule.operator, rule.value, rule.zone):
        if any(getattr(rule.text, lang) and getattr(rule.text, lang) == getattr(old.text, lang)
               for lang in ("tr", "en")):
            raise ValueError("confirm")
    ws = context.workspace
    ws = replace(ws, description=description, equipment=ws.equipment + ((equipment,) if equipment else ()))
    instructions = tuple(replace(i, revision=revision) if i.instruction_id == rule.instruction_id else i
                         for i in context.instructions)
    merged = rules(context)
    merged[rule.requirement_id] = rule
    result = replace(context, workspace=ws, instructions=instructions, requirements=tuple(merged.values()))
    validate_context(result)
    return result


def remove(context, key):
    remaining = rules(context)
    del remaining[key]
    result = replace(context, requirements=tuple(remaining.values()))
    validate_context(result)
    return result
