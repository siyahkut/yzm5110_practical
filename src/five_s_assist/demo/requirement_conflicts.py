"""Deterministic conflicts for simultaneous requirements. No model or UI dependencies."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

from ..domain.validation import ConfigurationError, validate_context


@dataclass(frozen=True)
class Scope:
    """Optional exact-match qualifiers not present in the current domain JSON."""
    unit: str | None = None
    spatial_scope: str | None = None
    conditions: tuple[str, ...] = ()


@dataclass(frozen=True)
class Conflict:
    ids: tuple[str, ...]
    predicate: str


def bounds(rule):
    """Inclusive integer bounds. None denotes no upper bound."""
    op, n = rule.operator, rule.value
    if op == "between":
        return n
    if op == "eq":
        return n, n
    if op in ("gt", "gte"):
        return n + int(op == "gt"), None
    if op in ("lt", "lte"):
        return 0, n - int(op == "lt")
    raise ConfigurationError("Unsupported quantity operator")


def quantity_members(group):
    # Every empty intersection has at most two binding interval bounds,
    # plus exclusions covering every integer between them. No large ranges
    # are materialized. Avoid including redundant bounds in a witness.
    intervals, excluded, members = {}, defaultdict(set), set()
    for rule in group:
        key = rule.requirement_id
        if rule.operator == "neq":
            excluded[rule.value].add(key)
            continue
        lo, hi = bounds(rule)
        if hi is not None and hi < lo:
            members.add(key)
        else:
            intervals[key] = (lo, hi)

    def witness(keys, lo, hi):
        if hi is None or hi - lo + 1 > len(excluded):
            return
        holes = [v for v in excluded if lo <= v <= hi]
        if hi < lo or len(holes) == hi - lo + 1:
            members.update(keys)
            for v in holes:
                members.update(excluded[v])

    for key, (lo, hi) in intervals.items():
        witness([key], lo, hi)
    for a, b in combinations(intervals, 2):
        left, right = intervals[a], intervals[b]
        lo = max(left[0], right[0])
        hi = min((v for v in (left[1], right[1]) if v is not None), default=None)
        if (lo, hi) not in (left, right):
            witness([a, b], lo, hi)
    return members


def detect(context, selected, scopes=None):
    """One validated workspace snapshot per call. Instruction IDs identify
    rules, not mutually exclusive conditions. Only identical scopes interact.
    """
    validate_context(context)
    ws = context.workspace
    rules = {r.requirement_id: r for r in context.requirements}
    groups = defaultdict(list)
    for key in dict.fromkeys(selected):
        if key not in rules:
            raise ConfigurationError("Unknown requirement")
        r = rules[key]
        if not r.applicable or r.predicate not in ("quantity", "presence"):
            continue
        scope = (scopes or {}).get(key, Scope())
        groups[ws.workspace_id, ws.revision, r.subject, r.zone, r.predicate, scope].append(r)

    conflicts = []
    for group in groups.values():
        predicate = group[0].predicate
        if predicate == "presence":
            if {r.operator for r in group} != {"exists", "not_exists"}:
                continue
            ids = tuple(r.requirement_id for r in group)
        else:
            members = quantity_members(group)
            ids = tuple(r.requirement_id for r in group if r.requirement_id in members)
        if ids:
            conflicts.append(Conflict(ids, predicate))
    return conflicts


def resolve(context, selected, keep, scopes=None):
    """Return a new maximal compatible selection. Never drop unrelated rules."""
    conflicts = detect(context, selected, scopes)
    involved = {key for group in conflicts for key in group.ids}
    keep = set(keep)
    if not keep <= involved or any(not keep.intersection(g.ids) for g in conflicts):
        raise ValueError("choose_keep")
    remaining = [k for k in selected if k not in involved or k in keep]
    if detect(context, remaining, scopes):
        raise ValueError("still_conflicting")
    removed = [k for k in selected if k not in remaining]
    if any(not detect(context, remaining + [k], scopes) for k in removed):
        raise ValueError("also_keep")
    return remaining, removed
