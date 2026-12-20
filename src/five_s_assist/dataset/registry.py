"""Exact, immutable domain snapshots for dataset resolution."""

from ..domain.validation import ConfigurationError, MissingConfiguration, load_context, validate_context

EXAMPLE = ("configs/domain/workspace.v2.example.json", "configs/domain/instruction.example.json",
           "configs/domain/requirements.example.json")


class DomainRegistry:
    def __init__(self, contexts):
        self.workspaces = {}
        self.instructions = {}
        self.questions = {}
        self.rules = {}
        self.snapshots = {}
        for context in contexts:
            validate_context(context)
            ws = context.workspace
            workspace_key = (ws.workspace_id, ws.revision)
            self._register(self.workspaces, workspace_key, ws)
            for question in context.questions:
                self._register(self.questions, question.id, question)
            for instruction in context.instructions:
                key = (ws.workspace_id, instruction.instruction_id, instruction.revision)
                self._register(self.instructions, key, instruction)
                rules = {r.requirement_id: r for r in context.requirements
                         if r.instruction_id == instruction.instruction_id}
                self._register(self.rules, key, rules)
                snapshot = (*workspace_key, instruction.instruction_id, instruction.revision)
                if snapshot in self.snapshots:
                    raise ConfigurationError(f"Ambiguous domain snapshot: {snapshot}")
                self.snapshots[snapshot] = context

    @staticmethod
    def _register(index, key, value):
        if key in index and index[key] != value:
            raise ConfigurationError(f"Conflicting definitions for {key}")
        index[key] = value

    @classmethod
    def from_files(cls, bundles=None):
        return cls(load_context(*bundle) for bundle in (bundles if bundles is not None else [EXAMPLE]))

    def resolve(self, sample):
        workspace = (sample.workspace_id, sample.workspace_revision)
        if workspace not in self.workspaces:
            raise MissingConfiguration(f"workspace_id/workspace_revision: unknown {workspace}")
        key = (sample.workspace_id, sample.instruction_id, sample.instruction_revision)
        snapshot = (*workspace, sample.instruction_id, sample.instruction_revision)
        if snapshot not in self.snapshots:
            raise MissingConfiguration(f"instruction_id/instruction_revision: unknown for workspace {snapshot}")
        rule = self.rules[key].get(sample.requirement_id)
        if rule is None:
            raise MissingConfiguration(f"requirement_id: unknown {sample.requirement_id}")
        if rule.question_id != sample.question_id:
            raise ConfigurationError("question_id: inconsistent with requirement_id")
        question = self.questions[sample.question_id]
        if not question.single_image_supported:
            raise ConfigurationError("question_id: temporal question requires audit history")
        if rule.applicable is not sample.applicable:
            raise ConfigurationError("applicable: inconsistent with requirement")
        return self.snapshots[snapshot], question, rule
