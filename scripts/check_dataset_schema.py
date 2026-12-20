"""Exercise dataset contracts with in-memory fixtures and no model imports."""

import unittest
from dataclasses import replace

from five_s_assist.dataset.loader import training_items
from five_s_assist.dataset.registry import DomainRegistry, EXAMPLE
from five_s_assist.dataset.schema import Sample, json_lines, read_manifest
from five_s_assist.dataset.statistics import statistics
from five_s_assist.dataset.validation import validate_records
from five_s_assist.domain.models import LocalizedText
from five_s_assist.domain.validation import load_context
from five_s_assist.validation import validate


class SchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = load_context(*EXAMPLE)
        cls.rule = cls.context.requirements[0]
        cls.registry = DomainRegistry([cls.context])
        cls.base = next(json_lines("data/annotations/template.v2.jsonl"))

    def row(self, **changes):
        return {**self.base, **changes}

    def other(self, **changes):
        return {**self.base, "sample_id": "other", "image": "data/images/other.jpg",
                "semantic_group": "other_meaning", "scene_group": "other_scene", "split": "test", **changes}

    def report(self, *rows, registry=None, **options):
        return validate_records(rows, registry or self.registry, check_images=False, **options)

    def item(self, **changes):
        return self.report(self.row(**changes)).require_valid()[0]

    def invalid(self, field, *rows):
        report = self.report(*rows)
        self.assertIn(field, "\n".join(report.errors))
        self.assertIn("sample_id", report.errors[0])

    def inactive(self):
        context = replace(self.context, requirements=(replace(self.rule, applicable=False),))
        return self.report(self.row(applicable=False, observable=None),
                           registry=DomainRegistry([context])).require_valid()

    def revised(self):
        instruction = replace(self.context.instructions[0], revision="2",
                              original_text=LocalizedText(en="Exactly three screwdrivers on the workbench."))
        rule = replace(self.rule, value=3, text=instruction.original_text)
        return replace(self.context, instructions=(instruction,), requirements=(rule,))

    def test_01_valid(self):
        self.assertEqual(self.item().question.id, "S1.03")

    def test_02_missing(self):
        for key in self.base:
            row = self.row()
            del row[key]
            self.invalid(key, row)

    def test_03_version(self):
        self.invalid("schema_version", self.row(schema_version="1.0"))

    def test_04_language(self):
        self.invalid("language", self.row(language="de"))

    def test_05_split(self):
        self.invalid("split", self.row(split="dev"))

    def test_06_duplicate(self):
        self.invalid("duplicate", self.row(), self.row())

    def test_07_workspace(self):
        self.invalid("workspace_id", self.row(workspace_id="missing"))

    def test_08_workspace_revision(self):
        self.invalid("workspace_revision", self.row(workspace_revision="latest"))

    def test_09_instruction(self):
        self.invalid("instruction_id", self.row(instruction_id="missing"))

    def test_10_instruction_revision(self):
        self.invalid("instruction_revision", self.row(instruction_revision="99"))

    def test_11_requirement(self):
        self.invalid("requirement_id", self.row(requirement_id="unknown"))

    def test_12_question(self):
        self.invalid("question_id", self.row(question_id="S1.02"))

    def test_13_workspace_instruction(self):
        instruction = replace(self.context.instructions[0], workspace_id="other")
        with self.assertRaisesRegex(ValueError, "workspace mismatch"):
            DomainRegistry([replace(self.context, instructions=(instruction,))])

    def test_14_compliant(self):
        self.assertIs(self.item(observable=True, compliant=True).targets["compliant"], True)

    def test_15_noncompliant(self):
        self.assertIs(self.item(observable=True, compliant=False).targets["compliant"], False)

    def test_16_insufficient(self):
        self.assertIsNone(self.item().targets["compliant"])

    def test_17_inactive(self):
        self.assertIsNone(self.inactive()[0].targets["observable"])

    def test_18_labels(self):
        self.invalid("compliant", self.row(compliant=False))
        self.invalid("observable", self.row(observable=True))
        self.invalid("applicable", self.row(applicable=1))

    def test_19_temporal(self):
        rule = replace(self.rule, question_id="S5.01", predicate="history", operator="matches", value="history")
        registry = DomainRegistry([replace(self.context, requirements=(rule,))])
        self.assertIn("temporal", self.report(self.row(question_id="S5.01"), registry=registry).errors[0])

    def test_20_missing_image(self):
        result = validate_records([self.row(image="data/images/__missing_v2_fixture__.jpg")], self.registry)
        self.assertIn("image: missing", result.errors[0])

    def test_21_traversal(self):
        self.invalid("image", self.row(image="data/images/../pilot/x.jpg"))

    def test_22_schema_only(self):
        self.assertEqual(len(self.report(self.row()).require_valid()), 1)

    def test_23_image_leak(self):
        self.invalid("image", self.row(), self.other(image=self.base["image"]))

    def test_24_scene_leak(self):
        self.invalid("scene_group", self.row(), self.other(scene_group=self.base["scene_group"]))

    def test_25_semantic_leak(self):
        self.invalid("semantic_group", self.row(), self.other(semantic_group=self.base["semantic_group"]))

    def test_26_hash_leak(self):
        from five_s_assist.dataset.schema import image_path
        rows = [self.row(), self.other()]
        provenance = {image_path(row["image"]): dict(scene_group=row["scene_group"], image_sha256="a" * 64)
                      for row in rows}
        self.assertIn("image_sha256", self.report(*rows, provenance=provenance).errors[0])

    def test_27_counterfactual(self):
        registry = DomainRegistry([self.context, self.revised()])
        a = self.row(observable=True, compliant=True)
        b = self.row(sample_id="changed", language="en", instruction_revision="2",
                     semantic_group="three", observable=True, compliant=False)
        items = self.report(a, b, registry=registry).require_valid()
        self.assertEqual([item.requirement.value for item in items], [2, 3])
        b["semantic_group"] = a["semantic_group"]
        self.assertIn("semantic_group", self.report(a, b, registry=registry).errors[0])

    def test_28_bilingual(self):
        other = self.row(sample_id="english", language="en")
        self.assertEqual(len(self.report(self.row(), other).require_valid()), 2)
        self.invalid("semantic_group", self.row(), dict(other, semantic_group="different"))

    def test_29_conflicting_labels(self):
        self.invalid("compliant", self.row(), self.row(sample_id="en", language="en",
                                                       observable=True, compliant=True))

    def test_30_natural(self):
        self.assertIn(self.rule.text.tr, self.item().text)

    def test_31_structured(self):
        item = self.report(self.row(language="en"), mode="structured").require_valid()[0]
        self.assertIn("Operator: eq", item.text)

    def test_32_label_leak(self):
        self.assertEqual(self.item().text, self.item(observable=True, compliant=False).text)

    def test_33_metadata_leak(self):
        text = self.item(annotation_note="private_marker").text
        for key in ("sample_id", "scene_group", "semantic_group", "image", "workspace_id",
                    "instruction_id", "requirement_id", "split"):
            self.assertNotIn(self.base[key], text)
        self.assertNotIn("private_marker", text)

    def test_34_masks(self):
        self.assertEqual(self.item().targets["compliance_loss_mask"], 0)
        self.assertEqual(self.item(observable=True, compliant=False).targets["compliance_loss_mask"], 1)

    def test_35_exclusion(self):
        self.assertEqual(list(training_items(self.inactive())), [])

    def test_36_statistics(self):
        result = statistics(self.report(self.row(), self.row(sample_id="en", language="en")))
        self.assertEqual(result["overall"]["unique_images"], 1)
        self.assertEqual(result["overall"]["bilingual_semantic_groups"], 1)
        self.assertEqual(result["by_split"]["train"]["total_records"], 2)

    def test_37_legacy(self):
        errors, counts = validate("data/annotations/template.jsonl", False)
        self.assertEqual(errors, [])
        self.assertEqual(sum(counts.values()), 3)

    def test_38_exact_revision(self):
        registry = DomainRegistry([self.revised(), self.context])
        sample = Sample.parse(self.row(instruction_revision="2", language="en"))
        self.assertEqual(registry.resolve(sample)[2].value, 3)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            DomainRegistry([self.context, self.context])

    def test_39_provenance(self):
        manifest = read_manifest("data/manifests/image_provenance.template.jsonl")
        self.assertIsNone(next(iter(manifest.values()))["generation_model"])
        self.assertEqual(len(self.report(self.row(), provenance=manifest).require_valid()), 1)
        self.assertIn("provenance", self.report(self.row(), provenance={}).errors[0])

    def test_40_history(self):
        original = self.item()
        registry = DomainRegistry([self.context, self.revised()])
        resolved = self.report(self.row(), registry=registry).require_valid()[0]
        self.assertEqual(original, resolved)


class Result(unittest.TextTestResult):
    def addSuccess(self, test):
        super().addSuccess(test)
        self.stream.writeln(f"{test.id()} PASS")

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.stream.writeln(f"{test.id()} FAIL")

    def addError(self, test, err):
        super().addError(test, err)
        self.stream.writeln(f"{test.id()} FAIL")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SchemaTests)
    result = unittest.TextTestRunner(resultclass=Result, verbosity=0).run(suite)
    if result.testsRun != 40 or not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)
    print("Dataset Schema Test: SUCCESS")
