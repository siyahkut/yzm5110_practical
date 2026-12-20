"""Run domain checks using only the Python standard library."""

import unittest
from dataclasses import asdict
from dataclasses import replace

from five_s_assist.domain.aggregation import aggregate
from five_s_assist.domain.models import AuditDecision, AuditStatus, EquipmentDefinition, LocalizedText
from five_s_assist.domain.serialization import serialize_requirement
from five_s_assist.domain.validation import (
    ConfigurationError, MissingConfiguration, load_context, parse_context, requirements_for, validate_context,
)


def turkish_text(context, rule_id, mode="natural"):
    return serialize_requirement(context, rule_id, mode, language="tr").text


class DomainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = load_context("configs/domain/workspace.v2.example.json",
                               "configs/domain/instruction.example.json",
                               "configs/domain/requirements.example.json")
        cls.ws = cls.ctx.workspace
        cls.rule = cls.ctx.requirements[0]

    def changed(self, **changes):
        return replace(self.ctx, requirements=(replace(self.rule, **changes),))

    def reject(self, **changes):
        with self.assertRaises(ConfigurationError):
            validate_context(self.changed(**changes))

    def test_01_catalog(self):
        self.assertEqual(len(self.ctx.questions), 10)
        self.assertEqual([q.id for q in self.ctx.questions if not q.single_image_supported], ["S5.01"])

    def test_02_question_ids(self):
        self.assertEqual({q.id for q in self.ctx.questions}, {
            "S1.01", "S1.02", "S1.03", "S2.01", "S2.02", "S3.01", "S3.02", "S4.01", "S4.02", "S5.01"})

    def test_03_workspace(self):
        self.assertEqual(self.ws.workspace_id, "maintenance_001")

    def test_04_equipment(self):
        self.assertIn("Tornavida", [item.name.tr for item in self.ws.equipment])

    def test_05_zones(self):
        self.assertEqual({z.zone_id for z in self.ws.zones},
                         {"workbench", "tool_board", "marked_walkway", "waste_bin"})

    def test_06_instruction(self):
        for lang in ("tr", "en"):
            sentences = [getattr(r.text, lang) for r in self.ctx.requirements]
            self.assertEqual(getattr(self.ctx.instructions[0].original_text, lang), " ".join(sentences))

    def test_07_requirements(self):
        self.assertEqual([r.question_id for r in self.ctx.requirements], ["S1.03", "S2.01", "S2.02", "S3.01"])

    def test_08_dynamic_object(self):
        item = replace(self.ws.equipment[0], name=LocalizedText(tr="Özel ölçü aparatı X"))
        context = replace(self.ctx, workspace=replace(self.ws, equipment=(item, *self.ws.equipment[1:])))
        self.assertIn(item.name.tr, turkish_text(context, "R01"))

    def test_09_dynamic_production(self):
        validate_context(replace(self.ctx, workspace=replace(self.ws, production_type="Prototip hücresi Z")))

    def test_10_question_reference(self):
        self.reject(question_id="S9.99")

    def test_11_zone_reference(self):
        self.reject(zone="unknown")

    def test_12_operator(self):
        self.reject(operator="approximately")
        self.reject(operator="is_clean")
        self.reject(predicate="layout")

    def test_13_count(self):
        for value in (-1, True, 1.5, "2", None):
            self.reject(value=value)

    def test_14_ranges(self):
        for value in ((3, 1), (1,), (-1, 2), (1, False)):
            self.reject(operator="between", value=value)
        validate_context(self.changed(operator="between", value=(1, 3)))

    def test_15_natural(self):
        text = turkish_text(self.ctx, "R04")
        self.assertIn(self.ctx.requirements[3].text.tr, text)
        self.assertIn(self.ws.description.tr, text)
        self.assertNotIn("Çekiç", text)
        self.assertNotIn("İşleç:", text)

    def test_16_structured(self):
        text = turkish_text(self.ctx, "R01", "structured")
        for part in ("Özne: screwdriver", "Yüklem: quantity", "İşleç: eq", "Değer: 2", "Bölge kodu: workbench"):
            self.assertIn(part, text)

    def test_17_determinism(self):
        for mode in ("natural", "structured"):
            self.assertEqual(turkish_text(self.ctx, "R01", mode),
                             turkish_text(self.ctx, "R01", mode))

    def test_18_runtime_changes(self):
        box = EquipmentDefinition("box", LocalizedText(tr="Kutu"), LocalizedText(tr="Malzeme taşıma kabı."))
        workspace = replace(self.ws, equipment=(*self.ws.equipment, box))
        variants = [
            ("screwdriver", "eq", 2, "Tezgâhta tam iki tornavida bulunmalıdır."),
            ("screwdriver", "eq", 3, "Tezgâhta tam üç tornavida bulunmalıdır."),
            ("box", "lte", 2, "Tezgâhta en fazla iki kutu bulunmalıdır."),
            ("box", "gte", 2, "Tezgâhta en az iki kutu bulunmalıdır."),
        ]
        for mode in ("natural", "structured"):
            outputs = set()
            for subject, op, value, sentence in variants:
                context = self.changed(subject=subject, operator=op, value=value, text=LocalizedText(tr=sentence))
                text = turkish_text(replace(context, workspace=workspace), "R01", mode)
                self.assertIn(sentence, text)
                if mode == "structured":
                    self.assertIn(f"İşleç: {op}", text)
                    self.assertIn(f"Değer: {value}", text)
                outputs.add(text)
            self.assertEqual(len(outputs), 4)

    def test_19_labels(self):
        for mode in ("natural", "structured"):
            text = turkish_text(self.ctx, "R01", mode)
            for token in ("applicable", "compliant", "observable", "annotation_note"):
                self.assertNotIn(token, text)

    def test_20_metadata(self):
        for mode in ("natural", "structured"):
            text = turkish_text(self.ctx, "R01", mode)
            for token in ("R01", "S1.03", "WI-01", "maintenance_001", "sample_id", ".jpg", "split", "train"):
                self.assertNotIn(token, text)

    def test_21_decisions(self):
        for status, labels in zip(AuditStatus, [(True, True, True), (True, True, False),
                                                (True, False, None), (False, None, None)]):
            self.assertEqual(AuditDecision(status, *labels), AuditDecision.from_status(status))

    def test_22_invalid_labels(self):
        for status in AuditStatus:
            with self.assertRaises(ValueError):
                AuditDecision(status, 1, True, None)
        with self.assertRaises(ValueError):
            AuditDecision(AuditStatus.INSUFFICIENT_EVIDENCE, True, False, False)

    def check_aggregate(self, expected, *statuses):
        decisions = {str(i): AuditDecision.from_status(status) for i, status in enumerate(statuses)}
        rules = tuple(replace(self.rule, requirement_id=key, applicable=d.applicable)
                      for key, d in decisions.items())
        result = aggregate(replace(self.ctx, requirements=rules), "S1.03", decisions)
        self.assertEqual(result.status, expected)

    def test_23_compliant(self):
        self.check_aggregate(AuditStatus.COMPLIANT, AuditStatus.COMPLIANT, AuditStatus.NOT_APPLICABLE,
                             AuditStatus.COMPLIANT)

    def test_24_violation(self):
        self.check_aggregate(AuditStatus.NON_COMPLIANT, AuditStatus.INSUFFICIENT_EVIDENCE,
                             AuditStatus.NON_COMPLIANT)

    def test_25_insufficient(self):
        self.check_aggregate(AuditStatus.INSUFFICIENT_EVIDENCE, AuditStatus.COMPLIANT,
                             AuditStatus.INSUFFICIENT_EVIDENCE)

    def test_26_inapplicable(self):
        self.check_aggregate(AuditStatus.NOT_APPLICABLE, AuditStatus.NOT_APPLICABLE, AuditStatus.NOT_APPLICABLE)

    def test_27_missing(self):
        with self.assertRaises(MissingConfiguration):
            requirements_for(self.ctx, "S1.01")
        with self.assertRaises(MissingConfiguration):
            aggregate(self.ctx, "S1.03", {})
        with self.assertRaises(MissingConfiguration):
            validate_context(replace(self.ctx, requirements=()))

    def test_28_instruction_revision(self):
        updated = replace(self.ctx.instructions[0], revision="2")
        context = replace(self.ctx, instructions=(updated,))
        validate_context(context)
        self.assertIs(context.workspace, self.ws)
        self.assertNotEqual(updated.revision, self.ctx.instructions[0].revision)

    def test_44_invalid_context(self):
        self.reject(instruction_id="unknown")
        self.reject(applicable=1)
        for context in (
            replace(self.ctx, requirements=(self.rule, self.rule)),
            replace(self.ctx, workspace=replace(self.ws, description=" ")),
            replace(self.ctx, instructions=(replace(self.ctx.instructions[0], workspace_id="other"),)),
        ):
            with self.assertRaises(ConfigurationError):
                validate_context(context)

    def monolingual(self, lang):
        def restrict(value):
            if isinstance(value, dict):
                if set(value) == {"tr", "en"}:
                    return {lang: value[lang]}
                return {key: restrict(item) for key, item in value.items()}
            if isinstance(value, (tuple, list)):
                return [restrict(item) for item in value]
            return value

        data = restrict(asdict(self.ctx))
        return parse_context(**data)

    def test_29_turkish_workspace(self):
        ws = self.monolingual("tr").workspace
        self.assertEqual(ws.name, LocalizedText(tr="Bakım istasyonu"))
        self.assertIsNone(ws.zones[0].description.en)

    def test_30_english_workspace(self):
        ws = self.monolingual("en").workspace
        self.assertEqual(ws.name, LocalizedText(en="Maintenance station"))
        self.assertIsNone(ws.equipment[0].name.tr)

    def test_31_bilingual_workspace(self):
        for item in (self.ws, *self.ws.equipment, *self.ws.zones):
            for field in (item.name, item.description):
                self.assertTrue(field.en and field.tr)

    def test_32_turkish_instruction(self):
        instruction = self.monolingual("tr").instructions[0]
        self.assertIn("iki tornavida", instruction.original_text.tr)
        self.assertIsNone(instruction.original_text.en)

    def test_33_english_instruction(self):
        instruction = self.monolingual("en").instructions[0]
        self.assertIn("two screwdrivers", instruction.original_text.en)
        self.assertIsNone(instruction.original_text.tr)

    def test_34_turkish_serialization(self):
        result = serialize_requirement(self.monolingual("tr"), "R01", language="tr")
        self.assertIn("Soru: Malzeme miktarları", result.text)
        self.assertIn(self.rule.text.tr, result.text)
        self.assertEqual(result.metadata["fallbacks"], {})

    def test_35_english_serialization(self):
        result = serialize_requirement(self.monolingual("en"), "R01", language="en")
        self.assertIn("Question: Are item quantities within specified limits?", result.text)
        self.assertIn(self.rule.text.en, result.text)
        self.assertEqual(result.metadata["fallbacks"], {})

    def test_36_structured_consistency(self):
        for rule in self.ctx.requirements:
            values = []
            for lang in ("tr", "en"):
                result = serialize_requirement(self.ctx, rule.requirement_id, "structured", language=lang)
                self.assertIn(getattr(rule.text, lang), result.text)
                values.append([line.split(": ", 1)[1] for line in result.text.splitlines()[-5:]])
            self.assertEqual(values[0], values[1])

    def test_37_fallback(self):
        for available, requested in (("tr", "en"), ("en", "tr")):
            ctx = self.monolingual(available)
            for mode in ("natural", "structured"):
                with self.assertRaises(ConfigurationError):
                    serialize_requirement(ctx, "R01", mode, language=requested)
                result = serialize_requirement(ctx, "R01", mode, language=requested, allow_fallback=True)
                self.assertEqual(result.metadata["fallbacks"]["requirement.text"], available)
                self.assertIn(getattr(self.rule.text, available), result.text)
                self.assertIn("Question:" if requested == "en" else "Soru:", result.text)

    def test_38_invalid_language(self):
        with self.assertRaises(ValueError):
            serialize_requirement(self.ctx, "R01", language="de")

    def test_39_empty_localized_text(self):
        for data in ({}, {"tr": " "}, {"en": ""}, {"tr": False}, {"en": "ok", "tr": " "}):
            with self.assertRaises(ValueError):
                LocalizedText(**data)

    def test_40_unicode(self):
        self.assertIn("Çekiç takım panosunda olmalıdır.", turkish_text(self.ctx, "R02"))
        self.assertIn("Tezgâh yüzeyinde görünür yağ", turkish_text(self.ctx, "R04"))

    def test_41_language_switch(self):
        before = asdict(self.ctx)
        tr = serialize_requirement(self.ctx, "R01", language="tr")
        en = serialize_requirement(self.ctx, "R01", language="en")
        self.assertNotEqual(tr.text, en.text)
        self.assertEqual(before, asdict(self.ctx))
        self.assertEqual(tr, serialize_requirement(self.ctx, "R01", language="tr"))

    def test_42_constraints(self):
        for op, tr, en in (("lte", "en fazla", "at most"), ("gte", "en az", "at least")):
            sentence = LocalizedText(tr=f"Tezgâhta {tr} 2 tornavida bulunmalıdır.",
                                     en=f"There must be {en} 2 screwdrivers on the workbench.")
            ctx = self.changed(operator=op, text=sentence)
            for lang in ("tr", "en"):
                text = serialize_requirement(ctx, "R01", "structured", language=lang).text
                self.assertIn(getattr(sentence, lang), text)
                self.assertIn(f": {op}\n", text)
                self.assertIn(": 2\n", text)
        self.assertIn("bulunmamalıdır", turkish_text(self.ctx, "R04"))
        self.assertIn("no visible oil or dirt", serialize_requirement(self.ctx, "R04", language="en").text)

    def test_43_mixed_context(self):
        ctx = replace(self.ctx, workspace=replace(self.ws, description=LocalizedText(tr=self.ws.description.tr)))
        result = serialize_requirement(ctx, "R01", language="en", allow_fallback=True)
        self.assertEqual(result.metadata["fallbacks"], {"workspace.description": "tr"})
        self.assertIn(self.ws.description.tr, result.text)
        self.assertIn(self.rule.text.en, result.text)
        self.assertNotIn("workspace.description", result.text)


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
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DomainTests)
    result = unittest.TextTestRunner(resultclass=Result, verbosity=0).run(suite)
    if not result.wasSuccessful() or result.testsRun < 44:
        raise SystemExit(1)
    print("Domain Model Test: SUCCESS")
