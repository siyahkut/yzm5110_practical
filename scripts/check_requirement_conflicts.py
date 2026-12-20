"""CPU-only station audit checks. No image, model or experiment access."""

import unittest
from dataclasses import replace

from five_s_assist.demo.domain_service import edited, local, rules
from five_s_assist.demo.localization import translator
from five_s_assist.demo.requirement_conflicts import Scope, detect, resolve
from five_s_assist.domain.models import LocalizedText
from five_s_assist.domain.validation import ConfigurationError, load_context
from five_s_assist.paths import repo_path

FILES = [f"data/domain/{part}/wld_005.json" for part in ("workspaces", "instructions", "requirements")]


class Conflicts(unittest.TestCase):
    def setUp(self):
        self.ctx = load_context(*FILES)
        self.a, self.b = (rules(self.ctx)[k] for k in ("R01", "R02"))
        self.ids = ["R01", "R02"]

    def quantities(self, *specs):
        reqs = tuple(replace(self.a, requirement_id=f"R{i:02}", operator=op, value=n)
                     for i, (op, n) in enumerate(specs, 1))
        return replace(self.ctx, requirements=reqs)

    def test_incompatible(self):
        for a, b in [(("eq", 1), ("eq", 0)), (("eq", 1), ("gte", 2)),
                     (("eq", 3), ("lte", 2)), (("gte", 3), ("lte", 2)),
                     (("gt", 1), ("lt", 2)), (("between", (1, 2)), ("gte", 3))]:
            with self.subTest(a=a, b=b):
                self.assertTrue(detect(self.quantities(a, b), self.ids))

    def test_compatible(self):
        for a, b in [(("eq", 2), ("eq", 2)), (("eq", 2), ("gte", 2)),
                     (("eq", 2), ("lte", 2)), (("gte", 1), ("lte", 3)),
                     (("between", (1, 4)), ("between", (4, 6))), (("neq", 1), ("eq", 0))]:
            self.assertFalse(detect(self.quantities(a, b), self.ids))

    def test_joint_exclusions(self):
        ctx = self.quantities(("between", (1, 2)), ("neq", 1), ("neq", 2), ("gte", 0))
        group, = detect(ctx, rules(ctx))
        self.assertEqual(group.ids, ("R01", "R02", "R03"))
        self.assertEqual(resolve(ctx, rules(ctx), self.ids)[0], self.ids + ["R04"])

    def test_presence(self):
        a = replace(self.a, predicate="presence", question_id="S1.01", operator="not_exists", value=None)
        b = replace(a, requirement_id="R02", question_id="S1.02", operator="exists")
        self.assertTrue(detect(replace(self.ctx, requirements=(a, b)), self.ids))

    def test_object(self):
        ws = self.ctx.workspace
        other = replace(ws.equipment[0], equipment_id="other")
        ctx = replace(self.ctx, workspace=replace(ws, equipment=ws.equipment + (other,)),
                      requirements=(self.a, replace(self.b, subject="other")))
        self.assertFalse(detect(ctx, self.ids))

    def test_zone_and_applicability(self):
        for b in [replace(self.b, zone="right_rack"), replace(self.b, applicable=False)]:
            self.assertFalse(detect(replace(self.ctx, requirements=(self.a, b)), self.ids))

    def test_workspace_isolation(self):
        other = replace(self.ctx, workspace=replace(self.ctx.workspace, workspace_id="other", revision="2"),
                        instructions=tuple(replace(i, workspace_id="other") for i in self.ctx.instructions),
                        requirements=(self.b,))
        self.assertFalse(detect(other, ["R02"]))
        self.assertFalse(detect(self.ctx, ["R01"]))
        with self.assertRaises(ConfigurationError):
            detect(other, self.ids)

    def test_scope(self):
        for scope in (Scope(unit="kg"), Scope(spatial_scope="lower"), Scope(conditions=("running",))):
            self.assertFalse(detect(self.ctx, self.ids, {"R01": Scope(unit="pieces") if scope.unit else Scope(), "R02": scope}))
        self.assertTrue(detect(self.ctx, self.ids, dict.fromkeys(self.ids, Scope(unit="pieces"))))

    def test_multiple_groups(self):
        ctx = replace(self.ctx, requirements=(self.a, self.b,
                      replace(self.a, zone="right_rack", requirement_id="X"),
                      replace(self.b, zone="right_rack", requirement_id="Y")))
        self.assertEqual(len(detect(ctx, rules(ctx))), 2)
        self.assertEqual(resolve(ctx, rules(ctx), ["R01", "Y"])[0], ["R01", "Y"])
        with self.assertRaises(ValueError):
            resolve(ctx, rules(ctx), ["R01"])

    def test_no_silent_loss(self):
        ctx = self.quantities(("eq", 1), ("eq", 0), ("gte", 1), ("lte", 8))
        for invalid in ([], ["R01"], ["R01", "R02"]):
            with self.assertRaises(ValueError):
                resolve(ctx, rules(ctx), invalid)
        self.assertEqual(resolve(ctx, rules(ctx), ["R01", "R03"])[0], ["R01", "R03", "R04"])

    def test_invalid(self):
        for spec in [("eq", -1), ("gte", True), ("between", (2, 1)), ("unknown", 2)]:
            with self.assertRaises(ConfigurationError):
                detect(self.quantities(spec), ["R01"])
        self.assertTrue(detect(self.quantities(("lt", 0)), ["R01"]))

    def test_language_independent(self):
        for lang in ("tr", "en"):
            self.assertTrue(translator(lang)("resolve_conflicts"))
            b = replace(self.b, text=LocalizedText(**{lang: local(self.a.text, lang)}))
            self.assertTrue(detect(replace(self.ctx, requirements=(self.a, b)), self.ids))

    def test_runtime_edit(self):
        ctx = edited(self.ctx, replace(self.b, value=1, text=self.a.text), "2",
                     self.ctx.workspace.description, True)
        self.assertFalse(detect(ctx, self.ids))
        self.assertTrue(detect(self.ctx, self.ids))

    def test_wld_005_session_only(self):
        before = [repo_path(p).read_bytes() for p in FILES]
        selected = self.ids + ["R04"]
        for keep, drop in (self.ids, self.ids[::-1]):
            group, = detect(self.ctx, selected)
            self.assertEqual(group.ids, tuple(self.ids))
            new, removed = resolve(self.ctx, selected, [keep])
            self.assertEqual((new, removed), ([keep, "R04"], [drop]))
            self.assertFalse(detect(self.ctx, new))
            self.assertIn(drop, rules(self.ctx))
            self.assertIn(drop, selected)
        self.assertEqual(before, [repo_path(p).read_bytes() for p in FILES])

    def test_panel_and_counterfactual(self):
        from streamlit.testing.v1 import AppTest

        # Exercise the actual selection component without running the demo.
        app = AppTest.from_string("""
import streamlit as st
from five_s_assist.demo.conflict_panel import audit_selection
from five_s_assist.demo.localization import translator
from five_s_assist.domain.validation import load_context
ctx = load_context(*[f"data/domain/{p}/wld_005.json" for p in ("workspaces","instructions","requirements")])
ids, blocked = audit_selection(ctx, ["R01","R02","R04"], ("wld_005","1",None), str, translator("en"))
st.button("Audit", disabled=blocked)
st.multiselect("Counterfactual", ["R01","R02","R04"], default=["R01","R02"], key="contrasts")
""", default_timeout=15).run()
        self.assertFalse(app.exception)
        app.multiselect[0].set_value(["R01", "R02", "R04"]).run()
        self.assertFalse(app.exception)
        self.assertTrue(app.button[0].disabled and app.button[1].disabled)
        self.assertEqual(app.multiselect[1].value, [])
        app.session_state["last"] = "stale"
        app.multiselect[1].set_value(["R02"]).run()
        self.assertFalse(app.button[0].disabled)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.multiselect[0].value, ["R02", "R04"])
        self.assertIn("R01", app.success[0].value)
        self.assertNotIn("last", app.session_state)
        self.assertFalse(app.button[0].disabled)
        app.run()
        self.assertEqual(app.multiselect[0].value, ["R02", "R04"])
        self.assertEqual(app.multiselect[-1].value, self.ids)


if __name__ == "__main__":
    unittest.main(verbosity=2)
