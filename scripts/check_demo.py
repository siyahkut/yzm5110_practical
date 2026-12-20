"""Small isolated CPU tests. No Streamlit, encoders, checkpoints or dataset inputs."""

import csv
import io
import json
import sys
import unittest
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from five_s_assist.demo import domain_service as domain
from five_s_assist.demo.attention_visualizer import decode, maps, preview
from five_s_assist.demo.export_service import export
from five_s_assist.demo.inference_service import Service, decisions
from five_s_assist.demo.localization import TEXT, translator
from five_s_assist.demo.model_registry import discover
from five_s_assist.domain.models import (
    AuditContext, EquipmentDefinition, LocalizedText, QuestionDefinition, RequirementSpecification,
    WorkInstruction, WorkspaceDefinition, ZoneDefinition,
)
from five_s_assist.domain.serialization import VERSION, serialize_requirement
from five_s_assist.training.metrics import LABELS


def fixture():
    title = LocalizedText("Çalışma alanı", "Work area")
    ws = WorkspaceDefinition("w", title, "shop", "mock", "1", title,
                             (EquipmentDefinition("tool", title, title),), (ZoneDefinition("z", title, title),))
    q = QuestionDefinition("S1.03", "S1", "How many?", "Kaç?", "k", "e", "c", True)
    inst = WorkInstruction("i", "w", "1", title, title)
    rule = RequirementSpecification("a", q.id, "i", "quantity", "eq", "z",
                                    LocalizedText("İki tornavida", "Two tools"), True, "tool", 2)
    b = replace(rule, requirement_id="b", operator="gte", value=3,
                text=LocalizedText("En az üç tornavida", "At least three tools"))
    return AuditContext(ws, (q,), (inst,), (rule, b, replace(rule, requirement_id="c", applicable=False)))


def metadata():
    arch = dict(visual_dim=768, text_dim=1024, hidden=256, heads=8, dropout=0)
    cfg = dict(seed=42, precision="float32", architecture=arch, observability_threshold=.5, compliance_threshold=.5)
    visual = dict(encoder=dict(name="dinov3-vitb16", image_size=448), grid=[28, 28], patch_size=16, shape=[784, 768])
    text = dict(encoder=dict(model_id="BAAI/bge-m3", pooling="cls", normalize=True), shape=[1024],
                serialization_mode="natural", serialization_version=VERSION)
    return dict(training_config=cfg, feature_settings=dict(visual=visual, text=text), model_id="rof_v1",
                seed=42, epoch=1, architecture=arch, labels=list(LABELS), trainable_parameters=854786,
                sha256=sha256(b"mock").hexdigest(), index_sha256="index")


class Encoder:
    def __init__(self):
        self.calls = 0

    def encode(self, inputs):
        self.calls += 1
        if isinstance(inputs[0], str):
            return {"embeddings": torch.full((1, 1024), 1 / 32)}
        return {"patch_tokens": torch.ones(1, 784, 768)}


class Fusion:
    def eval(self):
        return self

    def __call__(self, visual, text, return_attention=False):
        assert torch.is_inference_mode_enabled() and visual.device.type == "cpu"
        logits = (visual[:, 0, 0], text[:, 0])
        return (*logits, torch.ones(1, 8, 784) / 784) if return_attention else logits


class Demo(unittest.TestCase):
    def setUp(self):
        self.ctx = fixture()
        self.meta = metadata()
        self.photo = Image.new("RGB", (12, 7))
        self.v, self.t = Encoder(), Encoder()
        self.api = Service("cpu", lambda *_: (self.v, self.t), lambda *_: Fusion())

    def audit(self, ids=("a",), lang="tr", ctx=None, **kwargs):
        return self.api.audit(self.meta, ctx or self.ctx, ids, lang, self.photo, **kwargs)

    def test_languages(self):
        for lang in ("tr", "en"):
            self.assertTrue(all(translator(lang)(k) for k in TEXT))
        self.assertIn("İki", domain.export_context(self.ctx))
        self.assertNotEqual(translator("tr")("audit"), translator("en")("audit"))

    def test_inventory(self):
        rows = [json.dumps(dict(workspace_id="w", split=s, image=s)) for s in ("test", "train", "val")]
        self.assertEqual(domain.inventory(rows), {"w": ["train", "val"]})
        self.assertEqual(domain.inventory(rows + [json.dumps(dict(split="test", image="train"))]), {"w": ["val"]})
        self.assertEqual(len(domain.rules(self.ctx, "i")), 3)

    def test_edit(self):
        old, new = self.ctx.requirements[:2]
        result = domain.edited(self.ctx, replace(new, requirement_id="a"), "2", self.ctx.workspace.description, True)
        self.assertEqual(old.value, 2)
        self.assertEqual(self.ctx.instructions[0].revision, "1")
        self.assertNotEqual(serialize_requirement(result, "a", language="tr").text,
                            serialize_requirement(self.ctx, "a", language="tr").text)
        self.assertEqual(domain.imported(domain.export_context(result), self.ctx, True), result)
        self.assertNotIn("a", domain.rules(domain.remove(result, "a")))

    def test_validation(self):
        for change in [dict(operator="located_in"), dict(value=-2), dict(value=3)]:
            rule = replace(self.ctx.requirements[0], text=LocalizedText("Yeni"), **change)
            if change == dict(value=3):
                rule = replace(rule, text=self.ctx.requirements[0].text)
            with self.assertRaises(ValueError):
                domain.edited(self.ctx, rule, "1", self.ctx.workspace.description, True)
        with self.assertRaises(ValueError):
            self.audit(["missing"])

    def test_images(self):
        for fmt in ("JPEG", "PNG"):
            stream = io.BytesIO()
            self.photo.save(stream, fmt)
            self.assertEqual(decode(stream.getvalue()).size, self.photo.size)
        self.assertEqual(preview(self.photo, True).size, (448, 448))
        with self.assertRaises((OSError, ValueError)):
            decode(b"invalid")

    def test_decisions(self):
        dual = decisions((torch.tensor([0., -1., 0.]), torch.tensor([0., 2., -1.])), "rof_v1", [.5, .5], 3)
        self.assertEqual([x[0] for x in dual], [LABELS[0], LABELS[2], LABELS[1]])
        single = decisions(torch.tensor([[.3, .3, .4]]), "rof_single_head", None, 1)[0]
        self.assertGreater(single[1], .5)
        self.assertEqual(single[0], LABELS[2])
        with self.assertRaises(ValueError):
            decisions(torch.tensor([[float("nan"), 1., 0.]]), "rof_single_head", None, 1)

    def test_bypass(self):
        report, _ = self.audit(["c"])
        self.assertEqual(report["rows"][0]["decision"], "NOT_APPLICABLE")
        self.assertIsNone(self.api.encoders)
        self.assertEqual(self.v.calls + self.t.calls, 0)

    def test_cache_and_contrasts(self):
        report, _ = self.audit(["a", "b"])
        self.assertEqual(len(report["rows"]), 2)
        self.assertEqual(report["rows"][0]["decision"], report["rows"][1]["decision"])
        self.audit()
        self.assertEqual((self.v.calls, self.t.calls), (1, 2))
        self.audit(lang="en")
        self.assertEqual(self.t.calls, 3)
        self.photo.putpixel((0, 0), (255, 255, 255))
        self.audit()
        self.assertEqual((self.v.calls, self.t.calls), (2, 3))
        for i in range(35):
            self.audit(ctx=replace(self.ctx, instructions=(replace(self.ctx.instructions[0], revision=str(i)),)))
        self.assertLessEqual(len(self.api.cache), 32)
        self.meta["feature_settings"]["text"]["version"] = "other"
        self.assertFalse(self.audit()[0]["timing"]["image_hit"])
        self.api.close()
        self.assertFalse(self.api.models or self.api.cache)

    def test_attention(self):
        _, weights = self.audit(attention=True)
        self.assertEqual(weights.shape, (8, 28 * 28))
        self.assertEqual(maps(self.photo, weights, None, .4)[1].size, self.photo.size)
        self.meta["model_id"] = "rof_single_head"
        with self.assertRaises(ValueError):
            self.audit(attention=True)

    def test_registry(self):
        with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as folder:
            root = Path(folder)
            self.assertFalse(discover([42], root))
            run = root / "rof_v1_natural_seed42"
            best = run / "checkpoints/best.safetensors"
            best.parent.mkdir(parents=True)
            best.write_bytes(b"mock")
            best.with_suffix(".json").write_text(json.dumps(self.meta))
            self.assertFalse(discover([42], root))
            summary = dict(self.meta, best_epoch=1, final_epoch=2, checkpoint_predictions_verified=True)
            (run / "training_summary.json").write_text(json.dumps(summary))
            self.assertIn(("rof_v1", 42), discover([42], root))
            best.write_bytes(b"broken")
            self.assertFalse(discover([42], root))

    def test_export(self):
        report, _ = self.audit(["a", "c"])
        for lang in ("tr", "en"):
            raw, table = export(report, translator(lang))
            self.assertEqual(json.loads(raw)["audit"]["workspace"], "w")
            self.assertEqual(len(list(csv.reader(io.StringIO(table.decode("utf-8-sig"))))), 3)
            self.assertIn("İki", raw)

    def test_no_pretrained_import(self):
        self.assertNotIn("five_s_assist.encoders.visual_encoder", sys.modules)
        self.assertNotIn("five_s_assist.encoders.text_encoder", sys.modules)
        self.assertNotIn("streamlit", sys.modules)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
