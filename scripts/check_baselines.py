"""Deterministic software checks. No project samples or trained weights."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch.nn import functional as F

import check_rof_experiment as reference
import compare_experiments as comparison
import evaluate_rof_experiment as evaluator
from five_s_assist.models import VARIANTS, build, categorical_loss, diagnostics
from five_s_assist.paths import ROOT, repo_path
from five_s_assist.training.baselines import majority_fit, summarize
from five_s_assist.training.checkpoints import load_checkpoint, save_checkpoint
from five_s_assist.training.engine import initialize
from five_s_assist.training.experiment import DEFAULT, ExperimentData, optimize, read, score
from five_s_assist.training.metrics import LABELS
from five_s_assist.training.reproducibility import seed_everything


class TensorChecks(unittest.TestCase):
    device = "cpu"

    def setUp(self):
        seed_everything(42)
        self.config = read(repo_path(DEFAULT))
        self.arch = self.config["architecture"]
        self.x = torch.randn(3, 5, 768, device=self.device)
        self.t = torch.randn(3, 1024, device=self.device)

    def test_shapes(self):
        with self.assertRaises(ValueError):
            build("unknown", self.arch)
        for name in VARIANTS[1:]:
            model = build(name, self.arch).to(self.device)
            print(self.device, name, sum(p.numel() for p in model.parameters() if p.requires_grad))
            for n in (1, 5):
                outputs = model(self.x[:, :n], self.t)
                if name == "rof_single_head":
                    self.assertEqual(outputs.shape, (3, 3))
                    self.assertTrue(torch.isfinite(outputs).all())
                else:
                    self.assertEqual(len(outputs), 2)
                    for z in outputs:
                        self.assertEqual(z.shape, (3,))
                        self.assertTrue(torch.isfinite(z).all())

    def test_modalities(self):
        x, t = self.x, self.t
        image = build("image_only", self.arch).to(self.device)
        text = build("text_only", self.arch).to(self.device)
        torch.testing.assert_close(image(x, t), image(x, t * 0))
        torch.testing.assert_close(text(x, t), text(x * 0, t))
        fusion = build("mean_concat", self.arch).to(self.device)
        self.assertFalse(any(isinstance(m, torch.nn.MultiheadAttention) for m in fusion.modules()))
        z = fusion.fusion(torch.cat((fusion.visual(x.mean(1)), fusion.text(t)), -1))
        torch.testing.assert_close(fusion(x, t)[0], fusion.observable(z).flatten())

    def test_categorical(self):
        z = torch.tensor([[4., 0., 0.], [0., 3., 0.], [-999., -1000., 1000.]], device=self.device)
        o, c, pred = diagnostics(z)
        self.assertEqual(pred.tolist(), [0, 1, 2])
        self.assertAlmostEqual(c[-1].item(), .7310586, places=5)
        torch.testing.assert_close(o, z.softmax(-1)[:, :2].sum(-1))
        loss = categorical_loss(z, pred < 2, pred == 0, torch.ones_like(pred))
        torch.testing.assert_close(loss, F.cross_entropy(z, pred))
        self.assertEqual(categorical_loss(z, pred < 2, pred == 0, pred < 0).item(), 0)
        o, _, pred = diagnostics(z.new_tensor([[.3, .3, .4]]))
        self.assertTrue(o.item() > .5 and pred.item() == 2)

    def test_steps_and_roundtrip(self):
        with TemporaryDirectory(dir=ROOT) as name:
            root = Path(name)
            data = ExperimentData(reference.fixture(root))
            for variant in VARIANTS[1:]:
                config = dict(self.config, model_id=variant)
                model, optimizer = initialize(config, self.device)
                before = [p.detach().clone() for p in model.parameters()]
                optimize(model, data.loader("train", config), self.device, config, optimizer)
                self.assertTrue(all(p.grad is not None for p in model.parameters()))
                self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, model.parameters())))
                val = data.loader("val", config)
                _, expected = score(model, val, self.device, config)
                path = root / "mock.safetensors"
                metadata = {"architecture": self.arch}
                if variant != "rof_v1":
                    metadata.update(model_id=variant, training_config=config)
                save_checkpoint(path, model, 1, metadata)
                _, actual = score(load_checkpoint(path, self.device), val, self.device, config)
                self.assertEqual(expected, actual)


class Reports(unittest.TestCase):
    def test_majority(self):
        model = build("majority_class", {})
        a, b, c = reference.records()
        with self.assertRaises(ValueError):
            model.fit([a, {"split": "val"}])
        b.update(split="train", compliance_target=False)
        c.update(split="train", observable_target=False, compliance_target=None)
        self.assertEqual(model.fit([c, b, a]).selected, LABELS[0])
        self.assertEqual(model.fit([c, b, c]).selected, LABELS[2])

    def test_rates(self):
        def row(y, p):
            return dict(model_id="majority_class", ground_truth_status=LABELS[y], predicted_status=LABELS[p])
        results = summarize([row(2, 0), row(2, 2), row(1, 0)], "val")
        self.assertIsNone(results["observability"])
        d = results["diagnostics"]
        self.assertEqual(d["insufficient_predicted_compliant"], 1)
        self.assertEqual(d["unsupported_decision_rate"], .5)
        self.assertEqual(d["insufficient_evidence_recall"], .5)
        self.assertEqual(d["false_approval_rate"], 1)
        d = summarize([row(0, 0)], "val")["diagnostics"]
        self.assertIsNone(d["false_approval_rate"])
        self.assertIsNone(d["insufficient_evidence_recall"])

    def test_compatibility(self):
        a = dict(index="a", settings={}, split="val", population={"a": 1})
        comparison.check(a, a)
        for key in a:
            with self.assertRaisesRegex(ValueError, key):
                comparison.check(a, dict(a, **{key: None}))

    def test_artifacts(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            root = Path(tmp)
            index = reference.fixture(root)
            data = ExperimentData(index)
            for variant in VARIANTS:
                folder = root / variant
                folder.mkdir()
                config = dict(read(repo_path(DEFAULT)), index=index, epochs=1, device="cpu")
                if variant != "rof_v1":
                    config["model_id"] = variant
                if variant == "majority_class":
                    majority_fit(config, data, folder)
                    checkpoint = folder / "majority.json"
                else:
                    reference.training.fit(config, data, folder, torch.device("cpu"))
                    checkpoint = folder / "checkpoints/best.safetensors"
                out = folder / "independent"
                out.mkdir()
                argv = ["evaluate", "--checkpoint", checkpoint.relative_to(ROOT).as_posix(),
                        "--split", "val", "--device", "cpu"]
                with patch.object(sys, "argv", argv), patch.object(evaluator, "enrich", reference.mock_rules), \
                        patch.object(evaluator, "destination", return_value=out):
                    evaluator.main()
                with patch.object(comparison, "enrich", reference.mock_rules):
                    identity, result, _ = comparison.extract(folder, "val")
                self.assertEqual(result["model"], variant)
                self.assertEqual(identity["split"], "val")
            comparison_dir = root / "comparison"
            comparison_dir.mkdir()
            paths = [(root / name).relative_to(ROOT).as_posix() for name in VARIANTS]
            args = ["compare", "--split", "val", "--experiments", *paths, "--output-dir", "mock"]
            with patch.object(sys, "argv", args), patch.object(comparison, "enrich", reference.mock_rules), \
                    patch.object(comparison, "destination", return_value=comparison_dir):
                comparison.main()
            self.assertEqual(len(read(comparison_dir / "comparison.json")["rows"]), 6)
            self.assertEqual(len(list(comparison_dir.glob("*.png"))), 5)
            for ext in ("csv", "md"):
                self.assertGreater((comparison_dir / ("comparison." + ext)).stat().st_size, 0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite(loader.loadTestsFromTestCase(cls) for cls in (reference.Checks, Reports, TensorChecks))
    if torch.cuda.is_available():
        class CudaChecks(TensorChecks):
            device = "cuda"
        suite.addTests(loader.loadTestsFromTestCase(CudaChecks))
        print("CUDA", torch.cuda.get_device_name())
    else:
        print("CUDA unavailable")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
