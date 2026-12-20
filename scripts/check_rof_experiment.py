"""CPU software checks. Only temporary synthetic features and weights are used."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import evaluate_rof_experiment as independent
import train_rof_experiment as training
from five_s_assist import rof
from five_s_assist.dataset.validation import file_hash
from five_s_assist.features.cache import save_feature, write_json
from five_s_assist.features.index import feature_path, write_index
from five_s_assist.paths import ROOT, repo_path
from five_s_assist.training.checkpoints import load_checkpoint
from five_s_assist.training.engine import initialize
from five_s_assist.training.experiment import (
    DEFAULT, ExperimentData, Selection, compatible, destination, integrity, optimize, read, score,
    subgroups, validate,
)
from five_s_assist.training.losses import EpochLoss, masked_loss
from five_s_assist.training.metrics import LABELS, pair_metrics
from five_s_assist.training.reproducibility import seed_everything


def records():
    return [dict(sample_id=s, split=s, language="tr", scene_group=s, semantic_group=s,
                 workspace_id="mock", workspace_revision="1", instruction_id="i", instruction_revision="1",
                 requirement_id="r", question_id="S1.03", observable_target=True, compliance_target=True,
                 observability_loss_mask=1, compliance_loss_mask=1, visual_cache_key=str(i) * 64)
            for i, s in enumerate(("train", "val", "test"), 1)]


def fixture(root):
    rows = records()
    index = root / "indexes/mock.jsonl"
    settings = {}
    for i, row in enumerate(rows):
        for kind, array in (("visual", np.full((4, 768), i + 1)), ("text", np.full(1024, 1 / 32))):
            spec = dict(kind=kind, shape=list(array.shape), storage_dtype="float32", grid=[2, 2],
                        encoder={"name": "mock", "image_size": 32})
            settings[kind] = spec
            key = row.setdefault(kind + "_cache_key", "b" * 64)
            path = feature_path(root, spec, key)
            save_feature(path, key, array, spec)
            row[kind + "_feature_path"] = path.relative_to(ROOT).as_posix()
    write_index(index, rows)
    write_json(index.with_suffix(".json"), dict(settings=settings, index_sha256=file_hash(index)))
    return index.relative_to(ROOT).as_posix()


def validation(f1, loss):
    return dict(scope="val", audit=dict(macro_f1=f1), losses=dict(total_loss=loss))


def mock_rules(rows, data):
    for row in rows:
        row.update(operator="eq", rule=dict(subject="item", predicate="quantity",
                                           operator="eq", value=1, zone="board"))


class Checks(unittest.TestCase):
    def setUp(self):
        seed_everything(42)
        self.config = read(repo_path(DEFAULT))
        self.config.update(epochs=1, device="cpu")
        self.device = torch.device("cpu")

    def test_isolation(self):
        self.assertEqual(set(integrity(records())), {"train", "val", "test"})

    def test_leakage(self):
        for field in ("image_id", "image_sha256", "image_hash", "visual_cache_key", "scene_group",
                      "semantic_group", "sample_id", "image"):
            rows = records()
            rows[0][field] = rows[2][field] = "same"
            with self.subTest(field=field), self.assertRaises(ValueError):
                integrity(rows)

    def test_missing_split(self):
        with self.assertRaises(ValueError):
            integrity(records()[:2])
        rows = records()
        del rows[1]["split"]
        with self.assertRaises(ValueError):
            integrity(rows)

    def test_validation_selection(self):
        s = Selection()
        self.assertTrue(s.update(1, validation(.7, 2), self.config)[0])
        self.assertFalse(s.update(2, validation(.6, 1), self.config)[0])
        with self.assertRaises(ValueError):
            s.update(3, dict(validation(1, 0), scope="test"), self.config)

    def test_tie(self):
        s = Selection()
        for i, loss in enumerate([3, 2, 2], 1):
            s.update(i, validation(.7, loss), self.config)
        self.assertEqual(s.epoch, 2)

    def test_patience(self):
        config = dict(self.config, patience=2, min_delta=.01)
        s = Selection()
        s.update(1, validation(.7, 3), config)
        self.assertEqual(s.update(2, validation(.701, 2), config), (True, False))
        self.assertEqual(s.update(3, validation(.701, 1), config), (True, True))

    def test_masks(self):
        for active in (0, 1):
            x, y = (torch.zeros(2, requires_grad=True) for _ in range(2))
            zero = torch.zeros(2)
            loss = masked_loss((x, y), zero, zero, zero + active, zero)
            loss.total.backward()
            self.assertEqual(loss.compliance.item(), 0)
            torch.testing.assert_close(y.grad, zero)
            if not active:
                torch.testing.assert_close(x.grad, zero)

    def test_aggregation(self):
        sums = EpochLoss(1)
        sums.add((None, torch.tensor(1.), torch.tensor(4.)), 3, 1)
        sums.add((None, torch.tensor(5.), torch.tensor(0.)), 1, 0)
        self.assertEqual(sums.result()["total_loss"], 6)

    def test_finite(self):
        z = torch.zeros(1)
        with self.assertRaises(FloatingPointError):
            masked_loss((z, torch.tensor([float("inf")])), z, z, z, z)
        with self.assertRaises(FloatingPointError):
            Selection().update(1, validation(float("nan"), 1), self.config)

    def test_invalid_config(self):
        validate(self.config)
        for field, value in dict(evaluation_split="train", batch_size=0, learning_rate=float("nan"),
                                 patience=0, min_delta=-1, compliance_threshold=2).items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate(dict(self.config, **{field: value}))

    def test_directory(self):
        with TemporaryDirectory(dir=ROOT) as name, patch("five_s_assist.training.experiment.ROOT", Path(name)):
            relative = (Path(name) / "results/mock").relative_to(ROOT).as_posix()
            destination(relative, False)
            with self.assertRaises(FileExistsError):
                destination(relative, False)
            destination(relative, True)

    def test_deterministic(self):
        a, _ = initialize(self.config, self.device)
        seed_everything(42)
        b, _ = initialize(self.config, self.device)
        for x, y in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(x, y, atol=0, rtol=0)

    def test_gradients(self):
        with TemporaryDirectory(dir=ROOT) as name:
            data = ExperimentData(fixture(Path(name)))
            model, optimizer = initialize(self.config, self.device)
            before = model.observable.weight.detach().clone()
            states = []
            model.register_forward_hook(lambda m, args, out: states.append((m.training, torch.is_grad_enabled())))
            val = data.loader("val", self.config)
            with self.assertRaises(ValueError):
                optimize(model, val, self.device, self.config, optimizer)
            score(model, val, self.device, self.config)
            torch.testing.assert_close(before, model.observable.weight)
            optimize(model, data.loader("train", self.config), self.device, self.config, optimizer)
            self.assertFalse(torch.equal(before, model.observable.weight))
            self.assertEqual(states, [(False, False), (True, True)])

    def test_groups_and_pairs(self):
        a = dict(records()[0], predicted_status=LABELS[0], ground_truth_status=LABELS[0], predicted_compliant=True)
        mock_rules([a], None)
        b = dict(a, sample_id="b", language="en")
        c = dict(a, sample_id="c", semantic_group="other", requirement_id="other", rule=dict(a["rule"], value=2),
                 predicted_status=LABELS[1], ground_truth_status=LABELS[1], predicted_compliant=False)
        rows = [a, b, c]
        self.assertEqual(subgroups(rows, "language", "train")["tr"]["support"], 2)
        pairs = pair_metrics(rows)
        self.assertEqual(pairs["bilingual"]["agreement_percent"], 100)
        self.assertEqual(pairs["counterfactual"]["jointly_correct"], 1)

    def test_pilot(self):
        config = read(repo_path("configs/training/rof_pilot.json"))
        self.assertEqual(config["training_mode"], "overfit_sanity")
        self.assertEqual(config["architecture"], self.config["architecture"])
        outputs = rof.ROF(**config["architecture"])(torch.zeros(1, 2, 768), torch.zeros(1, 1024))
        self.assertEqual(len(outputs), 2)
        self.assertTrue(torch.isfinite(rof.masked_loss(outputs, torch.ones(1), torch.ones(1))))

    def test_synthetic_roundtrip(self):
        with TemporaryDirectory(dir=ROOT) as name:
            root = Path(name)
            index = fixture(root)
            data = ExperimentData(index)
            config = dict(self.config, index=index)
            seen = []
            original = ExperimentData.__getitem__

            def tracked(view, i):
                seen.append(view.split)
                return original(view, i)

            with patch.object(ExperimentData, "__getitem__", tracked):
                training.fit(config, data, root, self.device)
            self.assertEqual(set(seen), {"train", "val"})
            self.assertEqual(len(read(root / "history.json")), 1)
            self.assertIn("val.audit.macro_f1", (root / "history.csv").read_text())
            with Image.open(root / "learning_curves.png") as image:
                image.verify()
            path = root / "checkpoints/best.safetensors"
            info = read(path.with_suffix(".json"))
            self.assertFalse(load_checkpoint(path).training)
            for key in ("index_sha256", "feature_settings"):
                with self.assertRaises(ValueError):
                    compatible(dict(info, **{key: None}), data)
            out = root / "evaluation"
            out.mkdir()
            argv = ["evaluate", "--checkpoint", path.relative_to(ROOT).as_posix(), "--split", "test",
                    "--device", "cpu"]
            seen.clear()
            with patch.object(ExperimentData, "__getitem__", tracked), patch.object(sys, "argv", argv), \
                    patch.object(independent, "enrich", mock_rules), patch.object(independent, "destination", return_value=out):
                independent.main()
            self.assertEqual(seen, ["test"])
            self.assertEqual(read(out / "metrics.json")["scope"], "test")
            self.assertEqual(read(out / "metrics_by_operator.json")["eq"]["support"], 1)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
