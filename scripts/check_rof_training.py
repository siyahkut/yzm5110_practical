"""Synthetic CPU/CUDA checks for ROF-V1. No encoder or pilot data is required."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import default_collate

from five_s_assist.dataset.validation import file_hash
from five_s_assist.features.cache import save_feature, write_json
from five_s_assist.features.dataset import CachedFeatureDataset
from five_s_assist.features.index import feature_path, write_index
from five_s_assist.paths import ROOT
from five_s_assist.rof import ROF, predict
from five_s_assist.training.checkpoints import load_checkpoint, save_checkpoint
from five_s_assist.training.engine import evaluate, run_epoch
from five_s_assist.training.losses import EpochLoss, masked_loss
from five_s_assist.training.metrics import LABELS, binary, classification, training_metrics
from five_s_assist.training.reproducibility import seed_everything


def record(i, truth, guess, language="tr"):
    return dict(sample_id=str(i), semantic_group="group", language=language, visual_cache_key="image",
                workspace_id="ws", workspace_revision="1", instruction_id="i", instruction_revision="1",
                requirement_id=str(i), question_id="S1.03", ground_truth_status=LABELS[truth],
                predicted_status=LABELS[guess], predicted_compliant=guess == 0,
                rule=dict(subject="screwdriver", predicate="quantity", operator="eq",
                          zone="workbench", value=i))


class TrainingTests(unittest.TestCase):
    device = torch.device("cpu")

    def setUp(self):
        seed_everything(42)
        self.arch = dict(visual_dim=768, text_dim=1024, hidden=256, heads=8, dropout=0.0)
        self.model = ROF(**self.arch).to(self.device)
        self.x = torch.randn(3, 9, 768, device=self.device)
        self.t = torch.randn(3, 1024, device=self.device)
        self.o = torch.zeros(3, device=self.device, requires_grad=True)
        self.c = torch.zeros_like(self.o, requires_grad=True)
        self.y = self.o.new_tensor([1, 0, 1])
        self.z = self.o.new_tensor([0, 0, 1])
        self.ones = torch.ones_like(self.y)
        self.zeros = torch.zeros_like(self.y)
        self.config = dict(lambda_compliance=1.0, observability_threshold=0.5, compliance_threshold=0.5)
        self.batch = dict(visual_features=self.x, text_features=self.t, observable_target=self.y,
                          compliance_target=self.z, observability_loss_mask=self.ones,
                          compliance_loss_mask=self.y, metadata={"sample_id": ["a", "b", "c"]})

    def loss(self):
        return masked_loss((self.o, self.c), self.y, self.z, self.ones, self.y)

    def test_01_visual_projection(self):
        self.assertEqual(self.model.visual(self.x).shape, (3, 9, 256))

    def test_02_text_projection(self):
        self.assertEqual(self.model.text(self.t).shape, (3, 256))

    def test_03_attention(self):
        visual = self.model.visual(self.x)
        query = self.model.text(self.t).unsqueeze(1)
        attended, _ = self.model.attention(query, visual, visual)
        self.assertEqual(attended.shape, (3, 1, 256))
        weights = self.model.eval()(self.x, self.t, return_attention=True)[2]
        self.assertEqual(weights.shape, (3, 8, 9))

    def test_04_observability(self):
        self.assertEqual(self.model(self.x, self.t)[0].shape, (3,))

    def test_05_compliance(self):
        self.assertEqual(self.model(self.x, self.t)[1].shape, (3,))

    def test_06_dynamic_patches(self):
        self.assertEqual(self.model(self.x[:, :4], self.t)[0].shape, (3,))

    def test_07_finite(self):
        self.assertTrue(all(torch.isfinite(v).all() for v in self.model(self.x, self.t)))

    def test_08_observation_loss(self):
        self.assertAlmostEqual(self.loss().observability.item(), np.log(2), places=6)

    def test_09_compliance_loss(self):
        self.assertAlmostEqual(self.loss().compliance.item(), np.log(2), places=6)

    def test_10_masked_placeholder(self):
        with torch.no_grad():
            self.c[1] = 100
        before = self.loss().total
        self.z[1] = 1
        torch.testing.assert_close(before, self.loss().total)

    def test_11_no_compliance(self):
        loss = masked_loss((self.o, self.c), self.zeros, self.zeros, self.ones, self.zeros)
        self.assertEqual(loss.compliance.item(), 0)
        loss.total.backward()
        torch.testing.assert_close(self.c.grad, self.zeros)

    def test_12_masked_gradient(self):
        self.loss().total.backward()
        self.assertEqual(self.c.grad[1].item(), 0)
        self.assertGreater(self.c.grad[0].abs().item(), 0)

    def test_13_invalid_label(self):
        self.y[0] = 2
        with self.assertRaises(ValueError):
            self.loss()

    def test_14_invalid_mask(self):
        with self.assertRaises(ValueError):
            masked_loss((self.o, self.c), self.y, self.z, self.ones, self.ones)

    def test_15_gradients(self):
        outputs = self.model(self.x, self.t)
        masked_loss(outputs, self.y, self.z, self.ones, self.y).total.backward()
        for param in self.model.parameters():
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
        self.assertGreater(self.model.attention.in_proj_weight.grad.abs().sum().item(), 0)

    def test_16_step(self):
        before = self.model.visual.weight.detach().clone()
        optimizer = torch.optim.AdamW(self.model.parameters(), weight_decay=0)
        run_epoch(self.model, [self.batch], self.device, self.config, optimizer)
        self.assertFalse(torch.equal(before, self.model.visual.weight))

    def test_17_no_grad(self):
        states = []
        self.model.register_forward_hook(lambda m, args, out: states.append(out[0].requires_grad))
        evaluate(self.model, [self.batch], self.device, self.config, include_pairs=False)
        self.assertEqual(states, [False])
        self.assertFalse(self.model.training)

    def test_18_policy(self):
        self.assertEqual(predict((self.o.new_tensor([0, 0, -1]), self.o.new_tensor([0, -1, 1]))).tolist(),
                         [0, 1, 2])

    def test_19_binary(self):
        metrics = binary([1, 1, 0, 0], [1, 0, 1, 0])
        for key in ("accuracy", "precision", "recall", "f1"):
            self.assertEqual(metrics[key], 0.5)
        self.assertIsNone(binary([], [])["accuracy"])

    def test_20_conditional(self):
        rows = [record(1, 0, 2), record(2, 2, 0)]
        rows[0]["predicted_compliant"] = True
        result = training_metrics(rows)["conditional_compliance"]
        self.assertEqual((result["count"], result["accuracy"]), (1, 1))

    def test_21_matrix(self):
        result = classification([0, 1, 2], [1, 1, 0], LABELS)
        self.assertEqual(result["confusion_matrix"], [[0, 1, 0], [0, 1, 0], [1, 0, 0]])

    def test_22_macro(self):
        self.assertAlmostEqual(classification([0, 1, 2], [1, 1, 0], LABELS)["macro_f1"], 2 / 9)

    def test_23_bilingual(self):
        result = training_metrics([record(1, 0, 1), record(2, 0, 1, "en")])["bilingual"]
        self.assertEqual((result["agreement_percent"], result["jointly_correct"]), (100, 0))

    def test_24_counterfactual(self):
        for guesses, expected in [((1, 0), 0), ((0, 1), 1)]:
            result = training_metrics([record(1, 0, guesses[0]), record(2, 1, guesses[1])])
            self.assertEqual(result["counterfactual"]["joint_accuracy"], expected)

    def test_25_seed(self):
        seed_everything(42)
        other = ROF(**self.arch).to(self.device)
        for a, b in zip(self.model.parameters(), other.parameters()):
            self.assertTrue(torch.equal(a, b))

    def test_26_checkpoint(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "model.safetensors"
            save_checkpoint(path, self.model, 0, {"architecture": self.arch})
            other = load_checkpoint(path, self.device)
            torch.testing.assert_close(self.model.eval()(self.x, self.t), other(self.x, self.t))

    def test_27_cached_dataset(self):
        with TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            index = root / "indexes" / "fixture.jsonl"
            row = dict(sample_id="a", split="train", language="tr", scene_group="s", semantic_group="g",
                       workspace_id="w", workspace_revision="1", instruction_id="i", instruction_revision="1",
                       requirement_id="r", question_id="S1.03", observable_target=False, compliance_target=None,
                       observability_loss_mask=1, compliance_loss_mask=0)
            settings = {}
            for kind, key, array in (("visual", "a" * 64, np.ones((9, 768))),
                                     ("text", "b" * 64, np.full(1024, 1 / 32))):
                spec = dict(kind=kind, shape=list(array.shape), storage_dtype="float32", grid=[3, 3],
                            encoder={"name": "mock", "image_size": 48})
                settings[kind] = spec
                path = feature_path(root, spec, key)
                save_feature(path, key, array, spec)
                row[kind + "_cache_key"] = key
                row[kind + "_feature_path"] = path.relative_to(ROOT).as_posix()
            write_index(index, [row])
            write_json(index.with_suffix(".json"), {"settings": settings, "index_sha256": file_hash(index)})
            dataset = CachedFeatureDataset(index.relative_to(ROOT).as_posix(), "train")
            losses, rows = run_epoch(self.model, [default_collate([dataset[0]])], self.device, self.config)
            self.assertEqual(losses["compliance_count"], 0)
            self.assertEqual(rows[0]["ground_truth_status"], LABELS[2])

    def test_28_smoke(self):
        optimizer = torch.optim.AdamW(self.model.parameters())
        losses, _ = run_epoch(self.model, [self.batch], self.device, self.config, optimizer)
        self.assertTrue(np.isfinite(losses["total_loss"]))
        self.assertEqual(losses["compliance_count"], 2)

    def test_29_weighted_epoch(self):
        epoch = EpochLoss(1)
        epoch.add((None, self.o.new_tensor(2), self.o.new_tensor(3)), 3, 1)
        epoch.add((None, self.o.new_tensor(6), self.o.new_tensor(1)), 1, 3)
        self.assertEqual(epoch.result()["total_loss"], 4.5)

    def test_30_fully_masked(self):
        losses = masked_loss((self.o, self.c), self.zeros, self.zeros, self.zeros, self.zeros)
        losses.total.backward()
        self.assertEqual(losses.total.item(), 0)
        torch.testing.assert_close(self.o.grad, self.zeros)
        torch.testing.assert_close(self.c.grad, self.zeros)


    def contrasts(self, a, b, *more):
        return training_metrics([a, b, *more])["counterfactual"]

    def test_31_quantity(self):
        a, b = record(1, 0, 0), record(2, 1, 1)
        b["instruction_id"] = "other"
        self.assertEqual(self.contrasts(a, b)["by_intervention_type"]["quantity"]["count"], 1)

    def test_32_operator(self):
        a, b = record(1, 0, 0), record(2, 1, 1)
        a["rule"]["operator"] = "gte"
        b["rule"].update(value=1)
        self.assertEqual(self.contrasts(a, b)["pairs"][0]["intervention_type"], "operator")

    def test_33_location(self):
        a, b = record(1, 0, 0), record(2, 1, 1)
        for row in (a, b):
            row["question_id"] = "S2.01"
            row["rule"].update(subject="hammer", predicate="location", operator="located_in", value=None)
        b["rule"]["zone"] = "tool_board"
        self.assertEqual(self.contrasts(a, b)["pairs"][0]["intervention_type"], "location")

    def test_34_unrelated(self):
        a = record(1, 0, 0)
        for field in ("subject", "predicate", "zone"):
            b = record(2, 1, 1)
            b["rule"][field] = "other"
            self.assertEqual(self.contrasts(a, b)["count"], 0)
        for field in ("workspace_revision", "workspace_id", "question_id"):
            b = record(2, 1, 1)
            b[field] = "other"
            self.assertEqual(self.contrasts(a, b)["count"], 0)

    def test_35_translations(self):
        a, b = record(1, 0, 0), record(2, 0, 0, "en")
        b["rule"] = a["rule"].copy()
        self.assertEqual(self.contrasts(a, b)["count"], 0)
        self.assertEqual(self.contrasts(a, record(3, 1, 1, "en"))["count"], 0)

    def test_36_image(self):
        a, b = record(1, 0, 0), record(2, 1, 1)
        b["visual_cache_key"] = "another"
        self.assertEqual(self.contrasts(a, b)["count"], 0)

    def test_37_joint_accuracy(self):
        result = self.contrasts(record(1, 0, 0), record(2, 1, 1), record(3, 1, 0))
        self.assertEqual((result["count"], result["jointly_correct"], result["joint_accuracy"]), (2, 1, .5))

    def test_38_changed_but_wrong(self):
        result = self.contrasts(record(1, 0, 1), record(2, 1, 0))
        self.assertEqual((result["prediction_change_rate"], result["joint_accuracy"]), (1, 0))

    def test_39_duplicates(self):
        a, b = record(1, 0, 0), record(2, 1, 1)
        self.assertEqual(self.contrasts(b, a, a.copy(), b.copy())["count"], 1)

    def test_40_empty(self):
        a, b = record(1, 0, 0), record(2, 1, 1)
        b["rule"] = a["rule"].copy()
        result = self.contrasts(a, b)
        self.assertEqual((result["count"], result["joint_accuracy"], result["prediction_change_rate"]),
                         (0, None, None))

    def test_41_observability(self):
        result = training_metrics([record(1, 0, 0), record(2, 2, 2)])
        self.assertEqual(result["counterfactual"]["count"], 0)
        self.assertEqual(result["observability_counterfactual"]["jointly_correct"], 1)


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
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    success = True
    for device in devices:
        print(f"Device: {device}", flush=True)
        TrainingTests.device = torch.device(device)
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TrainingTests)
        result = unittest.TextTestRunner(resultclass=Result, verbosity=0).run(suite)
        success = success and result.wasSuccessful() and result.testsRun == 41 and not result.skipped
    if not success:
        raise SystemExit(1)
    print("ROF Training Test: SUCCESS")
