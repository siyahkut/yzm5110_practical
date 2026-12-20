"""CPU-only infrastructure checks using temporary arrays and lightweight encoders."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from five_s_assist.dataset.validation import file_hash
from five_s_assist.features.cache import atomic_write, load_feature, save_feature, write_json
from five_s_assist.features.cache_keys import text_key, visual_key
from five_s_assist.features.dataset import CachedFeatureDataset
from five_s_assist.features.extraction import extract_phase
from five_s_assist.features.index import feature_path, plan, write_index
from five_s_assist.paths import ROOT


class MockEncoder:
    def __init__(self):
        self.model = SimpleNamespace(training=False)
        self.calls = 0

    def get_info(self):
        return {"frozen": True}

    def encode(self, texts):
        self.calls += 1
        return {"embeddings": torch.full((len(texts), 1024), 1 / 32)}


class CacheTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory(dir=ROOT)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.image = self.root / "content.dat"
        self.image.write_bytes(b"fixture bytes")
        self.visual = dict(kind="visual", encoder={"name": "mock", "image_size": 224},
                           shape=[196, 768], grid=[14, 14], storage_dtype="float32",
                           weights="a", preprocessing="v1", implementation="source")
        self.text = dict(kind="text", encoder={"name": "mock"}, shape=[1024],
                         storage_dtype="float32", preprocessing="tok", serialization_mode="natural")
        self.settings = {"visual": self.visual, "text": self.text}
        self.array = np.full(1024, 1 / 32, dtype=np.float32)
        self.key = text_key("test", self.text)
        self.path = feature_path(self.root, self.text, self.key)
        self.item = SimpleNamespace(
            image=self.image, text="test",
            metadata=dict(sample_id="a", split="train", language="en", scene_group="scene",
                          semantic_group="sem", workspace_id="ws", workspace_revision="1",
                          instruction_id="i", instruction_revision="1", requirement_id="r", question_id="S1.03"),
            targets=dict(observable=False, compliant=None, observability_loss_mask=1, compliance_loss_mask=0),
        )

    def entries(self):
        return plan([self.item], self.root, self.settings)

    def save(self):
        save_feature(self.path, self.key, self.array, self.text)

    def cached(self, split=None):
        rows, _ = self.entries()
        row = rows[0]
        key = row["visual_cache_key"]
        save_feature(feature_path(self.root, self.visual, key), key, np.ones((196, 768)), self.visual)
        self.save()
        index = self.root / "indexes" / "mock.jsonl"
        write_index(index, rows)
        write_json(index.with_suffix(".json"), {"index_sha256": file_hash(index), "settings": self.settings})
        return CachedFeatureDataset(index.relative_to(ROOT).as_posix(), split)

    def test_01_visual_determinism(self):
        self.assertEqual(visual_key("a", self.visual), visual_key("a", dict(reversed(list(self.visual.items())))))

    def test_02_text_determinism(self):
        self.assertEqual(self.key, text_key("test", self.text.copy()))

    def test_03_content(self):
        before = self.entries()[0][0]
        self.image.write_bytes(b"new content")
        self.assertNotEqual(before["visual_cache_key"], self.entries()[0][0]["visual_cache_key"])

    def test_04_resolution(self):
        changed = dict(self.visual, encoder={"name": "mock", "image_size": 448})
        self.assertNotEqual(visual_key("a", self.visual), visual_key("a", changed))

    def test_05_preprocessing(self):
        self.assertNotEqual(visual_key("a", self.visual), visual_key("a", dict(self.visual, preprocessing="v2")))

    def test_06_weights(self):
        self.assertNotEqual(visual_key("a", self.visual), visual_key("a", dict(self.visual, weights="b")))

    def test_07_quantity(self):
        self.assertNotEqual(text_key("eq 2", self.text), text_key("eq 3", self.text))

    def test_08_operator(self):
        self.assertNotEqual(text_key("lte 2", self.text), text_key("gte 2", self.text))

    def test_09_languages(self):
        self.assertNotEqual(text_key("Çekiç", self.text), text_key("Hammer", self.text))

    def test_10_mode(self):
        self.assertNotEqual(self.key, text_key("test", dict(self.text, serialization_mode="structured")))

    def test_11_dtype(self):
        self.assertNotEqual(self.key, text_key("test", dict(self.text, storage_dtype="float16")))

    def test_12_round_trip(self):
        self.save()
        np.testing.assert_array_equal(load_feature(self.path, self.key, self.text), self.array)

    def test_13_visual_shape(self):
        with self.assertRaises(ValueError):
            save_feature(self.path, self.key, np.zeros((197, 768)), self.visual)

    def test_14_text_shape(self):
        with self.assertRaises(ValueError):
            save_feature(self.path, self.key, self.array[:512], self.text)

    def test_15_finite(self):
        self.array[0] = np.nan
        with self.assertRaises(ValueError):
            self.save()

    def test_16_corruption(self):
        self.save()
        self.path.write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_feature(self.path, self.key, self.text)

    def test_17_duplicate_image(self):
        other = self.root / "copy.dat"
        other.write_bytes(self.image.read_bytes())
        duplicate = SimpleNamespace(**dict(vars(self.item), image=other, text="other"))
        _, sources = plan([self.item, duplicate], self.root, self.settings)
        self.assertEqual(len(sources["visual"]), 1)

    def test_18_duplicate_text(self):
        duplicate = SimpleNamespace(**dict(vars(self.item), metadata=dict(self.item.metadata, sample_id="b",
                                                                          instruction_revision="2")))
        _, sources = plan([self.item, duplicate], self.root, self.settings)
        self.assertEqual(len(sources["text"]), 1)

    def test_19_skip_encoder(self):
        encoder = MockEncoder()
        factory = Mock(return_value=encoder)
        for expected in (0, 1):
            stats = extract_phase(self.root, self.text, {self.key: "test"}, 8,
                                  torch.device("cpu"), factory=factory)
            self.assertEqual(stats["hits"], expected)
        factory.assert_called_once()
        self.assertEqual(encoder.calls, 1)

    def test_20_index(self):
        dataset = self.cached()
        self.assertEqual(len(dataset), 1)
        self.assertEqual(dataset[0]["visual_features"].shape, (196, 768))
        self.assertEqual(dataset[0]["text_features"].shape, (1024,))

    def test_21_split(self):
        self.assertEqual(len(self.cached("val")), 0)

    def test_22_compliance_mask(self):
        dataset = self.cached()
        self.assertIsNone(dataset.rows[0]["compliance_target"])
        self.assertEqual(dataset[0]["compliance_loss_mask"].item(), 0)
        self.assertEqual(dataset[0]["observability_loss_mask"].item(), 1)

    def test_23_inactive(self):
        self.item.targets.update(observability_loss_mask=0, observable=None)
        self.assertEqual(self.entries()[0], [])

    def test_24_metadata(self):
        result = self.cached()[0]
        self.assertNotIn("sample_id", result)
        self.assertEqual(result["metadata"]["sample_id"], "a")

    def test_25_label_change(self):
        before = self.entries()[1]
        self.item.targets.update(observable=True, compliant=False, compliance_loss_mask=1)
        self.assertEqual(before, self.entries()[1])

    def test_26_half_precision(self):
        settings = dict(self.text, storage_dtype="float16")
        key = text_key("test", settings)
        path = feature_path(self.root, settings, key)
        save_feature(path, key, self.array, settings)
        result = load_feature(path, key, settings)
        self.assertEqual(result.dtype, np.float16)
        np.testing.assert_array_equal(result, self.array)

    def test_27_missing(self):
        self.save()
        self.path.unlink()
        with self.assertRaises(FileNotFoundError):
            load_feature(self.path, self.key, self.text)

    def test_28_tokenizer(self):
        self.assertNotEqual(self.key, text_key("test", dict(self.text, preprocessing="new tokenizer")))

    def test_29_implementation(self):
        updated = dict(self.visual, implementation="new source")
        self.assertNotEqual(visual_key("a", self.visual), visual_key("a", updated))

    def test_30_atomic_write(self):
        self.save()
        before = self.path.read_bytes()
        with self.assertRaises(RuntimeError):
            with atomic_write(self.path) as stream:
                stream.write(b"partial")
                raise RuntimeError("interrupted")
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(len(list(self.path.parent.iterdir())), 2)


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
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CacheTests)
    result = unittest.TextTestRunner(resultclass=Result, verbosity=0).run(suite)
    if result.testsRun != 30 or not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)
    print("Feature Cache Test: SUCCESS")
