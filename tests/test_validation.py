import unittest
from five_s_assist.paths import repo_path
from five_s_assist.validation import validate
class TestValidation(unittest.TestCase):
    def test_template(self):
        errors, counts=validate('data/annotations/template.jsonl',False)
        self.assertEqual(errors,[])
        self.assertEqual(sum(counts.values()),3)
    def test_escape(self):
        with self.assertRaises(ValueError): repo_path('../outside')
    def test_absolute(self):
        with self.assertRaises(ValueError): repo_path('/tmp/foo')

    def test_v2_template(self):
        from five_s_assist.dataset.registry import DomainRegistry
        from five_s_assist.dataset.validation import validate_dataset

        report = validate_dataset(
            "data/annotations/template.v2.jsonl", DomainRegistry.from_files(),
            check_images=False, manifest="data/manifests/image_provenance.template.jsonl",
        )
        items = report.require_valid()
        self.assertEqual({item.metadata["language"] for item in items}, {"tr", "en"})
        self.assertEqual(len({item.image for item in items}), 1)
        self.assertEqual(items[0].targets, items[1].targets)

    def test_v2_image_directory(self):
        from five_s_assist.dataset.schema import image_path

        for path in ("data/pilot/sample.jpg", "data/images/../annotations/template.jsonl"):
            with self.assertRaises(ValueError):
                image_path(path)


if __name__ == "__main__":
    unittest.main()
