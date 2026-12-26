"""The platform report records the raw probe differences before Linux reference selection."""
import tempfile
import unittest
from pathlib import Path

import regenerate


class PlatformReportTest(unittest.TestCase):
    def test_keeps_small_moves_and_unfiltered_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            name = "v143/experimental/pso.json"
            (root / name).parent.mkdir(parents=True)
            (root / name).write_text('{"x": 1, "error": "nan"}')
            (root / "small.json").write_text('{"y": 0.0}')
            data = {name: '{"x": 2, "error": "-nan"}', "small.json": '{"y": 1e-17}'}
            report = regenerate.platform_report(data, root)
            self.assertEqual(report[name]["max_scaled_difference"], 0.5)
            self.assertEqual(report[name]["largest_at"], "/x")
            self.assertEqual(report[name]["other_differences"], 1)
            self.assertEqual(report["small.json"]["max_scaled_difference"], 1e-17 / 0.01)
            for path, raw in data.items():
                self.assertIsNone(regenerate.for_linux(path, raw, root))

    def test_new_and_unchanged_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "known.json").write_text("{}")
            report = regenerate.platform_report({"known.json": "{}", "new.json": "{}"}, root)
            self.assertEqual(report["known.json"]["numeric_differences"], 0)
            self.assertEqual(report["new.json"], {"missing_baseline": True})


if __name__ == "__main__":
    unittest.main()
