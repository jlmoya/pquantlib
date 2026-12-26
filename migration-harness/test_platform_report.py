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

    def test_nonfinite_changes_require_an_overlay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            name = "v143/cf/overnightcoupon.json"
            (root / name).parent.mkdir(parents=True)
            for old, new in (("NaN", "12"), ("-Infinity", "42"), ("Infinity", "-Infinity"),
                             ("12", "NaN"), ("NaN", "Infinity"), ("42", "Infinity")):
                with self.subTest(old=old, new=new):
                    (root / name).write_text(old)
                    self.assertIsNone(regenerate.for_linux(name, old, root))
                    self.assertEqual(regenerate.for_linux(name, new, root), new)
                    report = regenerate.platform_report({name: new}, root)[name]
                    self.assertEqual(report["numeric_differences"], 0)
                    self.assertEqual(report["other_differences"], 1)

    def test_extreme_finite_distances(self) -> None:
        for old, new, size in ((10**400, 1, 1.0), (1.0, 10**400, 1.0), (-10**400, 10**400, 2.0),
                               (-1.79e308, 1.79e308, 2.0), (2**60 + 1, float(2**60), 2**-60)):
            with self.subTest(old=old, new=new):
                self.assertEqual(list(regenerate.differences(old, new)), [("", size)])

    def test_boolean_is_not_a_number(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "flags.json").write_text("[true, 0.0, true]")
            new = "[1, false, true]"
            report = regenerate.platform_report({"flags.json": new}, root)["flags.json"]
            self.assertEqual(report["other_differences"], 2)
            self.assertEqual(report["numeric_differences"], 0)
            self.assertEqual(regenerate.for_linux("flags.json", new, root), new)

    def test_faure_integer_move_keeps_its_size_and_requires_an_overlay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            name = "v143/math/randomnumbers.json"
            (root / name).parent.mkdir(parents=True)
            (root / name).write_text('{"int_sequences": [[4611686018427387904]]}')
            new = '{"int_sequences": [[4611686018427387905]]}'
            report = regenerate.platform_report({name: new}, root)[name]
            self.assertEqual(report["max_scaled_difference"], 2**-62)
            self.assertEqual(report["largest_at"], "/int_sequences[0][0]")
            self.assertEqual(regenerate.for_linux(name, new, root), new)

    def test_signed_zero_and_native_float_thresholds(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("java/experimental/math/isotropic/walk.json", "ordinary.json"):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text("[0.0]")
                for new in ("[-0.0]", "[-0]"):
                    with self.subTest(name=name, new=new):
                        self.assertEqual(regenerate.for_linux(name, new, root), new)
                        report = regenerate.platform_report({name: new}, root)[name]
                        self.assertEqual(report["other_differences"], 1)
                self.assertIsNone(regenerate.for_linux(name, "[0]", root))
                expected = "[1e-17]" if name.startswith("java/") else None
                self.assertEqual(regenerate.for_linux(name, "[1e-17]", root), expected)
                self.assertEqual(regenerate.for_linux(name, "[2e-15]", root), "[2e-15]")

    def test_new_and_unchanged_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "known.json").write_text("{}")
            report = regenerate.platform_report({"known.json": "{}", "new.json": "{}"}, root)
            self.assertEqual(report["known.json"]["numeric_differences"], 0)
            self.assertEqual(report["new.json"], {"missing_baseline": True})


if __name__ == "__main__":
    unittest.main()
