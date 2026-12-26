"""The platform report records the raw probe differences before Linux reference selection."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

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


class LinuxInventoryTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.base = self.root / "references/v143/cf/overnightcoupon.json"
        self.overlay = self.root / "references-linux/v143/cf/overnightcoupon.json"
        self.report = self.root / "platform.json"
        self.base.parent.mkdir(parents=True)
        self.overlay.parent.mkdir(parents=True)
        self.probe = self.root / "v143_cf_overnightcoupon_probe"
        self.probe.write_text("#!/bin/sh\necho 12\n")
        self.probe.chmod(0o755)

    def invoke(self, *args: str, platform: str = "linux") -> tuple[int, str]:
        argv = ["regenerate.py", "--probes", str(self.root), "--references", str(self.root / "references"),
                "--platform-report", str(self.report), "--jobs", "1", *args]
        output = io.StringIO()
        with (
            patch("sys.argv", argv), patch("sys.platform", platform),
            patch.object(regenerate, "targets", return_value={self.probe.name}),
            redirect_stdout(output), redirect_stderr(output),
        ):
            try:
                regenerate.main()
            except SystemExit as exc:
                return int(exc.code or 0), output.getvalue()
        return 0, output.getvalue()

    def test_nonpositive_runs_fail_before_reporting_or_writing(self) -> None:
        for args in (("--runs=0",), ("--runs", "-1")):
            with self.subTest(args=args):
                status, output = self.invoke("--write", *args, platform="darwin")
                self.assertEqual(status, 2, output)
                self.assertIn("--runs", output)
                self.assertFalse(self.report.exists())
                self.assertFalse(self.base.exists())

    def test_nonpositive_jobs_fail_before_reporting_or_writing(self) -> None:
        for args in (("--jobs=0",), ("--jobs", "-1")):
            with self.subTest(args=args):
                status, output = self.invoke("--write", *args, platform="darwin")
                self.assertEqual(status, 2, output)
                self.assertIn("--jobs", output)
                self.assertFalse(self.report.exists())
                self.assertFalse(self.base.exists())

    def test_run_probe_never_returns_success_without_a_run(self) -> None:
        for runs in (0, -1):
            with self.subTest(runs=runs):
                text, problem = regenerate.run_probe(self.probe, runs, timeout=1)
                self.assertTrue(problem)
                self.assertEqual(text, "")

    def test_default_and_explicit_probe_counts(self) -> None:
        self.base.write_text("12")
        self.probe.write_text('#!/bin/sh\necho run >> "$0.runs"\necho 12\n')
        log = self.probe.with_suffix(".runs")
        for args, count in (((), 3), (("--runs=1",), 1), (("--runs", "3"), 3), (("--runs=4",), 4)):
            with self.subTest(args=args):
                log.write_text("")
                status, output = self.invoke(*args)
                self.assertEqual(status, 0, output)
                self.assertEqual(log.read_text().splitlines(), ["run"] * count)

    def test_missing_base_fails_even_on_write_and_preserves_overlay(self) -> None:
        for args in ((), ("--write", "overnightcoupon")):
            with self.subTest(args=args):
                if args:
                    self.overlay.write_text("42")
                status, output = self.invoke(*args)
                self.assertEqual(status, 1, output)
                self.assertIn("v143/cf/overnightcoupon.json", output)
                self.assertEqual(json.loads(self.report.read_text())["v143/cf/overnightcoupon.json"],
                                 {"missing_baseline": True})
                if args:
                    self.assertEqual(self.overlay.read_text(), "42")

    def test_unowned_overlay_fails_only_a_full_inventory(self) -> None:
        self.base.write_text("12")
        stale = self.root / "references-linux/unowned.json"
        stale.write_text("42")
        self.assertEqual(self.invoke("overnightcoupon")[0], 0)
        for args in ((), ("--write",)):
            with self.subTest(args=args):
                status, output = self.invoke(*args)
                self.assertEqual(status, 1, output)
                self.assertIn("unowned.json", output)
                self.assertEqual(stale.read_text(), "42")

    def test_linux_gate_checks_required_and_redundant_overlays(self) -> None:
        self.base.write_text("NaN")
        self.assertEqual(self.invoke()[0], 1)
        self.assertEqual(self.invoke("--write")[0], 0)
        self.assertEqual(self.overlay.read_text(), "12\n")
        self.assertEqual(self.invoke()[0], 0)
        self.base.write_text("12")
        self.assertEqual(self.invoke()[0], 1)
        self.assertEqual(self.invoke("--write")[0], 0)
        self.assertFalse(self.overlay.exists())


if __name__ == "__main__":
    unittest.main()
