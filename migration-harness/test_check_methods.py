"""Run with python3 -m unittest discover -s migration-harness -p test_check_methods.py."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import check_methods
from check_methods import audit


class MethodCoverageTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.cpp = self.root / "ql"
        self.cpp.mkdir()
        self.py = self.root / "port"
        self.py.mkdir()
        (self.cpp / "price.hpp").write_text("""
            // class Noise { public: void missing(); };
            class Price final {
                void internal();
              public:
                virtual double fairRate() const = 0;
                int samples() const { return count_; }
              protected:
                void calculate();
            };
        """)

    def check(self, code: str) -> list[str]:
        (self.py / "price.py").write_text(code)
        return audit(self.cpp, [self.py], {}, {})

    def test_inheritance_and_property(self) -> None:
        self.assertEqual(
            self.check("""
class Base:
    def fair_rate(self): return 1.0
class Price(Base):
    @property
    def samples(self): return 2
"""),
            [],
        )

    def test_same_file_is_not_the_class(self) -> None:
        issues = self.check("""
class Other:
    def fair_rate(self): return 1.0
class Price:
    def samples(self): return 2
""")
        self.assertTrue(any("Price.fairRate" in issue for issue in issues), issues)

    def test_new_stub_even_outside_matching_classes(self) -> None:
        for body in (
            "pass",
            "...",
            "return ...",
            "return NotImplemented",
            "raise NotImplementedError",
            "raise NotImplementedError('future')",
            "qassert.fail('not implemented yet')",
            "raise RuntimeError('not ported')",
            "msg = 'unsupported in this port'\n        raise ValueError(msg)",
            "if flag: raise NotImplementedError\n        return 1",
        ):
            with self.subTest(body=body):
                issues = self.check(f"""
class Price:
    def fair_rate(self): return 1.0
    def samples(self): return 2
class Extension:
    def later(self, flag):
        {body}
""")
                self.assertTrue(any("Extension.later" in issue for issue in issues), issues)

    def test_contracts_and_documentation_are_not_stubs(self) -> None:
        self.assertEqual(
            self.check("""
class Price:
    def fair_rate(self):
        'Not implemented in earlier versions.'
        return 1.0
    def samples(self): return 2
class Contract(Protocol):
    def later(self): ...
class Abstract(ABC):
    @abstractmethod
    def operation(self): pass
"""),
            [],
        )

    def test_renamed_member_and_reviewed_refusal(self) -> None:
        file = self.py / "price.py"
        file.write_text("""
class Price:
    def rate(self): return 2
    def samples(self): raise NotImplementedError
""")
        names = {"price.hpp Price.fairRate": "Price.rate"}
        refusals = {"price.py Price.samples NotImplementedError": "pure virtual in fixture"}
        self.assertEqual(audit(self.cpp, [self.py], names, refusals), [])
        file.write_text(
            file.read_text()
            .replace("rate(self)", "gone(self)")
            .replace("raise NotImplementedError", "return 1")
        )
        issues = audit(self.cpp, [self.py], names, refusals)
        self.assertTrue(any("missing Python equivalent Price.rate" in issue for issue in issues))
        self.assertTrue(any("Stale exception" in issue for issue in issues))

    def test_default_source_and_explicit_source(self) -> None:
        self.check("class Price:\n    def fair_rate(self): return 1\n    def samples(self): return 2\n")
        pinned = self.root / "cpp" / "quantlib"
        pinned.mkdir(parents=True)
        (pinned / "ql").mkdir()
        (pinned / "ql" / "price.hpp").write_text((self.cpp / "price.hpp").read_text())
        for name in ("method_equivalents.tsv", "method_refusals.tsv"):
            (self.root / name).write_text("")
        with patch.object(check_methods, "HERE", self.root), patch.object(check_methods, "ROOTS", [self.py]):
            for args in ([], ["--source", str(self.root)]):
                with patch.object(sys, "argv", ["check_methods.py", *args]):
                    self.assertEqual(check_methods.main(), 0)

    def test_empty_source_fails_closed(self) -> None:
        (self.cpp / "price.hpp").unlink()
        self.assertTrue(self.check("class Price: pass"))


if __name__ == "__main__":
    unittest.main()
