"""The inputs of the one-factor credit models' C++ reference.

Probe source: migration-harness/cpp/probes/v143_experimental_onefactormodels/probe.cpp
Reference:    migration-harness/references/v143/experimental/onefactormodels.json

Not a test module: the leading underscore keeps pytest from collecting it.
"""

from __future__ import annotations

from functools import cache
from typing import Any

from pquantlib.experimental.credit.one_factor_copula import (
    OneFactorCopula,
    OneFactorGaussianCopula,
    OneFactorGaussianStudentCopula,
    OneFactorStudentCopula,
    OneFactorStudentGaussianCopula,
)
from pquantlib.testing import reference_reader, tolerance

REF: dict[str, Any] = reference_reader.load("v143/experimental/onefactormodels")

POOL = [0.02, 0.1, 0.2, 0.35, 0.05]
NOTIONALS = [100.0, 50.0, 80.0, 120.0, 60.0]
RECOVERIES = [0.4, 0.55, 0.2, 0.0, 1.0]
PROBS = [0.0, 1e-12, 1e-3, 0.05, 0.2, 0.9, 1.0]
FACTORS = [-6.0, -2.5, -1.0, 0.0, 0.5, 2.0, 4.5]
MODEL_A = [0.1, 2.2]
RR_MEAN = [0.4, 0.55, 0.2]
RR_LOADING = [0.3, 0.6, 0.0]
PATHS = 200

GAUSSIAN = ["gauss0", "gauss20", "gauss50", "gauss95"]  # correlation in percent
#: The probe numbers its generators' seeds in this order, from 42.
COPULAS = [*GAUSSIAN, "gauss100", "student", "gaussstudent", "studentgauss"]


@cache
def copula(tag: str) -> OneFactorCopula:
    if tag == "student":
        return OneFactorStudentCopula(0.5, nz=5, nm=4)
    if tag == "gaussstudent":
        return OneFactorGaussianStudentCopula(0.5, nz=5)
    if tag == "studentgauss":
        return OneFactorStudentGaussianCopula(0.5, nm=4)
    return OneFactorGaussianCopula(int(tag.removeprefix("gauss")) / 100.0)


def seed(tag: str) -> int:
    return 42 + COPULAS.index(tag)


def check(actual: list[float], key: str) -> None:
    for i, (a, e) in enumerate(zip(actual, REF[key], strict=True)):
        tolerance.tight(a, e, reason=f"{key}[{i}]")
