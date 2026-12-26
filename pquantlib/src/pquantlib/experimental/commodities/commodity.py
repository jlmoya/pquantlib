"""Commodity — abstract base class for commodity instruments.

# C++ parity: ql/experimental/commodities/commodity.hpp + commodity.cpp
#             (v1.42.1).

A lazy-object NPV holder (subclasses :class:`Instrument`) that additionally
tracks per-trade *secondary costs* and a list of *pricing errors* accumulated
during pricing. Concrete commodity instruments (EnergyCommodity / EnergySwap /
EnergyFuture, ...) land in W7-C and subclass this.

The C++ ``SecondaryCosts`` (``map<string, any>``) is a plain dict here;
``SecondaryCostAmounts`` (``map<string, Money>``) and ``PricingErrors``
(``vector<PricingError>``) are a dict and a list that print as in C++.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any

from pquantlib.currencies.money import Money
from pquantlib.instruments.instrument import Instrument

# C++ parity: typedef std::map<std::string, ext::any> SecondaryCosts;
SecondaryCosts = dict[str, Any]


class SecondaryCostAmounts(dict[str, Money]):
    """The amount of each secondary cost; printed, a table in the order of the names with their total."""

    def __str__(self) -> str:
        code = ""
        total = 0.0
        lines = ["secondary costs"]
        for name, money in sorted(self.items()):
            # The code of the first amount stands behind all of them.
            code = code or money.currency.code
            total += money.value
            lines.append(f"{name:<28}{money.value:12.2f} {code}")
        lines.append(f"{'total':<28}{total:12.2f} {code}")
        return "\n".join(lines) + "\n"


class PricingErrorLevel(IntEnum):
    """Severity of a pricing error (parity with ``PricingError::Level``)."""

    INFO = 0
    WARNING = 1
    ERROR = 2
    FATAL = 3


@dataclass
class PricingError:
    """A single pricing diagnostic (parity with C++ ``PricingError``)."""

    error_level: PricingErrorLevel
    error: str
    detail: str = ""
    trade_id: str = ""

    # Nested enum alias for the C++ idiom ``PricingError.Level.INFO``.
    Level = PricingErrorLevel

    def __str__(self) -> str:
        prefix = {
            PricingErrorLevel.INFO: "info: ",
            PricingErrorLevel.WARNING: "warning: ",
            PricingErrorLevel.ERROR: "*** error: ",
            PricingErrorLevel.FATAL: "*** fatal: ",
        }[self.error_level]
        out = prefix + self.error
        if self.detail:
            out += f": {self.detail}"
        return out


class PricingErrors(list[PricingError]):
    """The errors of a calculation; printed, one on each line."""

    def __str__(self) -> str:
        return "\n".join(["*** pricing errors", *map(str, self)]) + "\n" if self else ""


class Commodity(Instrument):
    """Abstract commodity instrument base (lazy-object NPV + diagnostics).

    Concrete subclasses (W7-C) must implement :meth:`is_expired` and the
    engine plumbing inherited from :class:`Instrument`.
    """

    def __init__(self, secondary_costs: SecondaryCosts | None = None) -> None:
        super().__init__()
        self._secondary_costs: SecondaryCosts = (
            secondary_costs if secondary_costs is not None else {}
        )
        # ``mutable`` in C++: populated during pricing.
        self._pricing_errors: PricingErrors = PricingErrors()
        self._secondary_cost_amounts: SecondaryCostAmounts = SecondaryCostAmounts()

    @property
    def secondary_costs(self) -> SecondaryCosts:
        return self._secondary_costs

    @property
    def secondary_cost_amounts(self) -> SecondaryCostAmounts:
        return self._secondary_cost_amounts

    @property
    def pricing_errors(self) -> PricingErrors:
        return self._pricing_errors

    def add_pricing_error(
        self,
        error_level: PricingErrorLevel,
        error: str,
        detail: str = "",
    ) -> None:
        """Append a pricing diagnostic (parity with ``addPricingError``)."""
        self._pricing_errors.append(PricingError(error_level, error, detail))
