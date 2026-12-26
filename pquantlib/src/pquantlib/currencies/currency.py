"""Currency descriptor — ISO 4217 unit of account.

# C++ parity: ql/currency.hpp + ql/currency.cpp (v1.43).

As in C++, a currency built without arguments is empty: it holds no data, and its inspectors fail with "no currency
data provided". Two currencies are equal if both are empty, or if neither is and their names are the same.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.math.rounding import Rounding

if TYPE_CHECKING:
    from pquantlib.currencies.money import Money


@dataclass(frozen=True, slots=True)
class _Data:
    """C++ ``Currency::Data``."""

    name: str
    code: str
    numeric_code: int
    symbol: str
    fraction_symbol: str
    fractions_per_unit: int
    rounding: Rounding
    triangulation_currency: Currency | None
    minor_unit_codes: frozenset[str]


class Currency:
    """ISO 4217 currency descriptor.

      - ``name``: full English name (e.g. ``"U.S. dollar"``).
      - ``code``: 3-letter ISO code (e.g. ``"USD"``).
      - ``numeric_code``: ISO numeric code (e.g. ``840``).
      - ``symbol``: short symbol (e.g. ``"$"``).
      - ``fraction_symbol``: cents/pence symbol if any (e.g. ``"c"``).
      - ``fractions_per_unit``: e.g. 100 for cents.
      - ``rounding``: per-currency rounding policy.
      - ``triangulation_currency``: the currency an exchange rate is routed through when no direct rate exists, or
        ``None`` where C++ has an empty currency. Only the pre-euro legacy currencies carry one (always EUR).
      - ``minor_unit_codes``: alternative codes for the minor unit, e.g. ``GBp``/``GBX`` for GBP. No v1.43 currency
        populates it.
    """

    __slots__ = ("_data",)

    def __init__(
        self,
        name: str | None = None,
        code: str = "",
        numeric_code: int = 0,
        symbol: str = "",
        fraction_symbol: str = "",
        fractions_per_unit: int = 100,
        rounding: Rounding | None = None,
        triangulation_currency: Currency | None = None,
        minor_unit_codes: frozenset[str] = frozenset(),
    ) -> None:
        self._data: _Data | None = (
            None
            if name is None
            else _Data(
                name,
                code,
                numeric_code,
                symbol,
                fraction_symbol,
                fractions_per_unit,
                rounding if rounding is not None else Rounding(),
                triangulation_currency,
                minor_unit_codes,
            )
        )

    def _checked(self) -> _Data:
        if self._data is None:
            qassert.fail("no currency data provided")
        return self._data

    @property
    def name(self) -> str:
        return self._checked().name

    @property
    def code(self) -> str:
        return self._checked().code

    @property
    def numeric_code(self) -> int:
        return self._checked().numeric_code

    @property
    def symbol(self) -> str:
        return self._checked().symbol

    @property
    def fraction_symbol(self) -> str:
        return self._checked().fraction_symbol

    @property
    def fractions_per_unit(self) -> int:
        return self._checked().fractions_per_unit

    @property
    def rounding(self) -> Rounding:
        return self._checked().rounding

    @property
    def triangulation_currency(self) -> Currency | None:
        return self._checked().triangulation_currency

    @property
    def minor_unit_codes(self) -> frozenset[str]:
        return self._checked().minor_unit_codes

    def empty(self) -> bool:
        """True if this currency was built without data."""
        return self._data is None

    def __mul__(self, value: float) -> Money:
        """An amount in this currency: ``50000.0 * EURCurrency()``."""
        from pquantlib.currencies.money import Money  # noqa: PLC0415 - money.py imports this module

        return Money(value, self)

    __rmul__ = __mul__

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Currency):
            return NotImplemented
        if self._data is None or other._data is None:
            return self._data is other._data
        return self._data.name == other._data.name

    def __hash__(self) -> int:
        return hash(None if self._data is None else self._data.name)

    def __str__(self) -> str:
        return "null currency" if self._data is None else self._data.code

    def __repr__(self) -> str:
        return f"Currency({self})"
