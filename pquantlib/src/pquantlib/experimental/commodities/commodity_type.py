"""CommodityType — commodity-type flyweight (Heating Oil, WTI, ...).

# C++ parity: ql/experimental/commodities/commoditytype.hpp +
#             commoditytype.cpp (v1.44.1).

Flyweight: a static ``commodityTypes_`` map (keyed on ``code``) shares one
``Data`` instance across all ``CommodityType`` objects with the same code.
PQuantLib reproduces this with a module-level ``_commodity_types`` dict.
"""

from __future__ import annotations

from dataclasses import dataclass


class CommodityType:
    """Commodity type (e.g. name ``"Heating Oil"``, code ``"HO"``).

    Default construction yields an "empty" placeholder (parity with C++
    ``CommodityType() = default``).

    # C++ parity: ``CommodityType(name, code)``; up to v1.43 the header
    # named the two arguments the other way round.
    """

    @dataclass
    class Data:
        """Flyweight payload.

        # C++ parity: ``struct CommodityType::Data`` in
        # commoditytype.hpp:62 (declaration) + :65-70 (definition).
        """

        name: str
        code: str

    def __init__(self, name: str | None = None, code: str | None = None) -> None:
        if name is None and code is None:
            self._data: CommodityType.Data | None = None
            return
        # Both must be present for a non-empty type.
        assert name is not None
        assert code is not None
        existing = _commodity_types.get(code)
        if existing is not None:
            self._data = existing
        else:
            data = CommodityType.Data(name, code)
            _commodity_types[code] = data
            self._data = data

    @property
    def code(self) -> str:
        """Commodity code, e.g. ``"HO"`` (see ctor argument-order note)."""
        assert self._data is not None
        return self._data.code

    @property
    def name(self) -> str:
        """Name, e.g. ``"Heating Oil"`` (see ctor argument-order note)."""
        assert self._data is not None
        return self._data.name

    def empty(self) -> bool:
        """True if this is the default-constructed placeholder."""
        return self._data is None

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CommodityType):
            return NotImplemented
        if self.empty() and other.empty():
            return True
        if self.empty() or other.empty():
            return False
        return self.code == other.code

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result

    def __hash__(self) -> int:
        return hash(self.code) if self._data is not None else hash(None)

    def __str__(self) -> str:
        return self.code if self._data is not None else "null commodity type"

    def __repr__(self) -> str:
        return f"CommodityType({self.__str__()!r})"


# Module-level flyweight registry (parity with C++ static commodityTypes_ map,
# keyed on code). Constructing a second CommodityType with an already-registered
# code silently discards the new name (commoditytype.cpp:28-38; pinned by
# ``ct_again_name``).
_commodity_types: dict[str, CommodityType.Data] = {}


class NullCommodityType(CommodityType):
    """The ``<NULL>`` commodity type (parity with C++ ``NullCommodityType``)."""

    def __init__(self) -> None:
        super().__init__("<NULL>", "<NULL>")
