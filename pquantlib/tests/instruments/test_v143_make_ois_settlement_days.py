"""Settlement days MakeOIS takes from the overnight index.

Probe source: migration-harness/cpp/probes/v143_inst_oissettlement/probe.cpp
Reference:    migration-harness/references/v143/inst/oissettlement.json
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import pytest

from pquantlib.indexes.ibor.aonia import Aonia
from pquantlib.indexes.ibor.corra import Corra
from pquantlib.indexes.ibor.destr import Destr
from pquantlib.indexes.ibor.eonia import Eonia
from pquantlib.indexes.ibor.estr import Estr
from pquantlib.indexes.ibor.fed_funds import FedFunds
from pquantlib.indexes.ibor.kofr import Kofr
from pquantlib.indexes.ibor.nzocr import Nzocr
from pquantlib.indexes.ibor.saron import Saron
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.ibor.sonia import Sonia
from pquantlib.indexes.ibor.swestr import Swestr
from pquantlib.indexes.ibor.tonar import Tonar
from pquantlib.indexes.overnight_index import OvernightIndex
from pquantlib.instruments.make_ois import MakeOIS
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader
from pquantlib.time.date import Date
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REF = reference_reader.load("v143/inst/oissettlement")
_TODAY = Date(_REF["today"])


@pytest.fixture(autouse=True)
def evaluation_date() -> Iterator[None]:
    ObservableSettings().evaluation_date = _TODAY
    yield
    ObservableSettings().evaluation_date = None


def _cloned_corra() -> OvernightIndex:
    corra = Corra()
    return corra.clone(FlatForward.from_rate(_TODAY, 0.03, corra.day_counter()))


_INDEXES: dict[str, Callable[[], OvernightIndex]] = {
    "Sonia": Sonia,
    "Corra": Corra,
    "Eonia": Eonia,
    "Estr": Estr,
    "FedFunds": FedFunds,
    "Sofr": Sofr,
    "Aonia": Aonia,
    "Tonar": Tonar,
    "Saron": Saron,
    "Nzocr": Nzocr,
    "Destr": Destr,
    "Swestr": Swestr,
    "Kofr": Kofr,
    "cloned Corra": _cloned_corra,
}


@pytest.mark.parametrize("key", [k for k in _REF if k != "today"])
def test_start_date(key: str) -> None:
    tenor = Period(6, TimeUnit.Months)
    by_default, asked = _REF[key]
    index = _INDEXES[key]()
    assert MakeOIS(tenor, index, 0.01).build().start_date().serial_number() == by_default
    swap = MakeOIS(tenor, index, 0.01).with_settlement_days(1).build()
    assert swap.start_date().serial_number() == asked
