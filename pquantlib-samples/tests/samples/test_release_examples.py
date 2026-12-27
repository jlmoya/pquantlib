"""Results from C++ QuantLib 1.44.1 on identical inputs."""

import pytest

from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib_samples import joint_settlement, stepwise_yields, stub_coupons


def test_joint_settlement() -> None:
    for month, trade, expected in [(Month.June, 10, (12, 15, 15)), (Month.September, 14, (17, 16, 17))]:
        assert joint_settlement.compute(Date.from_ymd(trade, month, 2026)) == tuple(
            Date.from_ymd(day, month, 2026) for day in expected
        )


def test_stepwise_yields() -> None:
    assert stepwise_yields.compute(Compounding.SimpleThenCompounded) == pytest.approx(
        (100.56396892089494, 1.209841529362613, 2.0071606787826597), rel=1e-14
    )
    assert stepwise_yields.compute(Compounding.CompoundedThenSimple) == pytest.approx(
        (100.61831422301634, 1.1863287974228931, 2.4408892106749049), rel=1e-14
    )


def test_stub_coupons() -> None:
    # C++ stub_ibor_coupon_probe.cpp, coupons ending on serial date 42389.
    before = ObservableSettings().evaluation_date
    closest, interpolated = stub_coupons.compute()
    assert ObservableSettings().evaluation_date == before
    assert closest == pytest.approx((0.01977528920000799, 0.6984334921113842), abs=1e-14)
    assert interpolated == pytest.approx((0.018235387704059233, 0.6458201909998016), abs=1e-14)
