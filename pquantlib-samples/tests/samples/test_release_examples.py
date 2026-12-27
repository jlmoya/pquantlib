"""Results from C++ QuantLib 1.44.1 on identical inputs."""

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
    price, duration, convexity = stepwise_yields.compute(Compounding.SimpleThenCompounded)
    assert abs(price - 100.56396892089494) < 1e-13
    assert abs(duration - 1.209841529362613) < 1e-14
    assert abs(convexity - 2.0071606787826597) < 1e-14
    price, duration, convexity = stepwise_yields.compute(Compounding.CompoundedThenSimple)
    assert abs(price - 100.61831422301634) < 1e-13
    assert abs(duration - 1.1863287974228931) < 1e-14
    assert abs(convexity - 2.4408892106749049) < 1e-14


def test_stub_coupons() -> None:
    # C++ stub_ibor_coupon_probe.cpp, coupons ending on serial date 42389.
    before = ObservableSettings().evaluation_date
    closest, interpolated = stub_coupons.compute()
    assert ObservableSettings().evaluation_date == before
    assert abs(closest[0] - 0.01977528920000799) < 1e-14
    assert abs(closest[1] - 0.6984334921113842) < 1e-14
    assert abs(interpolated[0] - 0.018235387704059233) < 1e-14
    assert abs(interpolated[1] - 0.6458201909998016) < 1e-14
