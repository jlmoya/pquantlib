"""Forecast an 82-day Euribor coupon using the nearest tenor or interpolation."""

from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer
from pquantlib.cashflows.stub_ibor_coupon import StubIborCoupon, StubIndexSelection
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.patterns.observable_settings import ObservableSettings, SavedSettings
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


def compute() -> tuple[tuple[float, float], tuple[float, float]]:
    with SavedSettings():
        today = Date.from_ymd(16, Month.September, 2015)
        ObservableSettings().evaluation_date = today
        start = Date.from_ymd(30, Month.October, 2015)
        end = Date.from_ymd(20, Month.January, 2016)
        # Separate illustrative forecast curves for the two deposit tenors.
        indexes = [
            Euribor(Period(months, TimeUnit.Months), FlatForward.from_rate(today, rate, Actual365Fixed()))
            for months, rate in ((2, 0.015), (3, 0.020))
        ]

        def price(rule: StubIndexSelection.Convention) -> tuple[float, float]:
            selection = StubIndexSelection(rule, indexes)
            coupon = StubIborCoupon(end, 100.0, start, end, 2, selection, gearing=1.5, spread=0.001)
            coupon.set_pricer(BlackIborCouponPricer(use_indexed_coupons=True))
            return coupon.index_fixing(), coupon.amount()

        return price(StubIndexSelection.Convention.ClosestIndex), price(StubIndexSelection.Convention.Interpolated)


def run() -> None:
    print("30 Oct 2015 to 20 Jan 2016. Pay 1.5 times Euribor plus 10 bp on EUR 100.")
    print("Tenor selection        Fixing    Payment (EUR)")
    closest, interpolated = compute()
    for label, (fixing, amount) in (("Closest (3M)", closest), ("Blend (2M and 3M)", interpolated)):
        print(f"{label:18} {fixing:10.6%} {amount:16.6f}")


if __name__ == "__main__":
    run()
