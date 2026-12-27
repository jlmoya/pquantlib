"""Reprice a short first coupon and a final payment under two composite yields."""

from pquantlib.cashflows.cash_flows import CashFlows
from pquantlib.cashflows.duration import Duration
from pquantlib.cashflows.simple_cash_flow import SimpleCashFlow
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.interest_rate import InterestRate
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month


def compute(rule: Compounding) -> tuple[float, float, float]:
    settlement = Date.from_ymd(15, Month.January, 2026)
    leg = [
        SimpleCashFlow(1.25, Date.from_ymd(15, Month.April, 2026)),
        SimpleCashFlow(105.00, Date.from_ymd(15, Month.April, 2027)),
    ]
    # CashFlows knows each interval's position. A single discount factor cannot tell which is last.
    rate = InterestRate(0.045, Actual365Fixed(), rule, Frequency.Semiannual)
    return (
        CashFlows.npv_yield(leg, rate, False, settlement, settlement),
        CashFlows.duration(leg, rate, Duration.Modified, False, settlement, settlement),
        CashFlows.convexity(leg, rate, False, settlement, settlement),
    )


def run() -> None:
    print("Yield 4.50%, Actual/365 Fixed. Pay 1.25 in three months and 105 a year later.")
    print("Simple interest on       PV per 100    Modified duration    Convexity")
    for interval, rule in (("First interval", Compounding.SimpleThenCompounded),
                           ("Final interval", Compounding.CompoundedThenSimple)):
        price, duration, convexity = compute(rule)
        print(f"{interval:22} {price:12.6f} {duration:20.6f} {convexity:12.6f}")


if __name__ == "__main__":
    run()
