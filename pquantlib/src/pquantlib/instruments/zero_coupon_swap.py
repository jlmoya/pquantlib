"""ZeroCouponSwap — single-payment-at-maturity fixed-vs-float swap.

# C++ parity: ql/instruments/zerocouponswap.{hpp,cpp} (v1.42.1).

The contract pays a *single* fixed cashflow ``N^FIX = N * [(1+R)^T - 1]``
and a *single* floating cashflow that equals
``N * [prod_k (1 + tau_k * L_k) - 1]`` where ``L_k`` are IBOR fixings
across the accrual sub-periods.
"""

from __future__ import annotations

from pquantlib import qassert
from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.fixed_rate_coupon import FixedRateCoupon
from pquantlib.cashflows.multiple_resets_coupon import CompoundingMultipleResetsPricer, MultipleResetsCoupon
from pquantlib.cashflows.simple_cash_flow import SimpleCashFlow
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.instruments.swap import Swap, SwapType
from pquantlib.interest_rate import InterestRate
from pquantlib.math.ieee import divide
from pquantlib.termstructures.protocols import IborIndexProtocol
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.schedule import MakeSchedule
from pquantlib.time.time_unit import TimeUnit


def _compounded_sub_periodic_coupon(
    payment_date: Date, start_date: Date, maturity_date: Date, nominal: float, index: IborIndexProtocol
) -> MultipleResetsCoupon:
    """# C++ parity: ``compoundedSubPeriodicCoupon`` (zerocouponswap.cpp:30-48)."""
    schedule = (
        MakeSchedule()
        .from_date(start_date)
        .to(maturity_date)
        .with_tenor(index.tenor())
        .with_calendar(index.fixing_calendar())
        .with_convention(index.business_day_convention())
        .backwards()
        .with_end_of_month(index.end_of_month())
        .build()
    )
    coupon = MultipleResetsCoupon(payment_date, nominal, schedule, index.fixing_days(), index)
    coupon.set_pricer(CompoundingMultipleResetsPricer())
    return coupon


class ZeroCouponSwap(Swap):
    """Zero-coupon swap: single fixed cashflow vs single compounded-IBOR cashflow.

    # C++ parity: ``ZeroCouponSwap`` (zerocouponswap.{hpp,cpp}).
    """

    def __init__(
        self,
        swap_type: SwapType,
        base_nominal: float,
        start_date: Date,
        maturity_date: Date,
        fixed_payment_or_rate: float,
        ibor_index: IborIndexProtocol,
        payment_calendar: Calendar,
        payment_convention: BusinessDayConvention = BusinessDayConvention.Following,
        payment_delay: int = 0,
        fixed_day_counter: DayCounter | None = None,
    ) -> None:
        """Construct from either a known fixed payment amount or a fixed rate.

        If ``fixed_day_counter`` is provided, ``fixed_payment_or_rate`` is
        interpreted as a *rate* (the C++ ctor with explicit rate +
        day-counter). Otherwise it's interpreted as a known fixed *amount*
        (the C++ ctor with ``fixedPayment``).
        """
        super().__init__(n_legs=2)
        qassert.require(base_nominal >= 0.0, "base nominal cannot be negative")
        qassert.require(
            start_date < maturity_date,
            f"start date ({start_date}) later than or equal to maturity date ({maturity_date})",
        )

        self._swap_type: SwapType = swap_type
        self._base_nominal: float = base_nominal
        self._ibor_index: IborIndexProtocol = ibor_index
        self._start_date: Date = start_date
        self._maturity_date: Date = maturity_date
        self._payment_date: Date = payment_calendar.advance(
            maturity_date, payment_delay, TimeUnit.Days, payment_convention, False
        )

        floating_cf = _compounded_sub_periodic_coupon(
            self._payment_date, start_date, maturity_date, base_nominal, ibor_index
        )
        self._legs[1] = [floating_cf]
        floating_cf.register_with(self)

        # Fixed leg: either a SimpleCashFlow (known amount) or a single
        # FixedRateCoupon (rate + day-counter).
        fixed_cf: CashFlow
        if fixed_day_counter is None:
            fixed_cf = SimpleCashFlow(fixed_payment_or_rate, self._payment_date)
        else:
            rate = InterestRate(
                fixed_payment_or_rate,
                fixed_day_counter,
                Compounding.Compounded,
                Frequency.Annual,
            )
            fixed_cf = FixedRateCoupon(
                self._payment_date,
                base_nominal,
                rate,
                start_date,
                maturity_date,
            )
        self._legs[0] = [fixed_cf]
        fixed_cf.register_with(self)

        # Payer sign: C++ Payer means "pay fixed". For ZeroCouponSwap the
        # ctor docs say "payer/receiver refers to the fixed leg" — so
        # Payer => fixed paid (sign -1), float received (+1).
        if swap_type == SwapType.Payer:
            self._payer[0] = -1.0
            self._payer[1] = +1.0
        elif swap_type == SwapType.Receiver:
            self._payer[0] = +1.0
            self._payer[1] = -1.0
        else:
            qassert.fail("unknown zero coupon swap type")

    # --- inspectors ---------------------------------------------------------

    def swap_type(self) -> SwapType:
        return self._swap_type

    def base_nominal(self) -> float:
        return self._base_nominal

    def start_date(self) -> Date:
        return self._start_date

    def maturity_date(self) -> Date:
        return self._maturity_date

    def ibor_index(self) -> IborIndexProtocol:
        return self._ibor_index

    def fixed_leg(self):  # type: ignore[no-untyped-def]
        return self._legs[0]

    def floating_leg(self):  # type: ignore[no-untyped-def]
        return self._legs[1]

    def fixed_payment(self) -> float:
        return self._legs[0][0].amount()

    # --- results ----------------------------------------------------------

    def fixed_leg_npv(self) -> float:
        return self.leg_npv(0)

    def floating_leg_npv(self) -> float:
        return self.leg_npv(1)

    def fair_fixed_payment(self) -> float:
        """Fair fixed payment so that NPV is zero.

        # C++ parity: ``ZeroCouponSwap::fairFixedPayment`` (zerocouponswap.cpp:145-154).
        """
        scaling = -1.0 if self.payer(1) else 1.0
        return divide(self.floating_leg_npv(), self.end_discounts(0) * scaling)

    def fair_fixed_rate(self, day_counter: DayCounter) -> float:
        """Implied compounded annual rate that makes the swap fair.

        # C++ parity: ``ZeroCouponSwap::fairFixedRate`` (zerocouponswap.cpp:156-165).
        """
        compound = self.fair_fixed_payment() / self._base_nominal + 1.0
        ir = InterestRate.implied_rate_dates(
            compound,
            day_counter,
            Compounding.Compounded,
            Frequency.Annual,
            self._start_date,
            self._maturity_date,
        )
        return ir.rate()


__all__ = ["ZeroCouponSwap"]
