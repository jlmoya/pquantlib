"""MtMCrossCurrencyBasisSwap — float/float cross-currency swap that resets one notional at the FX rate.

# C++ parity: ql/experimental/fx/mtmcrosscurrencybasisswap.{hpp,cpp} (v1.44.1).

One leg is in the FX base currency, the other in the FX quote currency. The *resettable* one has, in each period, the
notional of the other converted at an FX rate that is observed before the period; the other, the *constant* leg,
exchanges its notional at inception and at maturity. The resettable leg consists of
:class:`~pquantlib.experimental.fx.fx_reset_cash_flows.FxResetCoupon` and
:class:`~pquantlib.experimental.fx.fx_reset_cash_flows.FxResetNotionalExchange`: the first notional at inception, the
difference at every start of a period and the last notional at maturity.

An engine such as
:class:`~pquantlib.experimental.fx.discounting_mtm_cross_currency_basis_swap_engine.DiscountingMtMCrossCurrencyBasisSwapEngine`
prices copies of these flows. Those of the swap itself have amounts only after
:func:`~pquantlib.experimental.fx.fx_reset_cash_flows.set_fx_reset_pricer`. For a rate that was fixed before the
evaluation date the exchange rate of the fixing date must be in the ``ExchangeRateManager``.
"""

from __future__ import annotations

from enum import IntEnum

from pquantlib import qassert
from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.cashflows.ibor_coupon import IborLeg
from pquantlib.cashflows.overnight_indexed_coupon import OvernightLeg
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.cashflows.stub_ibor_coupon import StubIndexSelection
from pquantlib.currencies.currency import Currency
from pquantlib.experimental.fx.fx_reset_cash_flows import (
    FxReset,
    FxResetConvention,
    FxResetCoupon,
    FxResetNotionalExchange,
)
from pquantlib.indexes.overnight_index import OvernightIndex
from pquantlib.instruments.cross_currency_swap import (
    CrossCurrencySwap,
    CrossCurrencySwapArguments,
    CrossCurrencySwapResults,
)
from pquantlib.instruments.swap import Leg, leg_maturity_date, leg_start_date
from pquantlib.patterns.observer import observe
from pquantlib.pricingengines.generic_engine import GenericEngine
from pquantlib.pricingengines.pricing_engine import PricingEngineArguments, PricingEngineResults
from pquantlib.termstructures.protocols import IborIndexProtocol
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar, EmptyCalendar
from pquantlib.time.schedule import Schedule


class MtMCrossCurrencyBasisSwapArguments(CrossCurrencySwapArguments):
    """# C++ parity: ``MtMCrossCurrencyBasisSwap::arguments``."""

    def __init__(self) -> None:
        super().__init__()
        self.resetting_leg_index: int | None = None
        self.constant_leg_index: int | None = None
        self.fx_reset_fixing_days: int = 0
        self.fx_reset_fixing_calendar: Calendar = EmptyCalendar()
        self.fx_base_spread: float | None = None
        self.fx_quote_spread: float | None = None

    def validate(self) -> None:
        super().validate()
        resetting, constant = self.resetting_leg_index, self.constant_leg_index
        if resetting is None:
            qassert.fail("Resetting leg index cannot be null")
        if constant is None:
            qassert.fail("Constant leg index cannot be null")
        qassert.require(resetting < len(self.legs), f"Resetting leg index ({resetting}) out of range")
        qassert.require(constant < len(self.legs), f"Constant leg index ({constant}) out of range")
        qassert.require(resetting != constant, "Resetting leg and constant leg must be different")
        qassert.require(self.fx_base_spread is not None, "FX-base spread cannot be null")
        qassert.require(self.fx_quote_spread is not None, "FX-quote spread cannot be null")


class MtMCrossCurrencyBasisSwapResults(CrossCurrencySwapResults):
    """# C++ parity: ``MtMCrossCurrencyBasisSwap::results``."""

    def __init__(self) -> None:
        super().__init__()
        self.fair_fx_base_spread: float | None = None
        self.fair_fx_quote_spread: float | None = None
        self.fx_reset_rates: list[float] = []
        self.fx_reset_notionals: list[float] = []

    def reset(self) -> None:
        super().reset()
        self.fair_fx_base_spread = None
        self.fair_fx_quote_spread = None
        self.fx_reset_rates = []
        self.fx_reset_notionals = []


class MtMCrossCurrencyBasisSwapEngine(
    GenericEngine[MtMCrossCurrencyBasisSwapArguments, MtMCrossCurrencyBasisSwapResults]
):
    """# C++ parity: ``MtMCrossCurrencyBasisSwap::engine``."""

    def __init__(self) -> None:
        super().__init__(MtMCrossCurrencyBasisSwapArguments(), MtMCrossCurrencyBasisSwapResults())


class MtMCrossCurrencyBasisSwap(CrossCurrencySwap):
    """Mark-to-market cross-currency basis swap. The first leg is the one in the FX base currency."""

    class Type(IntEnum):
        PayFxBaseCurrency = 0
        ReceiveFxBaseCurrency = 1

    def __init__(
        self,
        type_: Type,
        fx_base_nominal: float | None,
        fx_base_currency: Currency,
        fx_base_schedule: Schedule,
        fx_base_index: IborIndexProtocol,
        fx_base_spread: float,
        fx_base_gearing: float,
        fx_quote_nominal: float | None,
        fx_quote_currency: Currency,
        fx_quote_schedule: Schedule,
        fx_quote_index: IborIndexProtocol,
        fx_quote_spread: float,
        fx_quote_gearing: float,
        is_fx_base_currency_leg_resettable: bool,
        fx_reset_fixing_days: int = 0,
        fx_reset_fixing_calendar: Calendar | None = None,
        fx_base_payment_lag: int = 0,
        fx_quote_payment_lag: int = 0,
        fx_base_payment_convention: BusinessDayConvention = BusinessDayConvention.Following,
        fx_quote_payment_convention: BusinessDayConvention = BusinessDayConvention.Following,
        fx_base_compound_spread: bool = False,
        fx_base_lookback_days: int | None = None,
        fx_base_observation_shift: bool = False,
        fx_base_lockout_days: int = 0,
        fx_base_averaging_method: RateAveraging = RateAveraging.Compound,
        fx_quote_compound_spread: bool = False,
        fx_quote_lookback_days: int | None = None,
        fx_quote_observation_shift: bool = False,
        fx_quote_lockout_days: int = 0,
        fx_quote_averaging_method: RateAveraging = RateAveraging.Compound,
        telescopic_value_dates: bool = False,
        use_indexed_coupons: bool | None = None,
        fx_base_stub_index_selection: StubIndexSelection | None = None,
        fx_quote_stub_index_selection: StubIndexSelection | None = None,
    ) -> None:
        """The arguments of the C++ constructor, in its order.

        ``None`` stands for ``Null``, ``std::nullopt``, ``Calendar()`` and an empty stub selection. The nominal of the
        resettable leg has no effect. The payment lags concern the coupons only; the notional is exchanged on the
        effective and maturity dates, adjusted by the payment convention of the leg, and on the value dates of the
        resets. Fixing days without a calendar use that of the schedule of the resettable leg.
        """
        super().__init__(2)
        self._type: MtMCrossCurrencyBasisSwap.Type = type_
        self._fx_base_nominal: float | None = fx_base_nominal
        self._fx_base_currency: Currency = fx_base_currency
        self._fx_base_schedule: Schedule = fx_base_schedule
        self._fx_base_index: IborIndexProtocol = fx_base_index
        self._fx_base_spread: float = fx_base_spread
        self._fx_base_gearing: float = fx_base_gearing
        self._fx_base_stub_index_selection: StubIndexSelection = (
            fx_base_stub_index_selection or StubIndexSelection()
        )
        self._fx_quote_nominal: float | None = fx_quote_nominal
        self._fx_quote_currency: Currency = fx_quote_currency
        self._fx_quote_schedule: Schedule = fx_quote_schedule
        self._fx_quote_index: IborIndexProtocol = fx_quote_index
        self._fx_quote_spread: float = fx_quote_spread
        self._fx_quote_gearing: float = fx_quote_gearing
        self._fx_quote_stub_index_selection: StubIndexSelection = (
            fx_quote_stub_index_selection or StubIndexSelection()
        )
        self._is_fx_base_currency_leg_resettable: bool = is_fx_base_currency_leg_resettable
        no_calendar = fx_reset_fixing_calendar is None or fx_reset_fixing_calendar.empty()
        if fx_reset_fixing_days != 0 and no_calendar:
            schedule = fx_base_schedule if is_fx_base_currency_leg_resettable else fx_quote_schedule
            fx_reset_fixing_calendar = schedule.calendar
        self._fx_reset_convention: FxResetConvention = FxResetConvention(
            fx_reset_fixing_days, fx_reset_fixing_calendar
        )
        self._fx_base_payment_convention: BusinessDayConvention = fx_base_payment_convention
        self._fx_quote_payment_convention: BusinessDayConvention = fx_quote_payment_convention
        self._telescopic_value_dates: bool = telescopic_value_dates
        self._use_indexed_coupons: bool | None = use_indexed_coupons

        self._fair_fx_base_spread: float | None = None
        self._fair_fx_quote_spread: float | None = None
        self._fx_reset_rates: list[float] = []
        self._fx_reset_notionals: list[float] = []

        observe(self, fx_base_index)
        observe(self, fx_quote_index)

        self._legs[0] = self._build_leg(
            fx_base_schedule,
            fx_base_index,
            fx_base_nominal,
            fx_base_spread,
            fx_base_gearing,
            fx_base_payment_lag,
            fx_base_payment_convention,
            fx_base_compound_spread,
            fx_base_lookback_days,
            fx_base_observation_shift,
            fx_base_lockout_days,
            fx_base_averaging_method,
            self._fx_base_stub_index_selection,
        )
        self._payer[0] = -1.0 if self.pays_fx_base_currency() else 1.0
        self._currencies[0] = fx_base_currency
        self._legs[1] = self._build_leg(
            fx_quote_schedule,
            fx_quote_index,
            fx_quote_nominal,
            fx_quote_spread,
            fx_quote_gearing,
            fx_quote_payment_lag,
            fx_quote_payment_convention,
            fx_quote_compound_spread,
            fx_quote_lookback_days,
            fx_quote_observation_shift,
            fx_quote_lockout_days,
            fx_quote_averaging_method,
            self._fx_quote_stub_index_selection,
        )
        self._payer[1] = -self._payer[0]
        self._currencies[1] = fx_quote_currency
        self._add_exchanges()
        for leg in self._legs:
            for cf in leg:
                cf.register_with(self)

    # --- construction ------------------------------------------------------

    def _build_leg(
        self,
        schedule: Schedule,
        index: IborIndexProtocol,
        nominal: float | None,
        spread: float,
        gearing: float,
        payment_lag: int,
        payment_convention: BusinessDayConvention,
        compound_spread: bool,
        lookback_days: int | None,
        observation_shift: bool,
        lockout_days: int,
        averaging_method: RateAveraging,
        stub_index_selection: StubIndexSelection,
    ) -> Leg:
        """The coupons of one leg, without exchanges."""
        # the coupons of the resettable leg are rescaled, so any nominal will do there
        notional = 1.0 if nominal is None else nominal
        if isinstance(index, OvernightIndex):
            return (
                OvernightLeg(schedule, index)
                .with_notionals(notional)
                .with_spreads(spread)
                .with_gearings(gearing)
                .with_payment_adjustment(payment_convention)
                .with_payment_calendar(schedule.calendar)
                .with_payment_lag(payment_lag)
                .compounding_spread_daily(compound_spread)
                .with_lookback_days(lookback_days)
                .with_observation_shift(observation_shift)
                .with_lockout_days(lockout_days)
                .with_averaging_method(averaging_method)
                .with_telescopic_value_dates(self._telescopic_value_dates)
                .build()
            )
        return (
            IborLeg(schedule, index)
            .with_notionals(notional)
            .with_spreads(spread)
            .with_gearings(gearing)
            .with_payment_adjustment(payment_convention)
            .with_payment_calendar(schedule.calendar)
            .with_payment_lag(payment_lag)
            .with_indexed_coupons(self._use_indexed_coupons)
            .with_stub_index_selection(stub_index_selection)
            .build()
        )

    def _add_exchanges(self) -> None:
        """Make one leg reset, and give the other its two exchanges.

        # C++ parity: ``MtMCrossCurrencyBasisSwap::initialize`` (mtmcrosscurrencybasisswap.cpp:138-200).
        """
        earliest_date = min(leg_start_date(leg) for leg in self._legs)
        maturity_date = max(leg_maturity_date(leg) for leg in self._legs)
        resetting, constant = self.resetting_leg_index(), self.constant_leg_index()
        schedules = (self._fx_base_schedule, self._fx_quote_schedule)
        conventions = (self._fx_base_payment_convention, self._fx_quote_payment_convention)
        notional = self.constant_leg_notional()
        qassert.require(notional != 0.0, "Constant leg notional cannot be zero")

        calendar = schedules[resetting].calendar
        leg: Leg = []
        previous: FxReset | None = None
        for coupon in self._legs[resetting]:
            if not isinstance(coupon, FloatingRateCoupon):
                qassert.fail("unexpected non-coupon cash flow on the resettable leg")
            reset = self._fx_reset_convention.reset(coupon.accrual_start_date())
            exchange_date = (
                calendar.adjust(earliest_date, conventions[resetting]) if previous is None else reset.value_date
            )
            leg.append(FxResetNotionalExchange(exchange_date, notional, previous, reset))
            leg.append(FxResetCoupon(coupon, notional, reset))
            previous = reset
        final_date = calendar.adjust(maturity_date, conventions[resetting])
        leg.append(FxResetNotionalExchange(final_date, notional, previous, None))
        self.sort_leg_by_date(leg)
        self._legs[resetting] = leg

        self.add_notional_exchanges_to_leg(
            self._legs[constant],
            schedules[constant].calendar,
            earliest_date,
            maturity_date,
            conventions[constant],
            notional,
        )

    # --- Instrument interface ----------------------------------------------

    def setup_arguments(self, args: PricingEngineArguments) -> None:
        super().setup_arguments(args)
        if not isinstance(args, MtMCrossCurrencyBasisSwapArguments):
            qassert.fail("wrong argument type")
        args.resetting_leg_index = self.resetting_leg_index()
        args.constant_leg_index = self.constant_leg_index()
        args.fx_reset_fixing_days = self._fx_reset_convention.fixing_days()
        args.fx_reset_fixing_calendar = self._fx_reset_convention.fixing_calendar()
        args.fx_base_spread = self._fx_base_spread
        args.fx_quote_spread = self._fx_quote_spread

    def fetch_results(self, results: PricingEngineResults) -> None:
        """# C++ parity: ``MtMCrossCurrencyBasisSwap::fetchResults`` (mtmcrosscurrencybasisswap.cpp:218-250)."""
        super().fetch_results(results)
        if isinstance(results, MtMCrossCurrencyBasisSwapResults):
            self._fair_fx_base_spread = results.fair_fx_base_spread
            self._fair_fx_quote_spread = results.fair_fx_quote_spread
            self._fx_reset_rates = list(results.fx_reset_rates)
            self._fx_reset_notionals = list(results.fx_reset_notionals)
        else:
            self._fair_fx_base_spread = None
            self._fair_fx_quote_spread = None
            self._fx_reset_rates = []
            self._fx_reset_notionals = []
        if self._fair_fx_base_spread is None:
            qassert.require(self._leg_bps[0] != 0.0, "cannot calculate fair FX-base spread: null leg BPS")
            self._fair_fx_base_spread = self._fair_value(self._fx_base_spread, 0)
        if self._fair_fx_quote_spread is None:
            qassert.require(self._leg_bps[1] != 0.0, "cannot calculate fair FX-quote spread: null leg BPS")
            self._fair_fx_quote_spread = self._fair_value(self._fx_quote_spread, 1)

    def setup_expired(self) -> None:
        super().setup_expired()
        self._fair_fx_base_spread = None
        self._fair_fx_quote_spread = None
        self._fx_reset_rates = []
        self._fx_reset_notionals = []

    # --- inspectors --------------------------------------------------------

    def type(self) -> Type:
        return self._type

    def pays_fx_base_currency(self) -> bool:
        return self._type == MtMCrossCurrencyBasisSwap.Type.PayFxBaseCurrency

    def fx_base_nominal(self) -> float | None:
        return self._fx_base_nominal

    def fx_base_currency(self) -> Currency:
        return self._fx_base_currency

    def fx_base_schedule(self) -> Schedule:
        return self._fx_base_schedule

    def fx_base_index(self) -> IborIndexProtocol:
        return self._fx_base_index

    def fx_base_spread(self) -> float:
        return self._fx_base_spread

    def fx_base_gearing(self) -> float:
        return self._fx_base_gearing

    def fx_base_stub_index_selection(self) -> StubIndexSelection:
        return self._fx_base_stub_index_selection

    def fx_quote_stub_index_selection(self) -> StubIndexSelection:
        return self._fx_quote_stub_index_selection

    def fx_quote_nominal(self) -> float | None:
        return self._fx_quote_nominal

    def fx_quote_currency(self) -> Currency:
        return self._fx_quote_currency

    def fx_quote_schedule(self) -> Schedule:
        return self._fx_quote_schedule

    def fx_quote_index(self) -> IborIndexProtocol:
        return self._fx_quote_index

    def fx_quote_spread(self) -> float:
        return self._fx_quote_spread

    def fx_quote_gearing(self) -> float:
        return self._fx_quote_gearing

    def pay_nominal(self) -> float | None:
        return self._fx_base_nominal if self.pays_fx_base_currency() else self._fx_quote_nominal

    def pay_currency(self) -> Currency:
        return self._fx_base_currency if self.pays_fx_base_currency() else self._fx_quote_currency

    def pay_schedule(self) -> Schedule:
        return self._fx_base_schedule if self.pays_fx_base_currency() else self._fx_quote_schedule

    def pay_index(self) -> IborIndexProtocol:
        return self._fx_base_index if self.pays_fx_base_currency() else self._fx_quote_index

    def pay_spread(self) -> float:
        return self._fx_base_spread if self.pays_fx_base_currency() else self._fx_quote_spread

    def pay_gearing(self) -> float:
        return self._fx_base_gearing if self.pays_fx_base_currency() else self._fx_quote_gearing

    def rec_nominal(self) -> float | None:
        return self._fx_quote_nominal if self.pays_fx_base_currency() else self._fx_base_nominal

    def rec_currency(self) -> Currency:
        return self._fx_quote_currency if self.pays_fx_base_currency() else self._fx_base_currency

    def rec_schedule(self) -> Schedule:
        return self._fx_quote_schedule if self.pays_fx_base_currency() else self._fx_base_schedule

    def rec_index(self) -> IborIndexProtocol:
        return self._fx_quote_index if self.pays_fx_base_currency() else self._fx_base_index

    def rec_spread(self) -> float:
        return self._fx_quote_spread if self.pays_fx_base_currency() else self._fx_base_spread

    def rec_gearing(self) -> float:
        return self._fx_quote_gearing if self.pays_fx_base_currency() else self._fx_base_gearing

    def is_fx_base_currency_leg_resettable(self) -> bool:
        return self._is_fx_base_currency_leg_resettable

    def resetting_leg_index(self) -> int:
        return 0 if self._is_fx_base_currency_leg_resettable else 1

    def constant_leg_index(self) -> int:
        return 1 if self._is_fx_base_currency_leg_resettable else 0

    def resetting_leg(self) -> Leg:
        return self._legs[self.resetting_leg_index()]

    def constant_leg(self) -> Leg:
        return self._legs[self.constant_leg_index()]

    def constant_leg_notional(self) -> float:
        """The notional of the constant leg, in its own currency."""
        notional = self._fx_quote_nominal if self._is_fx_base_currency_leg_resettable else self._fx_base_nominal
        if notional is None:
            qassert.fail("Constant leg notional cannot be null")
        return notional

    def fx_reset_fixing_days(self) -> int:
        return self._fx_reset_convention.fixing_days()

    def fx_reset_fixing_calendar(self) -> Calendar:
        return self._fx_reset_convention.fixing_calendar()

    def fx_base_payment_convention(self) -> BusinessDayConvention:
        return self._fx_base_payment_convention

    def fx_quote_payment_convention(self) -> BusinessDayConvention:
        return self._fx_quote_payment_convention

    # --- results -----------------------------------------------------------

    def fx_reset_rates(self) -> list[float]:
        """The FX rates of the coupons of the resettable leg that have not been paid, in their order."""
        self.calculate()
        return self._fx_reset_rates

    def fx_reset_notionals(self) -> list[float]:
        """The notionals of the same coupons, in the currency of the resettable leg."""
        self.calculate()
        return self._fx_reset_notionals

    def fair_fx_base_spread(self) -> float:
        self.calculate()
        if self._fair_fx_base_spread is None:
            qassert.fail("Fair FX-base spread is not available")
        return self._fair_fx_base_spread

    def fair_fx_quote_spread(self) -> float:
        self.calculate()
        if self._fair_fx_quote_spread is None:
            qassert.fail("Fair FX-quote spread is not available")
        return self._fair_fx_quote_spread

    def fair_pay_spread(self) -> float:
        return self.fair_fx_base_spread() if self.pays_fx_base_currency() else self.fair_fx_quote_spread()

    def fair_rec_spread(self) -> float:
        return self.fair_fx_quote_spread() if self.pays_fx_base_currency() else self.fair_fx_base_spread()


__all__ = [
    "MtMCrossCurrencyBasisSwap",
    "MtMCrossCurrencyBasisSwapArguments",
    "MtMCrossCurrencyBasisSwapEngine",
    "MtMCrossCurrencyBasisSwapResults",
]
