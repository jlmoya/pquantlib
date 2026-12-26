"""DiscountingMtMCrossCurrencyBasisSwapEngine — prices a swap that resets a notional at the FX rate.

# C++ parity: ql/experimental/fx/discountingmtmcrosscurrencybasisswapengine.{hpp,cpp} (v1.44.1).

Each leg is discounted on the curve of its currency and converted to the domestic one at the FX spot. The engine prices
copies of the flows of the resettable leg, which get their FX rates from a
:class:`~pquantlib.experimental.fx.fx_reset_cash_flows.DiscountingFxResetPricer` on the same market data; those of the
swap are left as they are.

The curves and the FX quote are given directly; ``None`` is an empty handle, or a date that was not given.
"""

from __future__ import annotations

from collections.abc import Sequence

from pquantlib import qassert
from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.cash_flows import CashFlows
from pquantlib.currencies.currency import Currency
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.fx.fx_reset_cash_flows import (
    DiscountingFxResetPricer,
    FxResetConvention,
    FxResetCoupon,
    FxResetNotionalExchange,
    FxResetPricer,
    set_fx_reset_pricer,
)
from pquantlib.experimental.fx.mtm_cross_currency_basis_swap import MtMCrossCurrencyBasisSwapEngine
from pquantlib.instruments.swap import leg_maturity_date, leg_start_date
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import observe
from pquantlib.quotes.quote import Quote
from pquantlib.termstructures.protocols import YieldTermStructureProtocol
from pquantlib.termstructures.relinkable_yield_term_structure import linked
from pquantlib.time.date import Date
from pquantlib.utilities.data_formatters import ordinal


def _copy_with_fx_reset_pricer(leg: Sequence[CashFlow], pricer: FxResetPricer) -> list[CashFlow]:
    result: list[CashFlow] = []
    for cf in leg:
        if isinstance(cf, FxResetCoupon):
            result.append(FxResetCoupon(cf.underlying(), cf.constant_leg_notional(), cf.fx_reset()))
        elif isinstance(cf, FxResetNotionalExchange):
            result.append(
                FxResetNotionalExchange(
                    cf.date(), cf.constant_leg_notional(), cf.previous_reset(), cf.current_reset()
                )
            )
        else:
            result.append(cf)
    set_fx_reset_pricer(result, pricer)
    return result


def _checked(date: Date | None, reference_date: Date, name: str) -> Date:
    """The date, or the reference date if there is none."""
    if date is None or date == Date():
        return reference_date
    qassert.require(
        date >= reference_date,
        f"{name} ({date}) cannot be before discount curve reference date ({reference_date})",
    )
    return date


class DiscountingMtMCrossCurrencyBasisSwapEngine(MtMCrossCurrencyBasisSwapEngine):
    """Discounting engine for mark-to-market cross-currency basis swaps."""

    def __init__(
        self,
        domestic_ccy: Currency,
        domestic_ccy_discount_curve: YieldTermStructureProtocol | None,
        foreign_ccy: Currency,
        foreign_ccy_discount_curve: YieldTermStructureProtocol | None,
        spot_fx: Quote | None,
        include_settlement_date_flows: bool | None = None,
        settlement_date: Date | None = None,
        npv_date: Date | None = None,
        spot_fx_settle_date: Date | None = None,
    ) -> None:
        """The NPV is in ``domestic_ccy``, and ``spot_fx`` in units of it per unit of ``foreign_ccy``.

        ``spot_fx_settle_date`` is when the spot settles. Without it, it follows from the evaluation date and the reset
        convention of the swap, or is the reference date of the curves if the swap has no fixing calendar. The other
        two dates are that reference date if they are not given.
        """
        super().__init__()
        self._domestic_ccy: Currency = domestic_ccy
        self._domestic_ccy_discount_curve: YieldTermStructureProtocol | None = domestic_ccy_discount_curve
        self._foreign_ccy: Currency = foreign_ccy
        self._foreign_ccy_discount_curve: YieldTermStructureProtocol | None = foreign_ccy_discount_curve
        self._spot_fx: Quote | None = spot_fx
        self._include_settlement_date_flows: bool | None = include_settlement_date_flows
        self._settlement_date: Date | None = settlement_date
        self._npv_date: Date | None = npv_date
        self._spot_fx_settle_date: Date | None = spot_fx_settle_date
        for subject in (domestic_ccy_discount_curve, foreign_ccy_discount_curve, spot_fx):
            observe(self, subject)

    def domestic_ccy_discount_curve(self) -> YieldTermStructureProtocol | None:
        return self._domestic_ccy_discount_curve

    def foreign_ccy_discount_curve(self) -> YieldTermStructureProtocol | None:
        return self._foreign_ccy_discount_curve

    def domestic_currency(self) -> Currency:
        return self._domestic_ccy

    def foreign_currency(self) -> Currency:
        return self._foreign_ccy

    def spot_fx(self) -> Quote | None:
        return self._spot_fx

    def calculate(self) -> None:  # noqa: PLR0915
        """# C++ parity: ``calculate`` (discountingmtmcrosscurrencybasisswapengine.cpp:69-218)."""
        args, results = self._arguments, self._results
        domestic_curve = linked(self._domestic_ccy_discount_curve)
        foreign_curve = linked(self._foreign_ccy_discount_curve)
        spot_fx = self._spot_fx
        if domestic_curve is None or foreign_curve is None:
            qassert.fail("Discounting term structure handle is empty.")
        if spot_fx is None:
            qassert.fail("FX spot quote handle is empty.")
        reference_date = domestic_curve.reference_date()
        qassert.require(
            reference_date == foreign_curve.reference_date(),
            "Term structures should have the same reference date.",
        )
        settings = ObservableSettings()

        settlement_date = _checked(self._settlement_date, reference_date, "Settlement date")
        valuation_date = _checked(self._npv_date, reference_date, "NPV date")
        fx_date = self._spot_fx_settle_date
        if (fx_date is None or fx_date == Date()) and not args.fx_reset_fixing_calendar.empty():
            convention = FxResetConvention(args.fx_reset_fixing_days, args.fx_reset_fixing_calendar)
            fx_date = convention.value_date(settings.evaluation_date_or_today())
        fx_date = _checked(fx_date, reference_date, "FX settlement date")

        domestic_fx_discount = domestic_curve.discount(fx_date)
        foreign_fx_discount = foreign_curve.discount(fx_date)
        qassert.require(
            foreign_fx_discount != 0.0,
            f"Discount factor for currency {self._foreign_ccy} at {fx_date} cannot be zero",
        )
        reference_date_fx = spot_fx.value() * domestic_fx_discount / foreign_fx_discount

        domestic_valuation_discount = domestic_curve.discount(valuation_date)
        foreign_valuation_discount = foreign_curve.discount(valuation_date)
        qassert.require(
            domestic_valuation_discount != 0.0,
            f"Discount factor for currency {self._domestic_ccy} at {valuation_date} cannot be zero",
        )
        valuation_date_fx = reference_date_fx * foreign_valuation_discount / domestic_valuation_discount

        include_flows = self._include_settlement_date_flows
        if include_flows is None:
            include_flows = settings.include_reference_date_events

        n = len(args.legs)
        results.error_estimate = None
        results.valuation_date = valuation_date
        results.npv_date_discount = domestic_valuation_discount
        results.leg_npv = [0.0] * n
        results.leg_bps = [0.0] * n
        start_discounts: list[float | None] = [0.0] * n
        end_discounts: list[float | None] = [0.0] * n
        results.start_discounts = start_discounts
        results.end_discounts = end_discounts
        results.in_ccy_leg_npv = [0.0] * n
        results.in_ccy_leg_bps = [0.0] * n
        results.npv_date_discounts = [0.0] * n
        results.fx_reset_rates = []
        results.fx_reset_notionals = []

        value = 0.0
        for i, leg in enumerate(args.legs):
            try:
                currency = args.currencies[i]
                is_domestic = currency == self._domestic_ccy
                qassert.require(
                    is_domestic or currency == self._foreign_ccy,
                    f"leg ccy ({currency}) must be domesticCcy ({self._domestic_ccy}) "
                    f"or foreignCcy ({self._foreign_ccy})",
                )
                curve, other_curve = (
                    (domestic_curve, foreign_curve) if is_domestic else (foreign_curve, domestic_curve)
                )
                results.npv_date_discounts[i] = curve.discount(valuation_date)

                pricing_leg = leg
                if i == args.resetting_leg_index:
                    assert args.constant_leg_index is not None
                    pricer = DiscountingFxResetPricer(
                        args.currencies[args.constant_leg_index],
                        currency,
                        other_curve,
                        curve,
                        spot_fx,
                        is_domestic,
                        fx_date,
                    )
                    pricing_leg = _copy_with_fx_reset_pricer(leg, pricer)
                    for cf in pricing_leg:
                        if isinstance(cf, FxResetCoupon) and not cf.has_occurred(settlement_date, include_flows):
                            rate = pricer.fx_rate(cf.fx_reset())
                            results.fx_reset_rates.append(rate)
                            results.fx_reset_notionals.append(cf.constant_leg_notional() * rate)

                npv, bps = CashFlows.npvbps(pricing_leg, curve, include_flows, settlement_date, valuation_date)
                results.in_ccy_leg_npv[i] = npv * args.payer[i]
                results.in_ccy_leg_bps[i] = bps * args.payer[i]
                to_domestic = 1.0 if is_domestic else valuation_date_fx
                results.leg_npv[i] = results.in_ccy_leg_npv[i] * to_domestic
                results.leg_bps[i] = results.in_ccy_leg_bps[i] * to_domestic

                start_date, maturity_date = leg_start_date(leg), leg_maturity_date(leg)
                start_discounts[i] = curve.discount(start_date) if start_date >= reference_date else None
                end_discounts[i] = curve.discount(maturity_date) if maturity_date >= reference_date else None
                value += results.leg_npv[i]
            except Exception as e:
                raise LibraryException(f"{ordinal(i + 1)} leg: {e}") from e
        results.value = value


__all__ = ["DiscountingMtMCrossCurrencyBasisSwapEngine"]
