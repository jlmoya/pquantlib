"""CmsMarket — the CMS spreads that a market quotes, and those that a volatility gives.

# C++ parity: ql/termstructures/volatility/swaption/cmsmarket.{hpp,cpp} (v1.44.1).

For each swap length (row) and swap index (column) there is a CMS swap against an Ibor
leg. Its fair spread over the Ibor leg is quoted as a bid and an ask. The spot swaps are
split into forward swaps between the swap lengths, because pricing the CMS coupons is
what takes the time.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from pquantlib import qassert
from pquantlib.cashflows.cash_flows import CashFlows
from pquantlib.cashflows.cms_coupon_pricer import CmsCouponPricer, MeanRevertingPricer
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.indexes.swap_index import SwapIndex
from pquantlib.instruments.make_cms import MakeCms
from pquantlib.instruments.swap import Swap
from pquantlib.math import ieee
from pquantlib.math.array import Array
from pquantlib.math.ieee import divide
from pquantlib.math.matrix import Matrix
from pquantlib.patterns.lazy_object import LazyObject
from pquantlib.patterns.observer import observe
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.swaption.swaption_volatility_structure import (
    SwaptionVolatilityStructure,
)
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


class CmsMarket(LazyObject):
    """Set of CMS quotes.

    ``bid_ask_spreads`` has a row for each swap length, with the bid and the ask of the
    first swap index, then those of the second one, and so on.
    """

    def __init__(
        self,
        swap_lengths: Sequence[Period],
        swap_indexes: Sequence[SwapIndex],
        ibor_index: IborIndex,
        bid_ask_spreads: Sequence[Sequence[Quote]],
        pricers: Sequence[CmsCouponPricer],
        discounting_curve: YieldTermStructure,
    ) -> None:
        super().__init__()
        self._swap_lengths: list[Period] = list(swap_lengths)
        self._bid_ask_spreads: list[list[Quote]] = [list(row) for row in bid_ask_spreads]
        self._pricers: list[CmsCouponPricer] = list(pricers)
        self._discounting_curve: YieldTermStructure = discounting_curve
        rows, columns = len(self._swap_lengths), len(swap_indexes)
        spread_columns = len(self._bid_ask_spreads[0]) if self._bid_ask_spreads else 0
        qassert.require(
            2 * columns == spread_columns,
            f"2*nSwapIndexes_ ({2 * columns}) != bidAskSpreads columns() ({spread_columns})",
        )
        qassert.require(
            rows == len(self._bid_ask_spreads),
            f"nExercise_ ({rows}) != bidAskSpreads rows() ({len(self._bid_ask_spreads)})",
        )
        qassert.require(
            columns == len(self._pricers), f"nSwapIndexes_ ({columns}) != pricers ({len(self._pricers)})"
        )
        self._swap_tenors: list[Period] = [index.tenor() for index in swap_indexes]
        for pricer in self._pricers:
            observe(self, pricer)
        for row in self._bid_ask_spreads:
            for spread in row:
                observe(self, spread)

        self._spot_swaps: list[list[Swap]] = []
        self._forward_swaps: list[list[Swap]] = []
        start = Period(0, TimeUnit.Years)
        for length in self._swap_lengths:
            # only the Ibor leg of the spot swap is priced, never its CMS leg
            self._spot_swaps.append(
                [MakeCms(length, index, ibor_index, 0.0, Period()).build() for index in swap_indexes]
            )
            self._forward_swaps.append(
                [
                    MakeCms(length - start, index, ibor_index, 0.0, start)
                    .with_cms_coupon_pricer(pricer)
                    .with_discounting_term_structure(discounting_curve)
                    .build()
                    for index, pricer in zip(swap_indexes, self._pricers, strict=True)
                ]
            )
            start = length

        def zeros() -> Matrix:
            return np.zeros((rows, columns), dtype=np.float64)

        self._market_bids, self._market_asks, self._market_spreads = zeros(), zeros(), zeros()
        self._model_spreads, self._spread_errors = zeros(), zeros()
        self._market_spot_npvs, self._model_spot_npvs, self._spot_npv_errors = zeros(), zeros(), zeros()
        self._market_forward_npvs, self._model_forward_npvs, self._forward_npv_errors = zeros(), zeros(), zeros()
        self._perform_calculations()

    # --- LazyObject --------------------------------------------------------

    def _perform_calculations(self) -> None:
        curve = self._discounting_curve
        for j in range(len(self._swap_tenors)):
            market_before = model_before = 0.0
            for i in range(len(self._swap_lengths)):
                bid = self._bid_ask_spreads[i][2 * j].value()
                ask = self._bid_ask_spreads[i][2 * j + 1].value()
                spread = (bid + ask) / 2.0
                self._market_bids[i, j], self._market_asks[i, j], self._market_spreads[i, j] = bid, ask, spread

                float_leg = self._spot_swaps[i][j].leg(1)
                float_npv = CashFlows.npv_curve(float_leg, curve, False, curve.reference_date())
                float_bps = CashFlows.bps(float_leg, curve, False, curve.reference_date())

                # the spread makes the CMS leg worth as much as the Ibor leg
                market_spot = -(float_npv + float_bps * spread / 1e-4)
                market_forward = market_spot - market_before
                market_before = market_spot
                self._market_spot_npvs[i, j], self._market_forward_npvs[i, j] = market_spot, market_forward

                model_forward = self._forward_swaps[i][j].leg_npv(0)
                self._model_forward_npvs[i, j] = model_forward
                self._forward_npv_errors[i, j] = model_forward - market_forward
                model_spot = model_before + model_forward
                model_before = model_spot
                self._model_spot_npvs[i, j] = model_spot
                self._spot_npv_errors[i, j] = model_spot - market_spot

                model_spread = divide(-(float_npv + model_spot), float_bps) * 1e-4
                self._model_spreads[i, j] = model_spread
                self._spread_errors[i, j] = model_spread - spread

    def reprice(self, volatility: SwaptionVolatilityStructure, mean_reversion: float | None) -> None:
        """Price with another volatility and, unless it is ``None``, another mean reversion."""
        quote = None if mean_reversion is None else SimpleQuote(mean_reversion)
        for j, pricer in enumerate(self._pricers):
            pricer.set_swaption_volatility(volatility)
            if quote is not None:
                qassert.require(
                    isinstance(pricer, MeanRevertingPricer), f"mean reverting pricer required at index {j}"
                )
                assert isinstance(pricer, MeanRevertingPricer)
                pricer.set_mean_reversion(quote)
        self._perform_calculations()

    # --- inspectors --------------------------------------------------------

    def swap_tenors(self) -> list[Period]:
        """The tenors of the swap indexes."""
        return list(self._swap_tenors)

    def swap_lengths(self) -> list[Period]:
        return list(self._swap_lengths)

    def implied_cms_spreads(self) -> Matrix:
        """The spreads of the last calculation; asking for them does not start one."""
        return self._model_spreads.copy()

    def spread_errors(self) -> Matrix:
        """Implied less quoted spreads of the last calculation."""
        return self._spread_errors.copy()

    def browse(self) -> Matrix:
        """A row for each swap index and swap length, spreads in basis points.

        The columns are swap tenor, swap length; bid, ask, mid, implied spread, its error, how
        far it is outside of bid and ask; and then the market value, model value and error of
        the spot CMS leg and of the forward CMS leg.
        """
        self.calculate()
        rows: list[list[float]] = []
        for j, tenor in enumerate(self._swap_tenors):
            for i, length in enumerate(self._swap_lengths):
                bid, ask = float(self._market_bids[i, j]), float(self._market_asks[i, j])
                spread = float(self._model_spreads[i, j])
                outside = 0.0
                if spread > ask:
                    outside = (spread - ask) * 10000.0
                elif spread < bid:
                    outside = (bid - spread) * 10000.0
                rows.append(
                    [
                        tenor.length,
                        length.length,
                        bid * 10000.0,
                        ask * 10000.0,
                        self._market_spreads[i, j] * 10000.0,
                        spread * 10000.0,
                        self._spread_errors[i, j] * 10000.0,
                        outside,
                        self._market_spot_npvs[i, j],
                        self._model_spot_npvs[i, j],
                        self._spot_npv_errors[i, j],
                        self._market_forward_npvs[i, j],
                        self._model_forward_npvs[i, j],
                        self._forward_npv_errors[i, j],
                    ]
                )
        return np.array(rows, dtype=np.float64)

    # --- errors for a calibration, which always calculate again ------------

    def weighted_spread_error(self, weights: Matrix) -> float:
        self._perform_calculations()
        return self._weighted_mean(self._spread_errors, weights)

    def weighted_spot_npv_error(self, weights: Matrix) -> float:
        self._perform_calculations()
        return self._weighted_mean(self._spot_npv_errors, weights)

    def weighted_fwd_npv_error(self, weights: Matrix) -> float:
        self._perform_calculations()
        return self._weighted_mean(self._forward_npv_errors, weights)

    def weighted_spread_errors(self, weights: Matrix) -> Array:
        self._perform_calculations()
        return self._weighted(self._spread_errors, weights)

    def weighted_spot_npv_errors(self, weights: Matrix) -> Array:
        self._perform_calculations()
        return self._weighted(self._spot_npv_errors, weights)

    def weighted_fwd_npv_errors(self, weights: Matrix) -> Array:
        self._perform_calculations()
        return self._weighted(self._forward_npv_errors, weights)

    @staticmethod
    def _weighted_mean(errors: Matrix, weights: Matrix) -> float:
        mean = 0.0
        for w, e in zip(weights.flat, errors.flat, strict=True):
            mean += float(w) * float(e) * float(e)
        return ieee.sqrt(mean / errors.size)

    @staticmethod
    def _weighted(errors: Matrix, weights: Matrix) -> Array:
        return (np.sqrt(weights) * errors).ravel()


__all__ = ["CmsMarket"]
