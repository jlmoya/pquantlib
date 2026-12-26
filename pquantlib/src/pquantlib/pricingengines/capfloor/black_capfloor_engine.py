"""Black-formula cap/floor engine.

# C++ parity: ql/pricingengines/capfloor/blackcapfloorengine.{hpp,cpp}
# (v1.42.1).

For each optionlet (forward-rate fixing) in the cap/floor leg, applies
the Black-76 formula (or Bachelier for the Normal counterpart) with
``forward = adjusted_fixing`` and ``stdDev = sqrt(vol.black_variance(fixing_date, strike))``.
Per-optionlet contributions are weighted by ``nominal * gearing *
accrual_time * discount(end_date)``.

The time to a fixing runs from the reference date of the volatility: the
evaluation date for a number or a quote, the date of the structure otherwise.
The date of the discount curve only decides which payments are over.

Past fixings (fixing_date <= today) contribute their intrinsic value
``max(forward - strike, 0)`` * discount * accrual_factor (matches C++).

The Bachelier counterpart lives in ``bachelier_capfloor_engine.py``.
Both classes share the same loop structure; the Spec (lognormal vs
normal) is selected via a ``VolatilityType`` argument on
``BlackStyleCapFloorEngine``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.instruments.cap_floor import (
    CapFloorArguments,
    CapFloorResults,
    CapFloorType,
)
from pquantlib.math import ieee
from pquantlib.patterns.observer import observe
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.black_formula import (
    bachelier_black_formula,
    bachelier_black_formula_asset_itm_probability,
    bachelier_black_formula_std_dev_derivative,
    black_formula,
    black_formula_asset_itm_probability,
    black_formula_std_dev_derivative,
)
from pquantlib.pricingengines.generic_engine import GenericEngine
from pquantlib.quotes.quote import Quote
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import (
    ConstantOptionletVolatility,
)
from pquantlib.termstructures.volatility.optionlet.optionlet_volatility_structure import (
    OptionletVolatilityStructure,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar

if TYPE_CHECKING:
    from pquantlib.daycounters.day_counter import DayCounter
    from pquantlib.termstructures.protocols import YieldTermStructureProtocol


class BlackStyleCapFloorEngine(GenericEngine[CapFloorArguments, CapFloorResults]):
    """Per-optionlet Black-or-Bachelier engine for cap/floor.

    # C++ parity: the C++ codebase keeps two parallel classes
    # ``BlackCapFloorEngine`` + ``BachelierCapFloorEngine`` with
    # near-identical ``calculate`` loops. PQuantLib factors the loop
    # into a single class parameterised by ``VolatilityType``.
    """

    def __init__(
        self,
        discount_curve: YieldTermStructureProtocol | None,
        vol: float | Quote | OptionletVolatilityStructure,
        volatility_type: VolatilityType = VolatilityType.ShiftedLognormal,
        day_counter: DayCounter | None = None,
        displacement: float | None = None,
    ) -> None:
        super().__init__(CapFloorArguments(), CapFloorResults())
        self._discount_curve: YieldTermStructureProtocol | None = discount_curve
        self._volatility_type: VolatilityType = volatility_type
        self._vol: OptionletVolatilityStructure
        self._displacement: float
        if isinstance(vol, OptionletVolatilityStructure):
            # # C++ parity: blackcapfloorengine.cpp:56-74, bacheliercapfloorengine.cpp:50-59.
            qassert.require(
                day_counter is None, "the day counter comes from the volatility structure"
            )
            self._check_volatility_type(vol)
            if displacement is not None:
                qassert.require(
                    vol.displacement() == displacement,
                    "Displacement used for stripping and provided for pricing differ. "
                    f"Model displacement was : {vol.displacement():g}",
                )
            self._vol = vol
            self._displacement = vol.displacement()
        else:
            # # C++ parity: blackcapfloorengine.cpp:33-54. Zero settlement days, so
            # the reference date is the evaluation date and moves with it.
            self._vol = ConstantOptionletVolatility(
                business_day_convention=BusinessDayConvention.Following,
                volatility=vol,
                calendar=NullCalendar(),
                day_counter=day_counter if day_counter is not None else Actual365Fixed(),
                settlement_days=0,
            )
            self._displacement = displacement if displacement is not None else 0.0
        observe(self, discount_curve)
        observe(self, self._vol)

    # --- helpers ------------------------------------------------------

    def _check_volatility_type(self, vol: OptionletVolatilityStructure) -> None:
        if self._volatility_type == VolatilityType.ShiftedLognormal:
            engine, model = "BlackCapFloorEngine", "shifted log normal"
        else:
            engine, model = "BachelierCapFloorEngine", "normal"
        qassert.require(
            vol.volatility_type() == self._volatility_type,
            f"{engine} should only be used for vol surfaces stripped with {model} model. "
            f"Options were stripped with model {vol.volatility_type()}",
        )

    def term_structure(self) -> YieldTermStructureProtocol | None:
        """The discount curve this engine was built with.

        # C++ parity: ``BlackCapFloorEngine::termStructure()`` /
        # ``BachelierCapFloorEngine::termStructure()`` (blackcapfloorengine.hpp:52,
        # bacheliercapfloorengine.hpp:50). ``MakeCapFloor`` reads it back off the
        # engine to compute an ATM strike (makecapfloor.cpp:60-85), so the
        # accessor is not optional.
        """
        return self._discount_curve

    def volatility(self) -> OptionletVolatilityStructure:
        return self._vol

    @property
    def displacement(self) -> float:
        return self._displacement

    @property
    def volatility_type(self) -> VolatilityType:
        return self._volatility_type

    # --- engine -------------------------------------------------------

    def calculate(self) -> None:  # noqa: PLR0915 (faithful port of C++ per-optionlet loop)
        # # C++ parity: blackcapfloorengine.cpp:76-168.
        args = self._arguments
        results = self._results
        results.reset()

        # Effective displacement: Normal forces 0; ShiftedLognormal uses
        # the configured shift.
        eff_disp = (
            self._displacement
            if self._volatility_type == VolatilityType.ShiftedLognormal
            else 0.0
        )

        cap_type = args.type
        n = len(args.start_dates)
        today = self._vol.reference_date()
        discount_curve = self._discount_curve
        qassert.require(discount_curve is not None, "empty Handle cannot be dereferenced")
        assert discount_curve is not None
        settlement = discount_curve.reference_date()

        total_value = 0.0
        total_vega = 0.0
        values: list[float] = [0.0] * n
        vegas: list[float] = [0.0] * n
        deltas: list[float] = [0.0] * n
        std_devs: list[float] = [0.0] * n
        discount_factors: list[float] = [0.0] * n

        for i in range(n):
            payment_date = args.end_dates[i]
            if payment_date <= settlement:
                # Expired — skip (matches C++ comment "discard expired
                # caplets" — they contribute zero on a fully past leg).
                continue

            df = discount_curve.discount(payment_date)
            discount_factors[i] = df
            accrual_factor = args.nominals[i] * args.gearings[i] * args.accrual_times[i]
            discounted_accrual = df * accrual_factor
            forward = args.forwards[i]

            fixing_date = args.fixing_dates[i]
            sqrt_time = 0.0
            if fixing_date > today:
                sqrt_time = ieee.sqrt(self._vol.time_from_reference(fixing_date))

            # Cap leg.
            if cap_type in (CapFloorType.Cap, CapFloorType.Collar):
                strike = args.cap_rates[i]
                if sqrt_time > 0.0:
                    std_devs[i] = ieee.sqrt(self._vol.black_variance(fixing_date, strike))
                    if self._volatility_type == VolatilityType.ShiftedLognormal:
                        vegas[i] = (
                            black_formula_std_dev_derivative(
                                strike, forward, std_devs[i], discounted_accrual, eff_disp
                            )
                            * sqrt_time
                        )
                        deltas[i] = black_formula_asset_itm_probability(
                            OptionType.Call, strike, forward, std_devs[i], eff_disp
                        )
                    else:
                        vegas[i] = (
                            bachelier_black_formula_std_dev_derivative(
                                strike, forward, std_devs[i], discounted_accrual
                            )
                            * sqrt_time
                        )
                        deltas[i] = bachelier_black_formula_asset_itm_probability(
                            OptionType.Call, strike, forward, std_devs[i]
                        )
                # Past + live fixings both via the Black formula (std_dev=0
                # → intrinsic).
                if self._volatility_type == VolatilityType.ShiftedLognormal:
                    values[i] = black_formula(
                        OptionType.Call,
                        strike,
                        forward,
                        std_devs[i],
                        discounted_accrual,
                        eff_disp,
                    )
                else:
                    values[i] = bachelier_black_formula(
                        OptionType.Call,
                        strike,
                        forward,
                        std_devs[i],
                        discounted_accrual,
                    )

            # Floor leg.
            if cap_type in (CapFloorType.Floor, CapFloorType.Collar):
                strike = args.floor_rates[i]
                floorlet_vega = 0.0
                floorlet_delta = 0.0
                if sqrt_time > 0.0:
                    std_devs[i] = ieee.sqrt(self._vol.black_variance(fixing_date, strike))
                    if self._volatility_type == VolatilityType.ShiftedLognormal:
                        floorlet_vega = (
                            black_formula_std_dev_derivative(
                                strike, forward, std_devs[i], discounted_accrual, eff_disp
                            )
                            * sqrt_time
                        )
                        floorlet_delta = -black_formula_asset_itm_probability(
                            OptionType.Put, strike, forward, std_devs[i], eff_disp
                        )
                    else:
                        floorlet_vega = (
                            bachelier_black_formula_std_dev_derivative(
                                strike, forward, std_devs[i], discounted_accrual
                            )
                            * sqrt_time
                        )
                        floorlet_delta = -bachelier_black_formula_asset_itm_probability(
                            OptionType.Put, strike, forward, std_devs[i]
                        )
                if self._volatility_type == VolatilityType.ShiftedLognormal:
                    floorlet = black_formula(
                        OptionType.Put,
                        strike,
                        forward,
                        std_devs[i],
                        discounted_accrual,
                        eff_disp,
                    )
                else:
                    floorlet = bachelier_black_formula(
                        OptionType.Put,
                        strike,
                        forward,
                        std_devs[i],
                        discounted_accrual,
                    )
                if cap_type == CapFloorType.Floor:
                    values[i] = floorlet
                    vegas[i] = floorlet_vega
                    deltas[i] = floorlet_delta
                else:
                    # Collar: long cap, short floor → subtract floorlet.
                    values[i] -= floorlet
                    vegas[i] -= floorlet_vega
                    deltas[i] -= floorlet_delta

            total_value += values[i]
            total_vega += vegas[i]

        results.value = total_value
        results.additional_results["vega"] = total_vega
        results.additional_results["optionletsPrice"] = values
        results.additional_results["optionletsVega"] = vegas
        results.additional_results["optionletsDelta"] = deltas
        results.additional_results["optionletsDiscountFactor"] = discount_factors
        results.additional_results["optionletsAtmForward"] = list(args.forwards)
        if cap_type != CapFloorType.Collar:
            results.additional_results["optionletsStdDev"] = std_devs


class BlackCapFloorEngine(BlackStyleCapFloorEngine):
    """Shifted-lognormal Black-76 cap/floor engine.

    # C++ parity: ``class BlackCapFloorEngine`` in
    # blackcapfloorengine.hpp:38-60 (v1.42.1).
    """

    def __init__(
        self,
        discount_curve: YieldTermStructureProtocol | None,
        vol: float | Quote | OptionletVolatilityStructure,
        day_counter: DayCounter | None = None,
        displacement: float | None = None,
    ) -> None:
        super().__init__(
            discount_curve,
            vol,
            volatility_type=VolatilityType.ShiftedLognormal,
            day_counter=day_counter,
            displacement=displacement,
        )


class BachelierCapFloorEngine(BlackStyleCapFloorEngine):
    """Normal (Bachelier) cap/floor engine.

    # C++ parity: ``class BachelierCapFloorEngine`` in
    # bacheliercapfloorengine.hpp (v1.42.1).
    """

    def __init__(
        self,
        discount_curve: YieldTermStructureProtocol | None,
        vol: float | Quote | OptionletVolatilityStructure,
        day_counter: DayCounter | None = None,
    ) -> None:
        super().__init__(
            discount_curve,
            vol,
            volatility_type=VolatilityType.Normal,
            day_counter=day_counter,
        )


__all__ = [
    "BachelierCapFloorEngine",
    "BlackCapFloorEngine",
    "BlackStyleCapFloorEngine",
]
