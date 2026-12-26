"""The process of the Libor forward model: resets, volatilities from caplets and simulated caplets.

# C++ parity: test-suite/libormarketmodelprocess.cpp (v1.44.1).
"""

from __future__ import annotations

import numpy as np

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.indexes.ibor.euribor import Euribor1Y, Euribor6M
from pquantlib.legacy.libormarketmodels.lfm_covar_param import LfmCovarianceParameterization
from pquantlib.legacy.libormarketmodels.lfm_hull_white_param import LfmHullWhiteParameterization
from pquantlib.legacy.libormarketmodels.lfm_process import LiborForwardModelProcess
from pquantlib.math import ieee
from pquantlib.math.matrix import Matrix, matrix_product
from pquantlib.math.randomnumbers.rng_traits import LowDiscrepancy
from pquantlib.math.statistics.general_statistics import GeneralStatistics
from pquantlib.methods.montecarlo.multi_path_generator import MultiPathGenerator
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.volatility.optionlet.caplet_variance_curve import CapletVarianceCurve
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.time_grid import TimeGrid
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.utilities import flat_rate

_LENGTH = 10


def _make_index() -> Euribor1Y:
    index = Euribor1Y()
    calendar = index.fixing_calendar()
    today = calendar.adjust(Date.from_ymd(4, Month.September, 2005))
    ObservableSettings().evaluation_date = today
    dates = [calendar.advance(today, index.fixing_days(), TimeUnit.Days), Date.from_ymd(4, Month.September, 2018)]
    return Euribor1Y(InterpolatedZeroCurve(dates, [0.01, 0.08], Actual360()))


def _make_cap_vol_curve() -> CapletVarianceCurve:
    vols = [14.40, 17.15, 16.81, 16.64, 16.17, 15.78, 15.40, 15.21, 14.86, 14.54]
    process = LiborForwardModelProcess(_LENGTH + 1, _make_index())
    return CapletVarianceCurve(
        reference_date=ObservableSettings().evaluation_date_or_today(),
        dates=process.fixing_dates()[1:],
        caplet_vol_curve=[v / 100 for v in vols],
        day_counter=ActualActual(Convention.ISDA),
    )


def _make_process(vola_comp: Matrix | None = None) -> LiborForwardModelProcess:
    process = LiborForwardModelProcess(_LENGTH, _make_index())
    correlation = None if vola_comp is None else matrix_product(vola_comp, vola_comp.T)
    factors = 1 if vola_comp is None else vola_comp.shape[1]
    process.set_covar_param(LfmHullWhiteParameterization(process, _make_cap_vol_curve(), correlation, factors))
    return process


def test_initialisation() -> None:
    """C++ starts on the day when it is run; here it is the evaluation date, so that each run is the same."""
    start = ObservableSettings().evaluation_date_or_today()
    calendar = Euribor6M().fixing_calendar()
    fixing_days = Euribor6M().fixing_days()
    wrong: list[str] = []
    for days_offset in range(0, 1825, 8):  # 5 years
        today = calendar.adjust(start + days_offset)
        ObservableSettings().evaluation_date = today
        settlement = calendar.advance(today, fixing_days, TimeUnit.Days)
        process = LiborForwardModelProcess(60, Euribor6M(flat_rate(0.04, Actual360(), settlement)))
        fixings = process.fixing_times()
        for i in range(1, len(fixings) - 1):
            resets = tuple(process.next_index_reset(fixings[i] + shift) for shift in (-0.000001, 0.000001, 0.0))
            if resets != (i, i + 1, i + 1):
                wrong.append(f"{today}, fixing {i}: next index resets {resets}")
    assert not wrong, "\n".join(wrong)


def test_lambda_bootstrapping() -> None:
    tolerance = 1e-10
    lambda_expected = [
        14.3010297550, 19.3821411939, 15.9816590141, 15.9953118303, 14.0570815635,
        13.5687599894, 12.7477197786, 13.7056638165, 11.6191989567,
    ]  # fmt: skip
    process = _make_process()
    covariance = process.covariance(0.0, np.empty(0), 1.0)
    wrong: list[str] = []
    for i, expected in enumerate(lambda_expected):
        calculated = ieee.sqrt(float(covariance[i + 1, i + 1]))
        if not abs(calculated - expected / 100) <= tolerance:
            wrong.append(f"lambda {i}: {calculated} instead of {expected / 100}")

    parameterization = process.covar_param()
    assert parameterization is not None
    for t in TimeGrid.with_mandatory_and_steps(process.fixing_times(), 14).times:
        exact = parameterization.integrated_covariance(t)
        numerical = LfmCovarianceParameterization.integrated_covariance(parameterization, t)
        error = float(abs(exact - numerical).max())
        if not error <= tolerance:
            wrong.append(f"time {t}: the integrated covariance differs by {error}")
    assert not wrong, "\n".join(wrong)


def test_monte_carlo_caplet_pricing() -> None:
    # factor loadings are taken from Hull & White article plus extra normalisation to get orthogonal eigenvectors
    vola_comp = np.array(
        [
            [0.85549771, 0.46707264, 0.22353259],
            [0.91915359, 0.37716089, 0.11360610],
            [0.96438280, 0.26413316, -0.01412414],
            [0.97939148, 0.13492952, -0.15028753],
            [0.95970595, -0.00000000, -0.28100621],
            [0.97939148, -0.13492952, -0.15028753],
            [0.96438280, -0.26413316, -0.01412414],
            [0.91915359, -0.37716089, 0.11360610],
            [0.85549771, -0.46707264, 0.22353259],
        ]
    )
    process1 = _make_process()
    process2 = _make_process(vola_comp)
    fixing_times = process1.fixing_times()
    grid = TimeGrid.with_mandatory_and_steps(fixing_times, 12)
    location = [grid.times.index(t) for t in fixing_times]
    accruals = [
        end - start for start, end in zip(process1.accrual_start_times(), process1.accrual_end_times(), strict=True)
    ]

    # set-up a small Monte-Carlo simulation to price caplets and ratchet caps using a one- and a three factor
    # libor market model
    generator1, generator2 = (
        MultiPathGenerator(
            process,
            grid,
            LowDiscrepancy.make_sequence_generator(process.factors() * (len(grid) - 1), 42),
            False,
        )
        for process in (process1, process2)
    )
    size = process1.size()
    stats1 = [GeneralStatistics() for _ in range(size)]
    stats2 = [GeneralStatistics() for _ in range(size)]
    ratchet_stats = [GeneralStatistics() for _ in range(size - 1)]
    for _ in range(250000):
        path1 = generator1.next().value
        path2 = generator2.next().value
        rates1 = [float(path1[j].values[location[j]]) for j in range(size)]
        rates2 = [float(path2[j].values[location[j]]) for j in range(size)]
        discounts1 = process1.discount_bond(rates1)
        discounts2 = process2.discount_bond(rates2)
        for k in range(size):
            # caplet payoff function, cap rate at 4%
            stats1[k].add(discounts1[k] * (max(rates1[k] - 0.04, 0.0) * accruals[k]))
            stats2[k].add(discounts2[k] * (max(rates2[k] - 0.04, 0.0) * accruals[k]))
            if k != 0:
                # ratchet cap payoff function
                payoff = max(rates2[k] - (rates2[k - 1] + 0.0025), 0.0) * accruals[k]
                ratchet_stats[k - 1].add(discounts2[k] * payoff)

    caplet_npv = [
        0.000000000000, 0.000002841629, 0.002533279333, 0.009577143571, 0.017746502618,
        0.025216116835, 0.031608230268, 0.036645683881, 0.039792254012, 0.041829864365,
    ]  # fmt: skip
    ratchet_npv = [
        0.0082644895, 0.0082754754, 0.0082159966, 0.0082982822, 0.0083803357,
        0.0084366961, 0.0084173270, 0.0081803406, 0.0079533814,
    ]  # fmt: skip
    # The reference values of the ratchet caps have errors of their own.
    wrong: list[str] = []
    for name, stats, reference, reference_error in (
        ("one factor, caplet", stats1, caplet_npv, 0.0),
        ("three factors, caplet", stats2, caplet_npv, 0.0),
        ("ratchet caplet", ratchet_stats, ratchet_npv, 1e-5),
    ):
        for k, (stat, expected) in enumerate(zip(stats, reference, strict=True)):
            tolerance = stat.error_estimate() + reference_error
            if not abs(stat.mean() - expected) <= tolerance:
                wrong.append(f"{name} {k}: {stat.mean()} +- {tolerance} instead of {expected}")
    assert not wrong, "\n".join(wrong)
