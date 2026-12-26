"""HestonSLVMCModel — Heston stochastic-local-vol model calibrated by Monte Carlo.

# C++ parity: ql/models/equity/hestonslvmcmodel.{hpp,cpp} (v1.43).

The leverage function follows from the simulation itself. At each time step the paths are sorted by the spot and divided
into ``n_bins`` bins, and in each bin::

    L(S_bin, t)^2 = sigma_LV(S_bin, t)^2 / E[V | S_bin, t]

Reference: Anthonie W. van der Stoep, Lech A. Grzelak, Cornelis W. Oosterlee, 2013, The Heston Stochastic-Local
Volatility Model: Efficient Monte Carlo Simulation, http://papers.ssrn.com/sol3/papers.cfm?abstract_id=2278122
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from pquantlib.math import ieee
from pquantlib.math.constants import QL_EPSILON
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.models.marketmodels.brownian_generator import BrownianGeneratorFactory
from pquantlib.patterns.lazy_object import LazyObject
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.processes.heston_slv_process import HestonSLVProcess
from pquantlib.termstructures.volatility.equity_fx.fixed_local_vol_surface import (
    FixedLocalVolSurface,
)
from pquantlib.termstructures.volatility.equity_fx.local_vol_term_structure import (
    LocalVolTermStructure,
)
from pquantlib.time.date import Date
from pquantlib.time.time_grid import TimeGrid


class HestonSLVMCModel(LazyObject):
    """Heston stochastic-local-vol model calibrated by Monte Carlo.

    # C++ parity: ``class HestonSLVMCModel : public LazyObject`` (hestonslvmcmodel.hpp:43-73).
    """

    def __init__(
        self,
        local_vol: LocalVolTermStructure,
        heston_model: HestonModel,
        brownian_generator_factory: BrownianGeneratorFactory,
        end_date: Date,
        time_steps_per_year: int = 365,
        n_bins: int = 201,
        calibration_paths: int = 1 << 15,
        mandatory_dates: Sequence[Date] | None = None,
        mixing_factor: float = 1.0,
    ) -> None:
        super().__init__()
        self._local_vol: LocalVolTermStructure = local_vol
        self._heston_model: HestonModel = heston_model
        self._brownian_generator_factory: BrownianGeneratorFactory = brownian_generator_factory
        self._end_date: Date = end_date
        self._n_bins: int = n_bins
        self._calibration_paths: int = calibration_paths
        self._mixing_factor: float = mixing_factor
        self._leverage_function: FixedLocalVolSurface | None = None

        local_vol.register_with(self)
        heston_model.register_with(self)

        risk_free_rate = heston_model.process().risk_free_rate()
        dc = risk_free_rate.day_counter()
        ref_date = risk_free_rate.reference_date()
        grid_times = [dc.year_fraction(ref_date, d) for d in (*(mandatory_dates or ()), end_date)]
        self._time_grid: TimeGrid = TimeGrid.with_mandatory_and_steps(
            grid_times, max(2, int(grid_times[-1] * time_steps_per_year))
        )

    # --- inspectors -----------------------------------------------------

    def heston_process(self) -> HestonProcess:
        """# C++ parity: ``HestonSLVMCModel::hestonProcess``."""
        return self._heston_model.process()

    def local_vol(self) -> LocalVolTermStructure:
        """# C++ parity: ``HestonSLVMCModel::localVol``."""
        return self._local_vol

    def leverage_function(self) -> FixedLocalVolSurface:
        """# C++ parity: ``HestonSLVMCModel::leverageFunction``."""
        self.calculate()
        assert self._leverage_function is not None
        return self._leverage_function

    def time_grid(self) -> TimeGrid:
        """The time steps of the calibration."""
        return self._time_grid

    def mixing_factor(self) -> float:
        """The scale of the volatility of the variance."""
        return self._mixing_factor

    def end_date(self) -> Date:
        """The last date of the calibration."""
        return self._end_date

    # --- calibration ----------------------------------------------------

    def _perform_calculations(self) -> None:
        """# C++ parity: ``HestonSLVMCModel::performCalculations`` (cpp:85-188)."""
        heston_process = self._heston_model.process()
        spot = heston_process.s0().value()
        v0 = heston_process.v0
        grid = self._time_grid
        time_steps = len(grid) - 1
        n_bins = self._n_bins
        n_paths = self._calibration_paths

        dx = spot * ieee.sqrt(QL_EPSILON)
        leverage = np.zeros((n_bins, len(grid)), dtype=np.float64)
        leverage[:, 0] = self._local_vol.local_vol_at_time(0.0, spot) / ieee.sqrt(v0)
        surface = FixedLocalVolSurface(
            reference_date=heston_process.risk_free_rate().reference_date(),
            times=list(grid),
            strikes=[[spot + (j - n_bins // 2) * dx for j in range(n_bins)] for _ in grid],
            local_vol_matrix=leverage,
            day_counter=heston_process.risk_free_rate().day_counter(),
        )
        self._leverage_function = surface
        slv_process = HestonSLVProcess(heston_process, surface, self._mixing_factor)

        # all the variates of a path belong together, so they are drawn before the first step
        paths = np.empty((n_paths, time_steps, 2), dtype=np.float64)
        generator = self._brownian_generator_factory.create(2, time_steps)
        variates = [0.0, 0.0]
        for i in range(n_paths):
            generator.next_path()
            for j in range(time_steps):
                generator.next_step(variates)
                paths[i, j] = variates

        states = np.empty((n_paths, 2), dtype=np.float64)
        states[:] = (spot, v0)
        k, m = divmod(n_paths, n_bins)
        for n in range(1, len(grid)):
            t = grid[n - 1]
            dt = grid.dt(n - 1)
            with np.errstate(all="ignore"):
                states = slv_process.evolve_paths(t, states.T, dt, paths[:, n - 1].T).T

            # by the spot, then by the variance, as std::pair compares
            states = states[np.lexsort((states[:, 1], states[:, 0]))]

            strikes: list[float] = []
            column = np.empty(n_bins, dtype=np.float64)
            start = 0
            for i in range(n_bins):
                inc = k + (1 if i < m else 0)
                end = start + inc
                # cumsum adds from the first element to the last, which np.sum does not
                variance = float(np.cumsum(states[start:end, 1])[-1]) / inc
                strike = 0.5 * float(states[end - 1, 0] + states[start, 0])
                vol = self._local_vol.local_vol_at_time(t, strike, extrapolate=True)
                strikes.append(strike)
                column[i] = ieee.sqrt(vol * vol / variance)
                start = end
            surface.set_column(n, strikes, column)


__all__ = ["HestonSLVMCModel"]
