"""American exercise on the escrowed-dividend grid used by JQuantLib.

The legacy Java engine combines FDDividendEngineMerton73 with an exercise
condition. The dividend-free FDStepConditionEngine has no schedule to roll back.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pquantlib_helpers.methods.finitedifferences.step_condition import AmericanCondition
from pquantlib_helpers.pricingengines.vanilla.finitedifferences.fd_dividend_engine import (
    FDDividendEngineMerton73,
)
from pquantlib_helpers.pricingengines.vanilla.finitedifferences.fd_engine_adapter import (
    FDEngineAdapter,
)

if TYPE_CHECKING:
    from pquantlib.processes.generalized_black_scholes_process import (
        GeneralizedBlackScholesProcess,
    )


class _AmericanDividendEngine(FDDividendEngineMerton73):
    def initialize_step_condition(self) -> None:
        """Rebuild the exercise values whenever a dividend rescales the grid."""
        self.step_condition = AmericanCondition(values=self.intrinsic_values.values())


class FDDividendAmericanEngine(FDEngineAdapter):
    """FD pricing engine for American dividend options.

    Java parity: ``FDDividendAmericanEngine``.
    """

    def __init__(
        self,
        process: GeneralizedBlackScholesProcess,
        time_steps: int = 100,
        grid_points: int = 100,
        time_dependent: bool = False,
    ) -> None:
        """Build the American-condition base engine + bridge it to GenericEngine."""
        base = _AmericanDividendEngine(process, time_steps, grid_points, time_dependent)
        super().__init__(base, process)


__all__ = ["FDDividendAmericanEngine"]
