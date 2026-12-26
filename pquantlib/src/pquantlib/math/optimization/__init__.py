"""Optimization: constraints, cost functions, end criteria, methods, problems.

# C++ parity: ql/math/optimization/* (v1.43).

Scaffolding
-----------
- ``Constraint`` base + ``NoConstraint``, ``PositiveConstraint``,
  ``BoundaryConstraint``, ``NonhomogeneousBoundaryConstraint``,
  ``CompositeConstraint``, plus ``Constraint.update``
- ``CostFunction`` abstract + ``SimpleCostFunction``,
  ``ParametersTransformation``
- ``EndCriteria`` + ``EndCriteria.Type`` IntEnum, with every checker
  including the ones that carry the ``statStateIterations`` in-out counter
- ``OptimizationMethod`` abstract
- ``Problem`` (cost + constraint + state bundle)
- ``Projection``, ``ProjectedConstraint``, ``ProjectedCostFunction``
- ``LeastSquareProblem``, ``LeastSquareFunction``, ``NonLinearLeastSquare``

Methods
-------
- ``LBFGSB`` — limited-memory bound-constrained quasi-Newton
- ``Simplex`` — Nelder-Mead, transcribed from simplex.cpp
- ``LineSearch`` + ``ArmijoLineSearch``, ``GoldsteinLineSearch``
- ``LineSearchBasedMethod`` + ``SteepestDescent``, ``ConjugateGradient``,
  ``BFGS``
- ``SimulatedAnnealing`` — annealed simplex, seeded from QuantLib's own
  Mersenne twister
- ``DifferentialEvolution`` (+ ``Candidate``, ``Configuration``) — 7
  strategies x 3 crossover types, likewise seeded
- ``Cmaes`` (+ ``Configuration``): evolution strategy with adaptation of the
  covariance matrix, likewise seeded (v1.44.1)
- ``SphereCylinderOptimizer``
- ``LevenbergMarquardt``, on top of MINPACK's ``lmdif`` (module ``lmdif``),
  with a forward difference or with the cost function's own Jacobian
"""
