"""Finite-difference framework.

# C++ parity: ql/methods/finitedifferences/ (v1.42.1).

- ``meshers/`` — grids in one or more directions.
- ``operators/`` — first and second derivatives, and the operators of the
  models.
- ``schemes/`` — the time steps, explicit, implicit and mixed.
- ``step_conditions/`` — early exercise, dividends and others.
- ``solvers/`` — ``FdmBackwardSolver``, which goes from maturity to t=0, and
  the solvers of the models.
- ``utilities/`` — inner values, boundary conditions and densities.
"""
