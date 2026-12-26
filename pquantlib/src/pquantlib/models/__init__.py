"""Models: short rates, equity, volatility, and the market models.

# C++ parity: ql/models/* (v1.42.1).

- ``parameter.py`` — Parameter hierarchy (Null/Constant/PiecewiseConstant/
  TermStructureFittedParameter), plus the nested ``Parameter.Impl``
  strategy.
- ``model.py`` — abstract bases (``Model``, ``TermStructureConsistentModel``,
  ``CalibratedModel`` with the calibrate() orchestration).
- ``calibration_helper.py`` — abstract ``CalibrationHelper`` +
  ``BlackCalibrationHelper`` bases.
- ``protocols.py`` — runtime-checkable Protocols (``ModelProtocol``,
  ``CalibrationHelperProtocol``, ``ShortRateModelProtocol``).
- ``shortrate``, ``equity``, ``volatility`` and ``marketmodels`` — the models.
"""
