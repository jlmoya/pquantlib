# What is different from C++ QuantLib v1.44.1

Results, defaults, checks and error messages are those of C++. This page lists what is not, and why. The complete list of C++ classes that have no class of the same
name here, each with its reason, is `ALLOWLIST` in `migration-harness/check_coverage.py`; C++ test cases without a test here are in
`migration-harness/cases-without-a-test.csv`.

## Names

- One class per module: `ql/instruments/barrieroption.hpp` is `pquantlib/instruments/barrier_option.py`. Classes keep C++'s name, methods and arguments are in
  `snake_case`: `impliedVolatility` is `implied_volatility`.
- An `enum` inside a class or struct is a class of its own: `Barrier::Type` is `BarrierType`, `Average::Type` is `AverageType`, `Settlement::Type` is
  `SettlementType`.
- A template argument that selects an algorithm is an ordinary argument: `PiecewiseYieldCurve<Discount, LogLinear>`, or
  `ZabrSmileSection<ZabrFullFd>`, take it when they are created.
- `yield` and `from` are words of Python: a bond's `yield` is `Bond.yield_from_price`, `BondFunctions.bond_yield` and `CashFlows.irr`, and `MakeSchedule::from` is
  `from_date`.
- Several C++ constructors are one constructor with optional arguments, or class methods: a curve takes `reference_date`, or `settlement_days` and a `calendar`;
  `FixedRateCoupon.from_rate` takes a rate where `FixedRateCoupon` takes an `InterestRate`.
- Functions that C++ tells apart by their arguments alone often have names of their own: `CashFlows.npv_curve`, `npv_yield` and `npv_z_spread`; `zero_rate` and
  `zero_rate_with_lag` of an inflation curve; `advance` and `advance_period` of a calendar; `drift` and `drift_1d` of a process with one factor.
- A few inspectors are named after what they return: `underlying_swap` for `underlying` of a swaption, `swap_type` for `type` of a swap,
  `forecast_term_structure` for `forwardingTermStructure` of an Ibor index, `uses_indexed_coupons` for `useIndexedCoupon` of a pricer.
- Where C++ gives an iterator into a schedule or a time series, ask for the date or the value: `Schedule.next_date`, `previous_date`, `after` and `until`.

## No handles

C++ reaches quotes and curves through `Handle` and `RelinkableHandle`. Here objects are passed directly. Where C++ code calls `linkTo` later, change the quote
(`SimpleQuote.set_value`), or pass a `RelinkableYieldTermStructure` in place of the curve and call its `link_to`. Everything that depends on it is notified as in C++.

## Types

- `Null<Real>()`, C++'s "not given", is `None`.
- `Array` and `Matrix` are numpy arrays. Their functions (`inverse`, `determinant`, `pseudo_sqrt`, decompositions) are C++'s algorithms.
- `QuantLib::Error` is `LibraryException`, a `RuntimeError`.
- Dates are whole days. C++ can be built with intraday dates (`QL_HIGH_RESOLUTION_DATE`); that is off by default, and absent here.

- `parse_formatted` follows Boost Gregorian input rules. A Python-only directive selects `datetime.strptime` for the entire format.
- For failed extractions and Boost special dates, QuantLib adds a sentinel duration to serial 367. The date serial
  type is a 32-bit integer on macOS and a 64-bit integer on the tested glibc Linux system. On macOS,
  `-infinity` gives 1 January 1901. On Linux it raises a range error. For a failed extraction or `+infinity`
  the C++ addition can overflow a signed integer on Linux. Python reproduces the observed two’s-complement result
  of the pinned build. Other C++ toolchains need not produce the same error. This distinction does not affect ordinary dates.
- Python rejects a Boolean passed as a coupon timing adjustment or a nominal curve passed as inflation interpolation with `TypeError`. C++ checks those enum types at compile time.

## Numbers

- The functions of the C library (`exp`, `log`, `pow`, ...) are those of the system, as in C++. macOS and Linux round them differently, so results differ in the last
  digits between systems, by the same amounts as in C++.
- C++ was built without fused multiply-add for all comparisons (`-ffp-contract=off`), because Python never uses it. A C++ build for ARM or with `-march=native`
  may use it and then differs in the last digits.
- Where C++ divides by zero or takes the logarithm of a negative number, the result is an infinity or a NaN here too, and not an exception.

- `KlugeExtOUProcess::diffusion` writes the entries of the second asset behind the end of its matrix. Here they are in the last row.

## Speed

Python code is much slower than C++. Sparse matrices of the finite difference methods use scipy; everything else is Python and numpy.

## Additions

`pquantlib-contrib` and `pquantlib-helpers` have classes that are not in QuantLib v1.44.1: the additions of the Java port, and classes that QuantLib has removed.
Neither is on PyPI.
