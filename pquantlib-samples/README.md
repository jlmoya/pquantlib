# PQuantLib samples

Run a module from the repository root with `uv run python -m pquantlib_samples.<name>`. For example, to fit
discount curves to bond prices, run

```bash
uv run python -m pquantlib_samples.fitted_bond_curve
```

Each module also exposes a `run()` function. The [registry](src/pquantlib_samples/all_samples.py) lists the two groups.

## Try the new 1.44.1 features

These three examples use fixed dates and illustrative rates. Run them from the repository root.

```bash
uv run python -m pquantlib_samples.joint_settlement
uv run python -m pquantlib_samples.stepwise_yields
uv run python -m pquantlib_samples.stub_coupons
```

| Program | What to look for |
|---|---|
| [Joint settlement](src/pquantlib_samples/joint_settlement.py) | Count two business days when both exchanges are open. The Philippine holiday moves the June settlement to 15 June. Malaysia Day moves the September settlement to 17 September. |
| [Stepwise yields](src/pquantlib_samples/stepwise_yields.py) | The same 4.50% yield gives a value of 100.563969 with simple interest on the first interval and 100.618314 on the last. Compare modified duration and convexity too. |
| [Stub coupons](src/pquantlib_samples/stub_coupons.py) | The 82-day coupon ends between two Euribor maturities. Choosing the nearest tenor pays EUR 0.698433 per 100. Interpolating the two fixings by maturity date pays EUR 0.645820. |

The [tests](tests/samples/test_release_examples.py) compare the results with C++ QuantLib 1.44.1.

## QuantLib v1.44.1 examples

| C++ example | Python module | What it calculates |
|---|---|---|
| AsianOption | [`asian_options`](src/pquantlib_samples/asian_options.py) | Puts on arithmetic and geometric averages |
| BasketLosses | [`basket_losses`](src/pquantlib_samples/basket_losses.py) | Expected tranche loss under several credit models |
| BermudanSwaption | [`bermudan_swaption`](src/pquantlib_samples/bermudan_swaption.py) | Swaption values under calibrated short-rate models |
| Bonds | [`bonds`](src/pquantlib_samples/bonds.py) | Prices of zero-coupon, fixed-rate and floating-rate bonds |
| CallableBonds | [`callable_bonds`](src/pquantlib_samples/callable_bonds.py) | Callable bond prices at different Hull–White volatilities |
| CDS | [`cds`](src/pquantlib_samples/cds.py) | Hazard rates from CDS quotes and ISDA model prices |
| ConvertibleBonds | [`convertible_bonds`](src/pquantlib_samples/convertible_bonds.py) | Convertible bond prices on seven binomial trees |
| CVAIRS | [`cvairs`](src/pquantlib_samples/cvairs.py) | Effect of counterparty risk on fair swap rates |
| DiscreteHedging | [`discrete_hedging`](src/pquantlib_samples/discrete_hedging.py) | Replication error at two hedging frequencies |
| EquityOption | [`equity_options`](src/pquantlib_samples/equity_options.py) | European, Bermudan and American puts across pricing engines |
| FittedBondCurve | [`fitted_bond_curve`](src/pquantlib_samples/fitted_bond_curve.py) | Discount curves fitted to 15 bonds |
| FRA | [`fra`](src/pquantlib_samples/fra.py) | Forward-rate agreement values before and after a curve shift |
| Gaussian1dModels | [`gaussian1d_models`](src/pquantlib_samples/gaussian1d_models.py) | Bermudan swaptions under Gaussian short-rate and Markov functional models |
| GlobalOptimizer | [`global_optimizer`](src/pquantlib_samples/global_optimizer.py) | Minima of benchmark functions with five optimization algorithms |
| LatentModel | [`latent_models`](src/pquantlib_samples/latent_models.py) | Joint defaults with Gaussian and Student-t factors |
| MarketModels | [`market_models`](src/pquantlib_samples/market_models.py) | Callable inverse floater values, deltas, vegas and upper bounds at five rate levels |
| MulticurveBootstrapping | [`multicurve_bootstrapping`](src/pquantlib_samples/multicurve_bootstrapping.py) | Eonia and Euribor curves and swap valuations |
| MultidimIntegral | [`multidim_integrals`](src/pquantlib_samples/multidim_integrals.py) | A three-dimensional integral by quadrature and on a grid |
| Replication | [`replication`](src/pquantlib_samples/replication.py) | A barrier option replicated with European options |
| Repo | [`repo`](src/pquantlib_samples/repo.py) | Forward bond price in a repurchase agreement |

## Additional JQuantLib samples

| Python module | What it demonstrates |
|---|---|
| [`calendars`](src/pquantlib_samples/calendars.py) | Business days and holiday calendars |
| [`cox_ross_with_hull_white`](src/pquantlib_samples/cox_ross_with_hull_white.py) | Equity options on an extended tree and with stochastic interest rates |
| [`dates`](src/pquantlib_samples/dates.py) | Date arithmetic |
| [`processes`](src/pquantlib_samples/processes.py) | Euler discretization of a Black–Scholes process |
| [`sobol_chart_sample`](src/pquantlib_samples/sobol_chart_sample.py) | Sobol points and an optional scatter plot |
| [`swap`](src/pquantlib_samples/swap.py) | Fair rate and net present value of a vanilla swap |
| [`volatility_term_structures`](src/pquantlib_samples/volatility_term_structures.py) | Volatility term structures |
| [`yield_curve_term_structures`](src/pquantlib_samples/yield_curve_term_structures.py) | Yield curves |

## Shorter runs

BasketLosses and LatentModel use 100,000 simulations by default in both Python and C++.
MarketModels can take hours. For the smaller runs used by the
[line-by-line comparisons](tests/samples/test_longer_examples.py), pass the sizes explicitly in Python.

```python
from pquantlib_samples import basket_losses, global_optimizer, latent_models, market_models

basket_losses.run(simulations=1000)
latent_models.run(simulations=1000)
global_optimizer.run(dimensions=(3, 10), firefly_seed=127)
market_models.run(market_models.Paths(training=512, pricing=512, vegas=128, outer=8, inner=15))
market_models.bermudan(market_models.Paths(training=512, pricing=128, vegas=128, outer=8, inner=15))
```

The separate `bermudan()` function prices a Bermudan swaption and a callable swap. The C++ main program
only runs the inverse floater.

For GlobalOptimizer, a fixed seed makes the shorter run reproducible on each system. The sample follows
libstdc++ on Linux and libc++ on macOS. They select different fireflies and return Gaussian draws in
opposite order within each pair, so the searches can reach different minima.
