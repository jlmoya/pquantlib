cmake_minimum_required(VERSION 3.20)
project(pquantlib_probes CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT DEFINED QUANTLIB_SRC_DIR)
    message(FATAL_ERROR "QUANTLIB_SRC_DIR must be passed via -D")
endif()
if(NOT DEFINED QUANTLIB_BUILD_DIR)
    message(FATAL_ERROR "QUANTLIB_BUILD_DIR must be passed via -D")
endif()

# QuantLib transitively #include's <boost/config.hpp> via ql/qldefines.hpp,
# so probe TUs need Boost on the include path even though we don't link
# against any Boost libraries directly.
find_package(Boost REQUIRED)

# nlohmann/json.hpp comes from third_party, not from what may be installed.
include_directories(../third_party ${QUANTLIB_SRC_DIR} ${Boost_INCLUDE_DIRS})
link_directories(${QUANTLIB_BUILD_DIR}/ql)

# Find dynamic library (handles .dylib on macOS, .so on Linux)
find_library(QUANTLIB_LIBRARY
    NAMES QuantLib libQuantLib
    PATHS ${QUANTLIB_BUILD_DIR}/ql
    NO_DEFAULT_PATH)
if(NOT QUANTLIB_LIBRARY)
    message(FATAL_ERROR "Could not find QuantLib library in ${QUANTLIB_BUILD_DIR}/ql")
endif()

# Add one add_executable + target_link_libraries per probe.
# Convention: probe at probes/<topic>/<class>_probe.cpp → executable name <topic>_<class>_probe
# The regenerate.py script turns the executable name into the
# JSON output path by translating underscores to slashes:
#   harness_sentinel_probe → references/harness/sentinel.json

# === harness self-check ===
add_executable(harness_sentinel_probe harness/sentinel_probe.cpp)
target_link_libraries(harness_sentinel_probe PRIVATE ${QUANTLIB_LIBRARY})

# === time / enums ===
add_executable(time_enums_probe time/enums_probe.cpp)
target_link_libraries(time_enums_probe PRIVATE ${QUANTLIB_LIBRARY})

# === time / period ===
add_executable(time_period_probe time/period_probe.cpp)
target_link_libraries(time_period_probe PRIVATE ${QUANTLIB_LIBRARY})

# === time / date ===
add_executable(time_date_probe time/date_probe.cpp)
target_link_libraries(time_date_probe PRIVATE ${QUANTLIB_LIBRARY})

# === time / parsers ===
add_executable(time_parsers_probe time/parsers_probe.cpp)
target_link_libraries(time_parsers_probe PRIVATE ${QUANTLIB_LIBRARY})

# === time / calendar ===
add_executable(time_calendar_probe time/calendar_probe.cpp)
target_link_libraries(time_calendar_probe PRIVATE ${QUANTLIB_LIBRARY})

# === time / imm ===
add_executable(time_imm_probe time/imm_probe.cpp)
target_link_libraries(time_imm_probe PRIVATE ${QUANTLIB_LIBRARY})

# === time / schedule ===
add_executable(time_schedule_probe time/schedule_probe.cpp)
target_link_libraries(time_schedule_probe PRIVATE ${QUANTLIB_LIBRARY})

# === time / asx + ecb ===
add_executable(time_asx_ecb_probe time/asx_ecb_probe.cpp)
target_link_libraries(time_asx_ecb_probe PRIVATE ${QUANTLIB_LIBRARY})

# === time / timegrid + timeseries ===
add_executable(time_timegrid_probe time/timegrid_probe.cpp)
target_link_libraries(time_timegrid_probe PRIVATE ${QUANTLIB_LIBRARY})

# === daycounters / one ===
add_executable(daycounters_one_day_counter_probe daycounters/one_day_counter_probe.cpp)
target_link_libraries(daycounters_one_day_counter_probe PRIVATE ${QUANTLIB_LIBRARY})

# === daycounters / actual family (360 / 364 / 365 / 36525 / 366) ===
add_executable(daycounters_actual_family_probe daycounters/actual_family_probe.cpp)
target_link_libraries(daycounters_actual_family_probe PRIVATE ${QUANTLIB_LIBRARY})

# === daycounters / thirty family (Thirty360 9 conventions + Thirty365) ===
add_executable(daycounters_thirty_family_probe daycounters/thirty_family_probe.cpp)
target_link_libraries(daycounters_thirty_family_probe PRIVATE ${QUANTLIB_LIBRARY})

# === daycounters / simple + business252 ===
add_executable(daycounters_simple_business_probe daycounters/simple_business_probe.cpp)
target_link_libraries(daycounters_simple_business_probe PRIVATE ${QUANTLIB_LIBRARY})

# === daycounters / actualactual ===
add_executable(daycounters_actualactual_probe daycounters/actualactual_probe.cpp)
target_link_libraries(daycounters_actualactual_probe PRIVATE ${QUANTLIB_LIBRARY})

# === time / calendars (all 41 sovereign/exchange, default-market) ===
add_executable(time_calendars_all_probe time/calendars_all_probe.cpp)
target_link_libraries(time_calendars_all_probe PRIVATE ${QUANTLIB_LIBRARY})

# === math / first batch (rounding, factorial, errorfunction, beta, ...) ===
add_executable(math_first_batch_probe math/first_batch_probe.cpp)
target_link_libraries(math_first_batch_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L1-B cluster: copulas + simple distributions + statistics + currencies ===
add_executable(cluster_b_probe cluster_b/probe.cpp)
target_link_libraries(cluster_b_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L1-C cluster: Solver1D family + simple integrals ===
add_executable(cluster_c_probe cluster_c/probe.cpp)
target_link_libraries(cluster_c_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L1-D cluster: deterministic RNGs ===
add_executable(cluster_d_probe cluster_d/probe.cpp)
target_link_libraries(cluster_d_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L1-E cluster: simple interpolations + matrix + math root ===
add_executable(cluster_e_probe cluster_e/probe.cpp)
target_link_libraries(cluster_e_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L2-A: foundations (quotes — SimpleQuote / DerivedQuote / CompositeQuote) ===
add_executable(quotes_foundations_probe quotes/foundations_probe.cpp)
target_link_libraries(quotes_foundations_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L2-B cluster: yield term structures (FlatForward + InterpolatedZero/
#     Forward/Discount + 3 Spreaded + Implied) ===
add_executable(cluster_l2b_probe cluster_l2b/probe.cpp)
target_link_libraries(cluster_l2b_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L2-C cluster: indexes (Euribor/USDLibor/Sofr/...) + rate helpers ===
add_executable(cluster_l2c_probe cluster_l2c/probe.cpp)
target_link_libraries(cluster_l2c_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L2-D cluster: cashflows (InterestRate / coupons / legs / aggregator) ===
add_executable(cluster_l2d_probe cluster_l2d/probe.cpp)
target_link_libraries(cluster_l2d_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L2-E cluster: volatility term structures (Black + Local, equity/FX) ===
add_executable(cluster_l2e_probe cluster_l2e/probe.cpp)
target_link_libraries(cluster_l2e_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L3-A pilot: foundations (Payoffs + BlackFormula family) ===
add_executable(l3a_foundations_probe l3a/foundations_probe.cpp)
target_link_libraries(l3a_foundations_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L3-B cluster: bond instruments + DiscountingBondEngine + BondForward ===
add_executable(cluster_l3b_probe cluster_l3b/probe.cpp)
target_link_libraries(cluster_l3b_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L3-C cluster: swaps (Vanilla/OIS/ZeroCoupon) +
#     DiscountingSwapEngine + SwapRateHelper / OISRateHelper roundtrips ===
add_executable(cluster_l3c_probe cluster_l3c/probe.cpp)
target_link_libraries(cluster_l3c_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L3-D cluster: equity options + processes (GBSM family +
#     EulerDiscretization + VanillaOption/EuropeanOption +
#     AnalyticEuropeanEngine + BinomialVanillaEngine) ===
add_executable(cluster_l3d_probe cluster_l3d/probe.cpp)
target_link_libraries(cluster_l3d_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L3-E cluster: forwards + FRAs (Forward + FxForward +
#     ForwardRateAgreement + DiscountingFwdEngine + FraRateHelper indexed) ===
add_executable(cluster_l3e_probe cluster_l3e/probe.cpp)
target_link_libraries(cluster_l3e_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L4-A pilot: foundations (LevenbergMarquardt + Simplex closing
#     Phase 1 optimizer carry-overs, Parameter family round-trips, and
#     NoConstraint/PositiveConstraint transforms) ===
add_executable(l4a_foundations_probe l4a/foundations_probe.cpp)
target_link_libraries(l4a_foundations_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L4-B cluster: 1-factor short-rate models (Vasicek, HullWhite,
#     CoxIngersollRoss, ExtendedCoxIngersollRoss) over OrnsteinUhlenbeck
#     + CoxIngersollRoss processes, plus HullWhite::convexityBias. ===
add_executable(cluster_l4b_probe cluster_l4b/probe.cpp)
target_link_libraries(cluster_l4b_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L4-C: HestonProcess + HestonModel + AnalyticHestonEngine
#     + BatesProcess + BatesModel + HestonModelHelper ===
add_executable(cluster_l4c_probe cluster_l4c/probe.cpp)
target_link_libraries(cluster_l4c_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L4-D cluster: G2/G2Forward/HullWhiteForward/OU/CIR processes +
#     G2 two-additive-factor Gaussian short-rate model + G2.swaption ===
add_executable(cluster_l4d_probe cluster_l4d/probe.cpp)
target_link_libraries(cluster_l4d_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L4-E cluster: swaption + capfloor instruments + helpers +
#     analytic engines (Black/Bachelier/Jamshidian/G2 swaption;
#     Black/Bachelier/AnalyticCapFloor capfloor) ===
add_executable(cluster_l4e_probe cluster_l4e/probe.cpp)
target_link_libraries(cluster_l4e_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L5-A pilot: foundations (Phase 1 carry-overs SobolRsg /
#     Burley2020SobolRsg / GammaFunction / AkimaCubicInterpolation,
#     plus the tree/lattice + DiscretizedAsset base hierarchies and
#     methods/protocols.py used by lattices and MC/FD engines.) ===
add_executable(l5a_foundations_probe l5a/foundations_probe.cpp)
target_link_libraries(l5a_foundations_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L5-B cluster: concrete trees (Binomial / Trinomial),
#     TreeLattice1D + BlackScholesLattice, DiscretizedSwap /
#     DiscretizedSwaption / DiscretizedCapFloor, TreeSwaptionEngine +
#     TreeCapFloorEngine, BlackKarasinski model + ShortRateModel.tree() ===
add_executable(cluster_l5b_probe cluster_l5b/probe.cpp)
target_link_libraries(cluster_l5b_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L5-C cluster: Monte Carlo framework (Path / MultiPath / Brownian
#     bridge / PathGenerator / McSimulation) + simple MC engines
#     (MCEuropeanEngine + MCDiscreteArithmeticAPEngine with geometric
#     control variate via AnalyticDiscreteGeometricAveragePriceAsianEngine). ===
add_executable(cluster_l5c_probe cluster_l5c/probe.cpp)
target_link_libraries(cluster_l5c_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L5-D cluster: 1-D Finite-Difference Black-Scholes framework +
#     FdBlackScholesVanillaEngine (closes the Phase 3 carve-out for
#     VanillaOption::impliedVolatility on American options). ===
add_executable(cluster_l5d_probe cluster_l5d/probe.cpp)
target_link_libraries(cluster_l5d_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L5-E cluster: exotic instruments + analytic engines
#     (asian/barrier/basket/lookback closed-form pricing). ===
add_executable(cluster_l5e_probe cluster_l5e/probe.cpp)
target_link_libraries(cluster_l5e_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L6-A cluster: LongstaffSchwartz American MC closure
#     (LsmBasisSystem + LongstaffSchwartzPathPricer + MCAmericanEngine). ===
add_executable(cluster_l6a_probe cluster_l6a/probe.cpp)
target_link_libraries(cluster_l6a_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L6-B cluster: BatesEngine (analytic Bates jump-diffusion engine
#     via the AnalyticHestonEngine add_on_term hook). ===
add_executable(cluster_l6b_probe cluster_l6b/probe.cpp)
target_link_libraries(cluster_l6b_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L6-C cluster: DoubleBarrierOption + AnalyticDoubleBarrierEngine
#     (Ikeda-Kunitomo 1992 closed-form series for KnockIn/KnockOut). ===
add_executable(cluster_l6c_probe cluster_l6c/probe.cpp)
target_link_libraries(cluster_l6c_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L7-A cluster: inflation foundations (region indexes + seasonality
#     + inflation-period helper for the Phase 7 inflation cluster). ===
add_executable(l7a_foundations_probe l7a/foundations_probe.cpp)
target_link_libraries(l7a_foundations_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L7-B cluster: inflation curves + bootstrap helpers (interpolated
#     zero/yoy curves + piecewise bootstrap roundtrip from ZCIIS helpers). ===
add_executable(cluster_l7b_probe cluster_l7b/probe.cpp)
target_link_libraries(cluster_l7b_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L7-C cluster: inflation cashflows + pricers (InflationCoupon,
#     ZeroInflationCashFlow, CPICashFlow, CPICoupon, YoYInflationCoupon,
#     CappedFloored* variants, InflationCouponPricer, CPICouponPricer,
#     YoYInflationCouponPricer + Black/Bachelier variants). ===
add_executable(cluster_l7c_probe cluster_l7c/probe.cpp)
target_link_libraries(cluster_l7c_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L7-D cluster: inflation instruments + vol surfaces + YoY cap/floor
#     engines (ZCIIS / YYIIS / CPISwap / YoYInflationCapFloor + CPI/YoY
#     vol surface abstracts + Constant variants + Bachelier/Black/UnitDisplaced
#     YoY cap/floor engines). ===
add_executable(cluster_l7d_probe cluster_l7d/probe.cpp)
target_link_libraries(cluster_l7d_probe PRIVATE ${QUANTLIB_LIBRARY})

# === callable bonds, cat bonds and CreditRisk+ ===
add_executable(cluster_w8b_probe cluster_w8b/probe.cpp)
target_link_libraries(cluster_w8b_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(cluster_w8b_creditriskplus_probe cluster_w8b_creditriskplus/probe.cpp)
target_link_libraries(cluster_w8b_creditriskplus_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L8-B cluster: credit cluster — default-probability term structures
#     (FlatHazardRate + InterpolatedSurvivalProbability/HazardRate/DefaultDensity
#     curves + abstracts) + Claim + CreditDefaultSwap + MidPoint/Integral
#     CDS engines. ===
add_executable(cluster_l8b_probe cluster_l8b/probe.cpp)
target_link_libraries(cluster_l8b_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L8-C cluster: capfloor + optionlet + swaption vol surfaces
#     (CapFloorTermVolatilityStructure family + OptionletVolatilityStructure
#     family + OptionletStripper1 + SwaptionVolatilityStructure family
#     + SwaptionVolatilityMatrix). ===
add_executable(cluster_l8c_probe cluster_l8c/probe.cpp)
target_link_libraries(cluster_l8c_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L9-A cluster: cubic + bicubic interpolators
#     (CubicNaturalSpline + MonotonicCubicNaturalSpline + BicubicSpline —
#     closes the L1-E carve-out for cubic-family interpolators). ===
add_executable(cluster_l9a_probe cluster_l9a/probe.cpp)
target_link_libraries(cluster_l9a_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L9-B cluster: post-L8 ergonomics — IsdaCdsEngine + implied_hazard_rate
#     + conventional_spread + PiecewiseYieldCurve + yield traits +
#     PiecewiseDefaultCurve bootstrap wiring + MakeCDS factory. ===
add_executable(cluster_l9b_probe cluster_l9b/probe.cpp)
target_link_libraries(cluster_l9b_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L9-C cluster: SABR formula + smile sections + swaption vol cube
#     (sabrVolatility + SabrSmileSection + InterpolatedSmileSection +
#     SpreadedSmileSection + SabrSwaptionVolatilityCube). ===
add_executable(cluster_l9c_probe cluster_l9c/probe.cpp)
target_link_libraries(cluster_l9c_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L10-A cluster: vol surface tail (Atm / AtmAdjusted / Kahale /
#     SabrInterpolated smile sections + OptionletStripper2 +
#     SabrInterpolation Halton multi-start). ===
add_executable(cluster_l10a_probe cluster_l10a/probe.cpp)
target_link_libraries(cluster_l10a_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L10-B cluster: Gaussian1d short-rate cluster — Gaussian1dModel
#     abstract + GSR concrete + Gaussian1dSwaptionVolatility (model +
#     GsrProcess via gsrprocesscore + swaption-vol back-out via Newton
#     inversion of the Gaussian1dSwaptionEngine NPV). ===
add_executable(cluster_l10b_probe cluster_l10b/probe.cpp)
target_link_libraries(cluster_l10b_probe PRIVATE ${QUANTLIB_LIBRARY})

# === L10-C cluster: interpolator tail + ZABR family
#     (HymanFilteredCubic + ChebyshevInterpolation + MultiCubicSpline +
#     AbcdInterpolation + zabr_volatility + ZabrSmileSection). ===
add_executable(cluster_l10c_probe cluster_l10c/probe.cpp)
target_link_libraries(cluster_l10c_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W1-B cluster: Gaussian1d engines (Gaussian1dCapFloorEngine +
#     Gaussian1dFloatFloatSwaptionEngine +
#     Gaussian1dNonstandardSwaptionEngine). ===
add_executable(cluster_w1b_probe cluster_w1b/probe.cpp)
target_link_libraries(cluster_w1b_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W1-C cluster: Bates variant models + analytic engines
#     (BatesDetJumpModel + BatesDoubleExpModel + BatesDoubleExpDetJumpModel +
#     AnalyticBatesDetJumpEngine + AnalyticBatesDoubleExpEngine +
#     AnalyticBatesDoubleExpDetJumpEngine). ===
add_executable(cluster_w1c_probe cluster_w1c/probe.cpp)
target_link_libraries(cluster_w1c_probe PRIVATE ${QUANTLIB_LIBRARY})

# === Phase 11 W1-D cluster: Heston SLV + GjrGarch + time-dep Heston
#     (GJRGARCHProcess + GJRGARCHModel + AnalyticGJRGARCHEngine +
#     PiecewiseTimeDependentHestonModel + AnalyticPTDHestonEngine).
#     Batch C HestonSlvFdmModel + batch D HestonSlvMcModel land as
#     structural scaffolds; their full Fokker-Planck FDM / bucketed-MC
#     calibration is documented as a Phase-11 W5 follow-up. ===
add_executable(cluster_w1d_probe cluster_w1d/probe.cpp)
target_link_libraries(cluster_w1d_probe PRIVATE ${QUANTLIB_LIBRARY})

# === Phase 11 W2-A cluster: ZABR fitter + smile composition +
#     XABR/ZABR swaption volatility cube generalization
#     (ZabrInterpolation + ZabrInterpolatedSmileSection +
#     XabrSwaptionVolatilityCube + ZabrSwaptionVolatilityCube). ===
add_executable(cluster_w2a_probe cluster_w2a/probe.cpp)
target_link_libraries(cluster_w2a_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W1-A cluster: MarkovFunctional model + adapter process
#     (Gaussian1dGsrProcess wrapper + MarkovFunctional swaption-strip
#     calibration + numeraire tabulation + zerobondImpl/numeraireImpl). ===
add_executable(cluster_w1a_probe cluster_w1a/probe.cpp)
target_link_libraries(cluster_w1a_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W2-B cluster: ConvexMonotoneInterpolation + AbcdCalibration +
#     KahaleSmileSection.core_smile deep-iter (Phase 11 W2-B). ===
add_executable(cluster_w2b_probe cluster_w2b/probe.cpp)
target_link_libraries(cluster_w2b_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W3-A pilot: experimental/credit foundation types — DefaultType +
#     AtomicDefault + Restructuring + DefaultEvent + DefaultProbKey +
#     Issuer + Pool + RecoveryRateQuote + ConstantRecoveryModel +
#     LossDist family + Distribution + Loss. Foundation for W3-B/C/D. ===
add_executable(cluster_w3a_probe cluster_w3a/probe.cpp)
target_link_libraries(cluster_w3a_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W3-B cluster: copulas (OneFactorGaussian/StudentCopula) + correlation
#     (Correlation/Base/Compound structures) + latent models (Constant/
#     Spot/RandomDefault/RandomLoss) + DefaultLossModel + 5 concrete loss
#     models (GaussianLHP / Binomial / Recursive / Saddlepoint). ===
add_executable(cluster_w3b_probe cluster_w3b/probe.cpp)
target_link_libraries(cluster_w3b_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W3-C cluster: hazard-rate specialty curves + CDO + tranche + Basket
#     (FactorSpreadedHazardRateCurve + SpreadedHazardRateCurve + Basket +
#     SyntheticCDO + IntegralCDOEngine + MidPointCDOEngine driven by
#     GaussianLHPLossModel). ===
add_executable(cluster_w3c_probe cluster_w3c/probe.cpp)
target_link_libraries(cluster_w3c_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W3-D cluster: NthToDefault + IntegralNTDEngine + CdsOption +
#     BlackCDSOptionEngine + RandomDefaultModel + RiskyAssetSwap +
#     RiskyAssetSwapOption. NTD-basket + CDS-option + asset-swap-option
#     family. Depends on W3-A pilot (Pool/Issuer/DefaultProbKey),
#     and probes Basket/OneFactorGaussianCopula directly from C++. ===
add_executable(cluster_w3d_probe cluster_w3d/probe.cpp)
target_link_libraries(cluster_w3d_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W4-A cluster: multi-asset exotic options — HimalayaOption /
#     EverestOption / PagodaOption with MC engines (PseudoRandom,
#     fixed seed + samples), plus TwoAssetBarrierOption + TwoAsset
#     CorrelationOption with their analytic engines (Heynen-Kat
#     barrier + Zhang correlation). ===
add_executable(cluster_w4a_probe cluster_w4a/probe.cpp)
target_link_libraries(cluster_w4a_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W4-B cluster: compound + chooser + extensible options +
#     Kirk spread engine + AnalyticPdfHeston + continuous Asian
#     Levy/Vecer engines. Closed-form exotic options under BSM and
#     PDF-/PDE-based engines under Heston and Asian PDE. ===
add_executable(cluster_w4b_probe cluster_w4b/probe.cpp)
target_link_libraries(cluster_w4b_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W4-C cluster: barrier specialties + variance options.
#     PartialTimeBarrierOption + AnalyticPartialTimeBarrierOptionEngine
#     (Heynen-Kat 1994); BinomialDoubleBarrierEngine[CRR] cross-checked
#     against AnalyticDoubleBarrierEngine (Ikeda-Kunitomo); SoftBarrier
#     option + AnalyticSoftBarrierEngine (Hart-Ross 1994); VarianceOption
#     + IntegralHestonVarianceOptionEngine (Bailey-Swarztrauber
#     oscillatory integral). ===
add_executable(cluster_w4c_probe cluster_w4c/probe.cpp)
target_link_libraries(cluster_w4c_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W5-A cluster: ExtOU + Kluge process FD infrastructure.
#     Glued1dMesher; FdmExtendedOrnsteinUhlenbeckOp; FdmExtOUJumpOp;
#     FdmKlugeExtOUOp; FdmExtOUJumpSolver; FdmKlugeExtOUSolver;
#     FdmSimple2dExtOUSolver; FdmSimple3dExtOUJumpSolver;
#     FdmExpExtOUInnerValueCalculator; FdmSpreadPayoffInnerValue. ===
add_executable(cluster_w5a_probe cluster_w5a/probe.cpp)
target_link_libraries(cluster_w5a_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W5-B cluster: VPP option + storage/swing FD engine scaffold.
#     VanillaVPPOption + FdmVPPStepCondition family +
#     FdmVPPStepConditionFactory + DynProgVPPIntrinsicValueEngine
#     (closed-form DP NPV against testVPPIntrinsicValue references).
#     FD storage/swing/VPP engines under Kluge+ExtOU are scaffolded
#     structurally (process side stubbed via Protocol) — full pricing
#     is deferred until the ExtOU/Kluge FD operator cluster lands. ===
add_executable(cluster_w5b_probe cluster_w5b/probe.cpp)
target_link_libraries(cluster_w5b_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W5-C cluster: experimental FD operators + OU vanilla engine +
#     inner-value calculators. FdmZabrOp, FdmDupire1dOp,
#     FdmOrnsteinUhlenbeckOp, FdOrnsteinUhlenbeckVanillaEngine,
#     FdmExtOUJumpModelInnerValue. ===
add_executable(cluster_w5c_probe cluster_w5c/probe.cpp)
target_link_libraries(cluster_w5c_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W6-A cluster: NoArbSABR (Doust 2012) + SVI (Gatheral) smile
#     families. SviSmileSection + sviTotalVariance; NoArbSabrModel
#     (absorption-probability no-arb SABR) + D0Interpolator;
#     NoArbSabrSmileSection. The probe also serializes the 1,209,600-
#     entry absorption-probability table (QuantLib::detail::sabrabsprob)
#     to a uint32 binary blob for the Python data asset. ===
add_executable(cluster_w6a_probe cluster_w6a/probe.cpp)
target_link_libraries(cluster_w6a_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W6-B cluster: experimental volatility surfaces.
#     ExtendedBlackVarianceCurve / ExtendedBlackVarianceSurface
#     (Quote-backed Black variance term structures); AbcdAtmVolCurve
#     (Abcd-parametric ATM IR vol curve, k-adjusted fit reproduces
#     input ATM vols); SabrVolSurface (interpolated SABR vol surface
#     from market vol spreads over an InterestRateVolSurface base).
#     Abstract bases (BlackVolSurface, BlackAtmVolCurve,
#     EquityFXVolSurface, InterestRateVolSurface, VolatilityCube) are
#     smoke-tested via minimal Python concretes — no C++ probe.
#     NOTE: ExtendedBlackVarianceSurface aborts on construction in
#     v1.42.1 (OOB in setVariances()); its reference values are computed
#     inline with the documented-correct variance grid + Bilinear. ===
add_executable(cluster_w6b_probe cluster_w6b/probe.cpp)
target_link_libraries(cluster_w6b_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W6-C cluster: experimental math foundations. ConvolvedStudentT,
#     GaussNonCentralChiSquaredPolynomial, moorePenroseInverse,
#     GaussianQuadMultidimIntegrator, MultidimIntegral, piecewise
#     function/integral, Gaussian/T copula policies, LatentModel,
#     laplaceInterpolation, PolarStudentTRng. ===
add_executable(cluster_w6c_probe cluster_w6c/probe.cpp)
target_link_libraries(cluster_w6c_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W6-D cluster: experimental heuristic optimizers + RNG.
#     ZigguratRng (EXACT-tier first-N draw stream + LOOSE statistical
#     moments); LevyFlightDistribution (pdf + inverse-transform variate);
#     IsotropicRandomWalk (deterministic MT-driven spherical step);
#     ParticleSwarmOptimization / FireflyAlgorithm /
#     HybridSimulatedAnnealing (analytic test-function global optima,
#     LOOSE region-convergence contract). ===
add_executable(cluster_w6d_probe cluster_w6d/probe.cpp)
target_link_libraries(cluster_w6d_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W7-B cluster: commodity foundation types + units of measure.
#     UnitOfMeasure + petroleum UOM concretes + UnitOfMeasureConversion +
#     UnitOfMeasureConversionManager (singleton conversion registry) +
#     CommodityType (flyweight) + Quantity (typed commodity amount with
#     UOM-converting arithmetic) + PricingPeriod + CommodityPricingHelper.
#     Probes known petroleum conversion factors, Quantity arithmetic
#     (same-UOM + cross-UOM AutomatedConversion), and accessor round-trips. ===
add_executable(cluster_w7b_probe cluster_w7b/probe.cpp)
target_link_libraries(cluster_w7b_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W7-A cluster: experimental processes + variance-gamma.
#     ExtendedBlackScholesMertonProcess (selectable Euler/Milstein/
#     PredictorCorrector evol-discretization; Euler evolve matches the
#     plain GBSM Euler evolve); GemanRoncoroniProcess (energy spot-price
#     process: drift/diffusion/stdDeviation + deterministic jump-driven
#     evolve via supplied Array du); VarianceGammaProcess accessors;
#     VarianceGammaEngine (Madan-Carr-Chang integral) European call/put
#     NPV; FFTVanillaEngine (Carr-Madan FFT) vs AnalyticEuropeanEngine;
#     FFTVarianceGammaEngine vs the analytic VG engine. ===
add_executable(cluster_w7a_probe cluster_w7a/probe.cpp)
target_link_libraries(cluster_w7a_probe PRIVATE ${QUANTLIB_LIBRARY})

# === cluster_w7c: commodity index/curve/cashflow + energy instruments —
#     CommodityCurve (forward-flat price curve) + CommodityIndex (history +
#     forward curve) + CommodityCashFlow (Money amount) + EnergyFuture +
#     EnergyVanillaSwap. Probes interpolated forward prices, past fixings,
#     and the canonical energy future / vanilla-swap NPVs. ===
add_executable(cluster_w7c_probe cluster_w7c/probe.cpp)
target_link_libraries(cluster_w7c_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W7-D cluster: experimental inflation — YoY optionlet stripping +
#     CPI/YoY cap-floor price surfaces. Polynomial2DSpline;
#     Interpolated{CPI,YoY}CapFloorTermPriceSurface;
#     InterpolatingCPICapFloorEngine; InterpolatedYoYOptionletStripper +
#     KInterpolatedYoYOptionletVolatilitySurface. ===
add_executable(cluster_w7d_probe cluster_w7d/probe.cpp)
target_link_libraries(cluster_w7d_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W8-A cluster: CMS-spread index + irregular swaptions + basis-model
#     (tenor-rescaled) volatility term structures. SwapSpreadIndex
#     (gearing1*fix1 + gearing2*fix2); IrregularSwap NPV (step-down notional);
#     HaganIrregularSwaptionEngine NPV (Hagan linear-TSR super-replication);
#     TenorSwaptionVTS + TenorOptionletVTS volatility rescaling;
#     SwaptionCashFlows annuity/float/fixed weight decomposition.
#     NOTE: LognormalCmsSpreadPricer + CappedFlooredCmsSpreadCoupon +
#     DigitalCmsSpreadCoupon + StrippedCappedFlooredCoupon are deferred
#     (they need the not-ported CmsCoupon/CmsCouponPricer + CappedFlooredCoupon
#     + DigitalCoupon foundations), so they are not probed. ===
add_executable(cluster_w8a_probe cluster_w8a/probe.cpp)
target_link_libraries(cluster_w8a_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W8-C cluster: FX delta-vol + VannaVolga + Heston Asian/forward.
#     BlackDeltaCalculator (strikeFromDelta round-trip + atmStrike for
#     Fwd/Spot/PaSpot conventions); VannaVolgaBarrierEngine (canonical
#     FX single-barrier values, adaptVanDelta=true); VannaVolga double-
#     barrier engine (KnockOut/KnockIn over AnalyticDoubleBarrierEngine);
#     AnalyticContinuous/DiscreteGeometricAveragePriceAsianHestonEngine
#     (Kim-Wee CF integration); AnalyticHestonForwardEuropeanEngine
#     (Kruse forward-start). ===
add_executable(cluster_w8c_probe cluster_w8c/probe.cpp)
target_link_libraries(cluster_w8c_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W8-D cluster: CLV models + generalized short-rate + basis/xccy
#     rate helpers. GeneralizedOrnsteinUhlenbeckProcess; GeneralizedHullWhite;
#     NormalCLVModel; SquareRootCLVModel; GBSMRNDCalculator;
#     IborIborBasisSwapRateHelper / OvernightIborBasisSwapRateHelper;
#     ConstNotional/MtM CrossCurrencyBasisSwapRateHelper +
#     ConstNotionalCrossCurrencySwapRateHelper. ===
add_executable(cluster_w8d_probe cluster_w8d/probe.cpp)
target_link_libraries(cluster_w8d_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W9-A cluster (PILOT): MarketModels (LIBOR Market Model / BGM) core —
#     abstract spine + curve-state geometry + swap<->forward mappings +
#     numeraire discounters + grid utilities. mergeTimes / isInSubset;
#     EvolutionDescription (default evolutionTimes + firstAliveRate);
#     LMMCurveState / CMSwapCurveState / CoterminalSwapCurveState discounting
#     algebra; SwapForwardMappings::coterminalSwapForwardJacobian;
#     MarketModelDiscounter.numeraireBonds. ===
add_executable(cluster_w9a_probe cluster_w9a/probe.cpp)
target_link_libraries(cluster_w9a_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W9-B cluster: MarketModels correlations + drift calculators +
#     historical-analysis enabler. exponentialCorrelations (closed-form);
#     TimeHomogeneousForwardCorrelation::evolvedMatrices (lower-right-shifted
#     family); ExponentialForwardCorrelation (gamma=1 evolved + gamma!=1
#     midpoint); CotSwapFromFwdCorrelation (Z C Z^T corr with expired-rate
#     zeroing). LMM / LMMNormal / SMM / CMSMM drift calculators (Joshi 2003
#     reduced-factor drift; pure linear algebra). SequenceStatistics
#     covariance/correlation (multi-dim moment + outer-product accumulation),
#     the enabler for historicalRatesAnalysis / HistoricalForwardRatesAnalysis. ===
add_executable(cluster_w9b_probe cluster_w9b/probe.cpp)
target_link_libraries(cluster_w9b_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W9-C cluster: MarketModels Brownian generators + accounting/greek
#     engines. MTBrownianGenerator (nextPath/nextStep over the bit-identical
#     MT uniform stream + inverse-cumulative normal); SobolBrownianGenerator
#     orderedIndices (Factors/Steps/Diagonal fill schema) + the transform()
#     Brownian-bridge test interface on a fixed variate matrix;
#     AccountingEngine (discounted cash-flow accumulation over a deterministic
#     stub evolver + stub MultiProduct, terminal numeraire); ProxyGreekEngine
#     original-evolver leg (singlePathValues). PathwiseAccountingEngine is not
#     probed (its ctor needs a concrete LogNormalFwdRateEuler from W10). ===
add_executable(cluster_w9c_probe cluster_w9c/probe.cpp)
target_link_libraries(cluster_w9c_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W10-A cluster: MarketModels concrete volatility models. FlatVol
#     (flat-per-rate vol; per-step covariance via flatVolCovariance integral
#     weighted by a PiecewiseConstantCorrelation, then rankReducedSqrt spectral
#     pseudo-sqrt); AbcdVol (Rebonato abcd vol via AbcdFunction.covariance);
#     PiecewiseConstantAbcdVariance (abcd variance integral per reset rate);
#     PseudoRootFacade (wrap pseudo-roots as a MarketModel);
#     FwdToCotSwapAdapter / CotSwapToFwdAdapter (Z-matrix swap<->forward
#     pseudo-root re-expression + round-trip). The covariance B@B^T is probed
#     (TIGHT) rather than the raw pseudo-root, which is only unique up to an
#     orthogonal rotation / sign in the spectral decomposition. ===
add_executable(cluster_w10a_probe cluster_w10a/probe.cpp)
target_link_libraries(cluster_w10a_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W10-B cluster: MarketModels (BGM) forward-/swap-rate evolvers.
#     LMM forward-rate evolvers (Pc / Euler / Ipc / Balland / iBalland),
#     NormalFwdRatePc, LogNormalCotSwapRatePc, LogNormalCmSwapRatePc,
#     SVDDFwdRatePc, and the SquareRootAndersen QE vol process. Every evolver is
#     driven by MTBrownianGeneratorFactory, whose Gaussian stream pquantlib
#     ports bit-identically, so the evolved rates cross-validate TIGHT (the
#     full RNG -> drift -> diffusion pipeline, not just the algebra). MT is used
#     rather than Sobol because Sobol's stream diverges from C++ beyond ~2
#     factors (W9-C finding). ===
add_executable(cluster_w10b_probe cluster_w10b/probe.cpp)
target_link_libraries(cluster_w10b_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W10-C cluster: MarketModels caplet / coterminal-swaption CALIBRATION.
#     AlphaForm concretes (AlphaFormInverseLinear 1/(1+a*t);
#     AlphaFormLinearHyperbolic sqrt(1+a*t*(atan(a*t)-pi/2))); AlphaFinder
#     (Joshi 2007 alpha-form root-find — Bisection on quadratic.valueAtTurningPoint
#     for solve(); golden-section Minimize on homogeneity-failure for
#     solveWithMaxHomogeneity()); SphereCylinderOptimizer (the inner max-
#     homogeneity solver — sphere ∩ vertical-cylinder closest-point via Brent
#     golden-section minimize); CTSMMCapletMaxHomogeneityCalibration.calibrate
#     (the canonical marketmodel.cpp coterminal-swap-market-model caplet
#     calibration — singleRateClosestPointFinder over BasisIncompleteOrdered +
#     SphereCylinderOptimizer per rate, iterated to match caplet vols while
#     keeping perfect swaption fit); CTSMMCapletOriginalCalibration.calibrate
#     (Joshi-original joint caplet+swaption alpha-rescaled quadratic per-rate
#     fit). PseudoRootFacade.from_calibrator consumes the CTSMMCapletCalibration
#     base. ===
add_executable(cluster_w10c_probe cluster_w10c/probe.cpp)
target_link_libraries(cluster_w10c_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W11-A cluster: MarketModels (BGM) MultiProduct framework + core products.
#     The LAST marketmodels wave. Composite framework (MultiProductMultiStep/
#     OneStep, MarketModelComposite + MultiProductComposite, SingleProductComposite,
#     CallSpecifiedMultiProduct, ExerciseAdapter, MarketModelCashRebate) + core
#     concrete products (MultiStepNothing/Forwards/Optionlets/Swap/CoterminalSwaps/
#     CoterminalSwaptions, OneStepForwards/Optionlets). The CANONICAL BGM
#     end-to-end test reproduces marketmodel.cpp testMultiStepForwardsAndOptionlets:
#     AccountingEngine(LogNormalFwdRatePc(FlatVol)) over a MultiProductComposite
#     (forwards + optionlets) reproduces the closed-form Black FRA + caplet prices
#     (emitted here EXACT; the MC comparison is the C++ 2.5-standard-error band).
#     Per-product nextTimeStep cash-flow generation on a flat-forward LMMCurveState
#     and the CashRebate one-shot are probed TIGHT. ===
add_executable(cluster_w11a_probe cluster_w11a/probe.cpp)
target_link_libraries(cluster_w11a_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W11-B cluster: MarketModels (BGM) remaining products + pathwise
#     (Greeks-aware) products. Remaining multistep/onestep products
#     (MultiStepCoinitialSwaps/Ratchet/InverseFloater/Tarn/Swaption/
#     PeriodCapletSwaptions, OneStepCoinitialSwaps/CoterminalSwaps) +
#     pathwise products (MarketModelPathwiseMultiCaplet/DeflatedCaplet,
#     MarketModelPathwiseSwap, MarketModelPathwiseCoterminalSwaptionsDeflated
#     + its numerical-FD twin, MarketModelPathwiseInverseFloater,
#     MarketModelPathwiseCashRebate, MultiProductPathwiseWrapper).
#     Per-product nextTimeStep cash-flow generation on a flat-forward
#     LMMCurveState is probed TIGHT; the Tarn/Ratchet path-dependent
#     accumulation is probed over a deterministic step sequence; pathwise
#     products' amount[] (value + per-rate derivatives) are probed TIGHT, with
#     the analytic swaption deltas cross-checked against the numerical-FD twin. ===
add_executable(cluster_w11b_probe cluster_w11b/probe.cpp)
target_link_libraries(cluster_w11b_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W11-C: MarketModels (BGM) callability — exercise values + basis systems
#     + swap-rate trigger. NothingExerciseValue / BermudanSwaptionExerciseValue
#     .value, SwapBasisSystem / SwapForwardBasisSystem .values, and
#     SwapRateTrigger.exercise logic on a flat-forward LMMCurveState are probed
#     TIGHT. The canonical Bermudan-swaption MC test is structurally
#     self-validating (no reference). ===
add_executable(cluster_w11c_probe cluster_w11c/probe.cpp)
target_link_libraries(cluster_w11c_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W11-D cluster: MarketModels (BGM) pathwise-greeks Jacobians.
#     RatePseudoRootJacobian / RatePseudoRootJacobianAllElements (the analytic
#     dRate/dPseudoRoot one-step log-Euler Jacobian — GG paper page 95 "B"),
#     cross-checked against RatePseudoRootJacobianNumerical (finite-difference
#     bump of the same one-step evolution); SwaptionPseudoDerivative
#     (d swaption variance/impliedVol / d pseudoRoot on a coterminal swaption);
#     CapPseudoDerivative (d cap price/impliedVol / d pseudoRoot, cap implied
#     vol via a Brent solve over sum-of-caplet Black prices); VegaBumpCluster /
#     VegaBumpCollection (deterministic pseudo-root-element clustering schema —
#     doesIntersect/isCompatible/isFull/isNonOverlapping/isSensible);
#     VolatilityBumpInstrumentJacobian (instrument-level vega-bump Jacobian +
#     0.01v/<v,v> one-percent bumps) + OrthogonalizedBumpFinder (the
#     orthogonalised pseudo-root bump directions consumed by
#     PathwiseVegasAccountingEngine). Deterministic FlatVol(6 rates, 3 factors,
#     semiannual, exponential correlation). Linear-algebra Jacobians TIGHT;
#     analytic-vs-numerical and orthogonalised-bump reconstruction LOOSE. ===
add_executable(cluster_w11d_probe cluster_w11d/probe.cpp)
target_link_libraries(cluster_w11d_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W12-A cluster: CMS coupons + GFunction/Hagan (Conundrum) replication
#     pricers + LognormalCmsSpreadPricer. The core ql/cashflows/ CMS-coupon
#     family W8-A deferred — a genuine gap. GFunctionStandard closed-form
#     value/derivatives and the ConundrumIntegrand value are probed TIGHT;
#     AnalyticHaganPricer convexity-adjusted CMS coupon rates (Standard /
#     ExactYield / ParallelShifts / NonParallelShifts) on a flat 5% curve +
#     constant lognormal swaption vol, NumericHaganPricer-vs-Analytic
#     agreement (the canonical cms.cpp testFairRate 2e-4 equivalence), and the
#     LognormalCmsSpreadPricer CMS-spread coupon rate at known correlation are
#     probed LOOSE (static replication / bivariate-lognormal integration). ===
add_executable(cluster_w12a_probe cluster_w12a/probe.cpp)
target_link_libraries(cluster_w12a_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W12-C cluster: core ql/cashflows gap-fill — dividends + average-BMA
#     coupon + equity (quanto) cashflow + overnight-indexed coupon pricers.
#     FixedDividend / FractionalDividend amount() + amount(underlying) +
#     DividendVector (EXACT/TIGHT); AverageBMACoupon rate via the built-in
#     AverageBMACouponPricer over a fully-known weekly-Wednesday BMA fixing
#     history — calendar-day-weighted average (LOOSE); EquityQuantoCashFlowPricer
#     quanto-adjusted growth amount on a flat-curve flat-vol EquityIndex
#     (LOOSE); CompoundingOvernightIndexedCouponPricer and
#     ArithmeticAveragedOvernightIndexedCouponPricer coupon rate over a fully
#     known overnight (Sofr) fixing history — deterministic compounding /
#     averaging, no forward curve (TIGHT). ===
add_executable(cluster_w12c_probe cluster_w12c/probe.cpp)
target_link_libraries(cluster_w12c_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W12-B cluster: core ql/cashflows gap-fill — capped/floored + digital
#     coupon families that L2-D deferred. CappedFlooredIborCoupon.rate() with a
#     cap / floor / collar (Black-vol-adjusted swaplet via BlackIborCouponPricer
#     + ConstantOptionletVolatility on the canonical digitalcoupon.cpp setup —
#     Euribor6M / flat 5% / fixingDays 2 / 10Y-forward coupon) is LOOSE;
#     effectiveCap/effectiveFloor ((strike-spread)/gearing) TIGHT. DigitalCoupon
#     callOptionRate/putOptionRate via call/put-spread replication at a small
#     gap (LOOSE — replication ≈ Cox-Rubinstein asset-or-nothing) plus
#     Central/Sub/Super replication-type rates and a cash-or-nothing call.
#     StrippedCappedFlooredCoupon.rate() = the extracted caplet/floorlet
#     optionality value, cross-checked against the underlying
#     CappedFlooredCoupon's swaplet - underlying.rate() identity (TIGHT).
#     CappedFlooredCmsCoupon uncapped degenerates to the AnalyticHaganPricer
#     CMS swaplet rate (LOOSE — Hagan convexity adjustment). ===
add_executable(cluster_w12b_probe cluster_w12b/probe.cpp)
target_link_libraries(cluster_w12b_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W-S2 cluster (sibling-packages): SECONDARY economic-sanity reference for
#     the retired-API dividend-option compat layer (pquantlib-helpers).
#     DividendVanillaOption / BinomialDividendVanillaEngine /
#     BlackScholesDividendLattice do NOT exist in v1.42.1; this probe emits the
#     closed-form AnalyticDividendEuropeanEngine(process, DividendSchedule)
#     European value (+ no-dividend AnalyticEuropeanEngine context) as a LOOSE
#     ~1e-3 economic check for the compat European CRR-tree NPV. ===
add_executable(cluster_ws2_probe cluster_ws2/probe.cpp)
target_link_libraries(cluster_ws2_probe PRIVATE ${QUANTLIB_LIBRARY})

# === W-S4 cluster (sibling-packages): ConvertibleBond subsystem into pquantlib
#     CORE. PRIMARY same-method same-N cross-validation: ConvertibleFixedCouponBond
#     priced via BinomialConvertibleEngine<CoxRossRubinstein> (Tsiveriotis-Fernandes
#     credit-adjusted lattice) at a FIXED N=801. European / American /
#     American+SoftCallability+Put+FixedDividend NPVs are emitted for TIGHT
#     tree-vs-identical-tree cross-validation (no analytic convertible value
#     exists; the C++ same-engine value IS the reference). ===
add_executable(cluster_ws4_probe cluster_ws4/probe.cpp)
target_link_libraries(cluster_ws4_probe PRIVATE ${QUANTLIB_LIBRARY})

# === WS3-FD1 cluster: legacy FD linear-algebra core. TridiagonalOperator
#     (applyTo / solveFor / SOR / identity + operator algebra); BSMOperator
#     coefficient stencil rebuilt into a real TridiagonalOperator;
#     FiniteDifferenceModel + CrankNicolson<TridiagonalOperator> rollback of a
#     BSM operator over a payoff vector (deprecated old-FD-framework headers). ===
add_executable(cluster_ws3fd1_probe cluster_ws3fd1/probe.cpp)
target_link_libraries(cluster_ws3fd1_probe PRIVATE ${QUANTLIB_LIBRARY})

# v1.43 additions: the three new interest-rate indexes (NIBOR / SHIR / ZARONIA)
add_executable(v143_indexes_probe v143_indexes/probe.cpp)
target_link_libraries(v143_indexes_probe PRIVATE ${QUANTLIB_LIBRARY})

# PiecewiseBlackVarianceSurface — a Black-vol surface carrying one SmileSection
# per tenor, interpolated linearly in total variance. v1.43 added its
# smileSectionImpl override, which is what lets GaussianCopulaSpreadEngine read
# a parametric smile off a term structure.
# Emits references/v143/piecewise/black/variance/surface.json.
add_executable(v143_piecewise_black_variance_surface_probe
               v143_piecewise_black_variance_surface/probe.cpp)
target_link_libraries(v143_piecewise_black_variance_surface_probe
                      PRIVATE ${QUANTLIB_LIBRARY})

# v1.43 addition: SmileSectionRNDCalculator — Breeden-Litzenberger risk-neutral
# density / cdf / quantile implied by a SmileSection. Also the marginal engine
# behind GaussianCopulaSpreadEngine.
# Emits references/v143/smilesection/rnd.json.
add_executable(v143_smilesection_rnd_probe v143_smilesection_rnd/probe.cpp)
target_link_libraries(v143_smilesection_rnd_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_smilesection_kahale_probe v143_smilesection_kahale/probe.cpp)
target_link_libraries(v143_smilesection_kahale_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_markov_adjustments_probe v143_markov_adjustments/probe.cpp)
target_link_libraries(v143_markov_adjustments_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_markov_market_probe v143_markov_market/probe.cpp)
target_link_libraries(v143_markov_market_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_pe_markovswaption_probe v143_pe_markovswaption/probe.cpp)
target_link_libraries(v143_pe_markovswaption_probe PRIVATE ${QUANTLIB_LIBRARY})

# v1.43 additions: the two new spread-option pricing engines
#   PearsonSpreadEngine          (Pearson 1995, adaptive Gauss-Lobatto)
#   GaussianCopulaSpreadEngine   (nested Gauss-Hermite over a Gaussian copula
#                                 with SmileSectionRNDCalculator marginals)
# Emits references/v143/spread/engines.json.
add_executable(v143_spread_engines_probe v143_spread_engines/probe.cpp)
target_link_libraries(v143_spread_engines_probe PRIVATE ${QUANTLIB_LIBRARY})

# v1.43 addition: LBFGSB — the limited-memory bound-constrained quasi-Newton
# optimizer (Byrd/Lu/Nocedal/Zhu 1995). The generalized Cauchy point and the
# subspace minimization live in an anonymous namespace and cannot be probed
# directly, so coverage is layered: many distinct bound/start configurations,
# a truncated-iteration iterate trajectory (maxIterations = 3..12), and the
# full Problem::valueAndGradient evaluation trace.
add_executable(v143_lbfgsb_probe v143_lbfgsb/probe.cpp)
target_link_libraries(v143_lbfgsb_probe PRIVATE ${QUANTLIB_LIBRARY})

# v1.43 addition: FlatExtrapolator — the header-only 1-D interpolation
# decorator that clamps outside [xMin, xMax], zeroes the derivatives strictly
# outside the range, and extends the primitive linearly. Probed over three
# underlyings (natural cubic spline, not-a-knot cubic spline, linear).
add_executable(v143_flatextrapolation_probe v143_flatextrapolation/probe.cpp)
target_link_libraries(v143_flatextrapolation_probe PRIVATE ${QUANTLIB_LIBRARY})

# v1.43 addition: the constant-notional cross-currency swap family —
# ConstNotionalCrossCurrencySwap (base), ...BasisSwap (float/float),
# ...FixedVsFloatingSwap and DiscountingConstNotionalCrossCurrencySwapEngine.
# Curves, indexes and schedules are all built inline from literal tables so a
# mismatch localises to the swap/engine rather than to a shared index
# definition. Pins NPV, the seven per-leg engine outputs and every cashflow.
# Emits references/v143/xccy/swaps.json.
add_executable(v143_xccy_swaps_probe v143_xccy_swaps/probe.cpp)
target_link_libraries(v143_xccy_swaps_probe PRIVATE ${QUANTLIB_LIBRARY})

# v1.43 behavioural changes: the TrinomialTree gated dx floor and the
# G2Process / G2ForwardProcess term-structure awareness (state shifted to
# (x + phi(t), y) so state[0] + state[1] == r(t); empty handle degenerates to
# the pre-v1.43 pair of zero-mean OU processes).
# Emits references/v143/trinomial/g2process.json.
# The probe body is shared verbatim with JQuantLib's harness, which builds
# its JSON with nlohmann; only the output layer is adapted, in the local
# common.hpp shim.
add_executable(v143_trinomial_g2process_probe v143_trinomial_g2process/probe.cpp)
target_link_libraries(v143_trinomial_g2process_probe PRIVATE ${QUANTLIB_LIBRARY})

# === currencies: full ISO-4217 data sweep ===
# Every currency class in ql/currencies/{africa,america,asia,europe,oceania,
# crypto}.hpp — 111 of them — emitted with its complete Currency::Data payload
# (name, ISO code, numeric code, symbol, fraction symbol, fractions per unit,
# rounding convention, triangulation currency, minor unit codes). Pure static
# data, so this is EXACT-tier ground truth.
# Emits references/currencies/all.json.
add_executable(currencies_all_probe currencies_all/probe.cpp)
target_link_libraries(currencies_all_probe PRIVATE ${QUANTLIB_LIBRARY})

# === currencies: ExchangeRate + ExchangeRateManager behaviour ===
# Not data: direct/reversed/date-ranged/triangulated/smart-lookup branches of
# ExchangeRateManager::lookup, the four orientations of ExchangeRate::chain,
# and the two Money conversion modes those unlock. Failing branches are pinned
# as {"raises": true}.
# Emits references/currencies/exchangerate.json.
add_executable(currencies_exchangerate_probe currencies_exchangerate/probe.cpp)
target_link_libraries(currencies_exchangerate_probe PRIVATE ${QUANTLIB_LIBRARY})
# v1.43 index coverage: the ql/indexes/ibor/* families PQuantLib was missing.
# Pins wiring (name / fixing days / currency / calendar / day counter /
# convention / EOM) plus the fixing→value→maturity roll for every tenor C++
# exposes as its own subclass, and the two behavioural outliers in the batch
# (Cdi's compounded forecastFixing, CustomIborIndex's three-calendar roll).
# Emits references/v143/indexes/ibor.json.
add_executable(v143_indexes_ibor_probe v143_indexes_ibor/probe.cpp)
target_link_libraries(v143_indexes_ibor_probe PRIVATE ${QUANTLIB_LIBRARY})

# v1.43 index coverage: the ql/indexes/swap/* ISDA/IFR-fix families plus
# OvernightIndexedSwapIndex. Pins the fixed-leg tenor/convention, the
# tenor-dependent choice of underlying ibor index, and the underlying-swap
# driven maturityDate (which is not a plain tenor advance).
# Emits references/v143/indexes/swap.json.
add_executable(v143_indexes_swap_probe v143_indexes_swap/probe.cpp)
target_link_libraries(v143_indexes_swap_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_indexes_oisaveraging_probe v143_indexes_oisaveraging/probe.cpp)
target_link_libraries(v143_indexes_oisaveraging_probe PRIVATE ${QUANTLIB_LIBRARY})

# v1.43 index coverage: the ql/indexes/region.hpp hierarchy (including the
# name-only equality that lets a CustomRegion shadow a built-in) and the
# ql/indexes/inflation/* concretes. Region names feed InflationIndex::name(),
# which is the IndexManager key, so both halves are pinned.
# Emits references/v143/indexes/inflation.json.
add_executable(v143_indexes_inflation_probe v143_indexes_inflation/probe.cpp)
target_link_libraries(v143_indexes_inflation_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_indexes_yoyfixing_probe v143_indexes_yoyfixing/probe.cpp)
target_link_libraries(v143_indexes_yoyfixing_probe PRIVATE ${QUANTLIB_LIBRARY})

# v1.43 index coverage: EquityIndex (the one index in the batch with a real
# forecast rather than pure wiring) plus the Index::addFixings ordering
# guarantee — valid entries are committed before the invalid ones raise.
# Emits references/v143/indexes/equity.json.
add_executable(v143_indexes_equity_probe v143_indexes_equity/probe.cpp)
target_link_libraries(v143_indexes_equity_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_indexes_fixings_probe v143_indexes_fixings/probe.cpp)
target_link_libraries(v143_indexes_fixings_probe PRIVATE ${QUANTLIB_LIBRARY})
# === v1.43 math-subsystem coverage closure =================================
# One probe per math area. Each emits references/v143/math/<area>.json — note
# that regenerate.py turns every underscore in the target name into a
# slash, so the two interpolation areas land at v143/math/interp/{cubic,kernel}.
foreach(area
        constants
        distributions
        integrals
        interp_cubic
        interp_kernel
        levenbergmarquardt
        matrixutilities
        optimization
        randomnumbers
        statistics
        tail)
    add_executable(v143_math_${area}_probe v143_math_${area}/probe.cpp)
    target_link_libraries(v143_math_${area}_probe PRIVATE ${QUANTLIB_LIBRARY})
endforeach()

# --- merged from wave 4 (termstructures) ---
add_executable(v143_ts_cdshelper_probe v143_ts_cdshelper/probe.cpp)
target_link_libraries(v143_ts_cdshelper_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_cmscalibration_probe v143_ts_cmscalibration/probe.cpp)
target_link_libraries(v143_ts_cmscalibration_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_swaphelper_probe v143_ts_swaphelper/probe.cpp)
target_link_libraries(v143_ts_swaphelper_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_abcdfit_probe v143_ts_abcdfit/probe.cpp)
target_link_libraries(v143_ts_abcdfit_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_abcdatmvolcurve_probe v143_ts_abcdatmvolcurve/probe.cpp)
target_link_libraries(v143_ts_abcdatmvolcurve_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_sabrformula_probe v143_ts_sabrformula/probe.cpp)
target_link_libraries(v143_ts_sabrformula_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_math_xabrfit_probe v143_math_xabrfit/probe.cpp)
target_link_libraries(v143_math_xabrfit_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_piecewiselazy_probe v143_ts_piecewiselazy/probe.cpp)
target_link_libraries(v143_ts_piecewiselazy_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_movingflatforward_probe v143_ts_movingflatforward/probe.cpp)
target_link_libraries(v143_ts_movingflatforward_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_movinghelpers_probe v143_ts_movinghelpers/probe.cpp)
target_link_libraries(v143_ts_movinghelpers_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_yoyswaphelper_probe v143_ts_yoyswaphelper/probe.cpp)
target_link_libraries(v143_ts_yoyswaphelper_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_strippedoptionlet_probe v143_ts_strippedoptionlet/probe.cpp)
target_link_libraries(v143_ts_strippedoptionlet_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_capstripping_probe v143_ts_capstripping/probe.cpp)
target_link_libraries(v143_ts_capstripping_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_strippersettlement_probe v143_ts_strippersettlement/probe.cpp)
target_link_libraries(v143_ts_strippersettlement_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_oishelper_probe v143_ts_oishelper/probe.cpp)
target_link_libraries(v143_ts_oishelper_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_discountcurve_probe v143_ts_discountcurve/probe.cpp)
target_link_libraries(v143_ts_discountcurve_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_yieldadapters_probe v143_ts_yieldadapters/probe.cpp)
target_link_libraries(v143_ts_yieldadapters_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_zabr_model_probe v143_zabr_model/probe.cpp)
target_link_libraries(v143_zabr_model_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_zabr_smilesectionutils_probe v143_zabr_smilesectionutils/probe.cpp)
target_link_libraries(v143_zabr_smilesectionutils_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_zabr_fdsection_probe v143_zabr_fdsection/probe.cpp)
target_link_libraries(v143_zabr_fdsection_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_eqfx_impliedvol_probe v143_eqfx_impliedvol/probe.cpp)
target_link_libraries(v143_eqfx_impliedvol_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_eqfx_timeextrap_probe v143_eqfx_timeextrap/probe.cpp)
target_link_libraries(v143_eqfx_timeextrap_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_eqfx_localvol_probe v143_eqfx_localvol/probe.cpp)
target_link_libraries(v143_eqfx_localvol_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_bondhelper_probe v143_ts_bondhelper/probe.cpp)
target_link_libraries(v143_ts_bondhelper_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_onfuture_probe v143_ts_onfuture/probe.cpp)
target_link_libraries(v143_ts_onfuture_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_zabr_mesher_probe v143_zabr_mesher/probe.cpp)
target_link_libraries(v143_zabr_mesher_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_eqfx_gridlocalvol_probe v143_eqfx_gridlocalvol/probe.cpp)
target_link_libraries(v143_eqfx_gridlocalvol_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_swapindexclone_probe v143_ts_swapindexclone/probe.cpp)
target_link_libraries(v143_ts_swapindexclone_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_kerkhof_probe v143_ts_kerkhof/probe.cpp)
target_link_libraries(v143_ts_kerkhof_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_localbootstrap_probe v143_ts_localbootstrap/probe.cpp)
target_link_libraries(v143_ts_localbootstrap_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_creditquadrature_probe v143_ts_creditquadrature/probe.cpp)
target_link_libraries(v143_ts_creditquadrature_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_eqfx_hestonblackvol_probe v143_eqfx_hestonblackvol/probe.cpp)
target_link_libraries(v143_eqfx_hestonblackvol_probe PRIVATE ${QUANTLIB_LIBRARY})

# --- merged from wave 5 (instruments + cashflows) ---
add_executable(v143_cf_multipleresets_probe v143_cf_multipleresets/probe.cpp)
target_link_libraries(v143_cf_multipleresets_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_cf_rangeaccrual_probe v143_cf_rangeaccrual/probe.cpp)
target_link_libraries(v143_cf_rangeaccrual_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_cf_lineartsr_probe v143_cf_lineartsr/probe.cpp)
target_link_libraries(v143_cf_lineartsr_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_cf_setpricer_probe v143_cf_setpricer/probe.cpp)
target_link_libraries(v143_cf_setpricer_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_cf_pricerobservers_probe v143_cf_pricerobservers/probe.cpp)
target_link_libraries(v143_cf_pricerobservers_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_cf_blackovernight_probe v143_cf_blackovernight/probe.cpp)
target_link_libraries(v143_cf_blackovernight_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_cf_legs_probe v143_cf_legs/probe.cpp)
target_link_libraries(v143_cf_legs_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_cf_yoyleg_probe v143_cf_yoyleg/probe.cpp)
target_link_libraries(v143_cf_yoyleg_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_cf_timebasket_probe v143_cf_timebasket/probe.cpp)
target_link_libraries(v143_cf_timebasket_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_cf_equitycashflow_probe v143_cf_equitycashflow/probe.cpp)
target_link_libraries(v143_cf_equitycashflow_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_cf_overnightcoupon_probe v143_cf_overnightcoupon/probe.cpp)
target_link_libraries(v143_cf_overnightcoupon_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_cf_overnightcapfloor_probe v143_cf_overnightcapfloor/probe.cpp)
target_link_libraries(v143_cf_overnightcapfloor_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_cf_overnightleg_probe v143_cf_overnightleg/probe.cpp)
target_link_libraries(v143_cf_overnightleg_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_margrabechooser_probe v143_inst_margrabechooser/probe.cpp)
target_link_libraries(v143_inst_margrabechooser_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_quanto_probe v143_inst_quanto/probe.cpp)
target_link_libraries(v143_inst_quanto_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_lookbackvarswap_probe v143_inst_lookbackvarswap/probe.cpp)
target_link_libraries(v143_inst_lookbackvarswap_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_cf_irr_probe v143_cf_irr/probe.cpp)
target_link_libraries(v143_cf_irr_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_stickyratchet_probe v143_inst_stickyratchet/probe.cpp)
target_link_libraries(v143_inst_stickyratchet_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_bondsamort_probe v143_inst_bondsamort/probe.cpp)
target_link_libraries(v143_inst_bondsamort_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_bondsbtp_probe v143_inst_bondsbtp/probe.cpp)
target_link_libraries(v143_inst_bondsbtp_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_expiry_probe v143_inst_expiry/probe.cpp)
target_link_libraries(v143_inst_expiry_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_btpstart_probe v143_inst_btpstart/probe.cpp)
target_link_libraries(v143_inst_btpstart_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_notermination_probe v143_inst_notermination/probe.cpp)
target_link_libraries(v143_inst_notermination_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_inflationswaps_probe v143_inst_inflationswaps/probe.cpp)
target_link_libraries(v143_inst_inflationswaps_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_xccyovernight_probe v143_inst_xccyovernight/probe.cpp)
target_link_libraries(v143_inst_xccyovernight_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_swapindexproducts_probe v143_inst_swapindexproducts/probe.cpp)
target_link_libraries(v143_inst_swapindexproducts_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_swapengine_probe v143_inst_swapengine/probe.cpp)
target_link_libraries(v143_inst_swapengine_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_misc_probe v143_inst_misc/probe.cpp)
target_link_libraries(v143_inst_misc_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_swaps_probe v143_inst_swaps/probe.cpp)
target_link_libraries(v143_inst_swaps_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_makeswaps_probe v143_inst_makeswaps/probe.cpp)
target_link_libraries(v143_inst_makeswaps_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_overnightswap_probe v143_inst_overnightswap/probe.cpp)
target_link_libraries(v143_inst_overnightswap_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_oissettlement_probe v143_inst_oissettlement/probe.cpp)
target_link_libraries(v143_inst_oissettlement_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_makeoptions_probe v143_inst_makeoptions/probe.cpp)
target_link_libraries(v143_inst_makeoptions_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_etrs_probe v143_inst_etrs/probe.cpp)
target_link_libraries(v143_inst_etrs_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_cdsinit_probe v143_inst_cdsinit/probe.cpp)
target_link_libraries(v143_inst_cdsinit_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_cdsexpiry_probe v143_inst_cdsexpiry/probe.cpp)
target_link_libraries(v143_inst_cdsexpiry_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_cdsimplied_probe v143_inst_cdsimplied/probe.cpp)
target_link_libraries(v143_inst_cdsimplied_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_isdacalc_probe v143_inst_isdacalc/probe.cpp)
target_link_libraries(v143_inst_isdacalc_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_pe_cdsengines_probe v143_pe_cdsengines/probe.cpp)
target_link_libraries(v143_pe_cdsengines_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_pe_isdacds_probe v143_pe_isdacds/probe.cpp)
target_link_libraries(v143_pe_isdacds_probe PRIVATE ${QUANTLIB_LIBRARY})

# --- merged from wave 6 (methods) ---
# One probe per methods area. Each emits references/v143/methods/<area>.json
# (regenerate.py turns every underscore in the target name into a
# slash, so v143_methods_meshers_probe -> v143/methods/meshers.json).
foreach(area
        core
        meshers
        operators
        operators2
        bsop
        schemes
        solvers
        stepconditions
        utilities
        greens
        rnd
        lattices
        oisinnervalue)
    add_executable(v143_methods_${area}_probe v143_methods_${area}/probe.cpp)
    target_link_libraries(v143_methods_${area}_probe PRIVATE ${QUANTLIB_LIBRARY})
endforeach()

# --- merged from wave 9 (time + math) ---
add_executable(v143_time_calmarkets_probe v143_time_calmarkets/probe.cpp)
target_link_libraries(v143_time_calmarkets_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_time_immasxecb_probe v143_time_immasxecb/probe.cpp)
target_link_libraries(v143_time_immasxecb_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_time_period_probe v143_time_period/probe.cpp)
target_link_libraries(v143_time_period_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_time_timegrid_probe v143_time_timegrid/probe.cpp)
target_link_libraries(v143_time_timegrid_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_math_zabrspecs_probe v143_math_zabrspecs/probe.cpp)
target_link_libraries(v143_math_zabrspecs_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_math_arraymatrix_probe v143_math_arraymatrix/probe.cpp)
target_link_libraries(v143_math_arraymatrix_probe PRIVATE ${QUANTLIB_LIBRARY})

# --- merged from wave 10 ---
add_executable(v143_root_tail_probe v143_root_tail/probe.cpp)
target_link_libraries(v143_root_tail_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_root_savedsettings_probe v143_root_savedsettings/probe.cpp)
target_link_libraries(v143_root_savedsettings_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_models_calibration_probe v143_models_calibration/probe.cpp)
target_link_libraries(v143_models_calibration_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_models_volatility_probe v143_models_volatility/probe.cpp)
target_link_libraries(v143_models_volatility_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_quotes_tail_probe v143_quotes_tail/probe.cpp)
target_link_libraries(v143_quotes_tail_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_processes_tail_probe v143_processes_tail/probe.cpp)
target_link_libraries(v143_processes_tail_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_legacy_lmm_probe v143_legacy_lmm/probe.cpp)
target_link_libraries(v143_legacy_lmm_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_legacy_lmmswaption_probe v143_legacy_lmmswaption/probe.cpp)
target_link_libraries(v143_legacy_lmmswaption_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_models_markovfunctional_probe v143_models_markovfunctional/probe.cpp)
target_link_libraries(v143_models_markovfunctional_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_models_marketmodels_probe v143_models_marketmodels/probe.cpp)
target_link_libraries(v143_models_marketmodels_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_models_gsrquotes_probe v143_models_gsrquotes/probe.cpp)
target_link_libraries(v143_models_gsrquotes_probe PRIVATE ${QUANTLIB_LIBRARY})

# --- merged from wave 7 (experimental) ---
add_executable(v143_experimental_pso_probe v143_experimental_pso/probe.cpp)
target_link_libraries(v143_experimental_pso_probe PRIVATE ${QUANTLIB_LIBRARY})
foreach(area
        latent
        volatility
        basismodels
        coupons
        barrier
        mcengines
        creditlm
        creditloss
        creditts
        misc)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/v143_experimental_${area}/probe.cpp)
        add_executable(v143_experimental_${area}_probe v143_experimental_${area}/probe.cpp)
        target_link_libraries(v143_experimental_${area}_probe PRIVATE ${QUANTLIB_LIBRARY})
    endif()
endforeach()

# --- merged from wave 8 (pricingengines) ---
add_executable(v143_math_expint_probe v143_math_expint/probe.cpp)
target_link_libraries(v143_math_expint_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_pe_american_probe v143_pe_american/probe.cpp)
target_link_libraries(v143_pe_american_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_pe_qdfp_probe v143_pe_qdfp/probe.cpp)
target_link_libraries(v143_pe_qdfp_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_pe_heston_probe v143_pe_heston/probe.cpp)
target_link_libraries(v143_pe_heston_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_pe_hybrid_probe v143_pe_hybrid/probe.cpp)
target_link_libraries(v143_pe_hybrid_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_pe_analytic_probe v143_pe_analytic/probe.cpp)
target_link_libraries(v143_pe_analytic_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_pe_mcvanilla_probe v143_pe_mcvanilla/probe.cpp)
target_link_libraries(v143_pe_mcvanilla_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_pe_mcforward_probe v143_pe_mcforward/probe.cpp)
target_link_libraries(v143_pe_mcforward_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_pe_basket_probe v143_pe_basket/probe.cpp)
target_link_libraries(v143_pe_basket_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_pe_bondswap_probe v143_pe_bondswap/probe.cpp)
target_link_libraries(v143_pe_bondswap_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_pe_swaption_probe v143_pe_swaption/probe.cpp)
target_link_libraries(v143_pe_swaption_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_pe_floatfloatswaption_probe v143_pe_floatfloatswaption/probe.cpp)
target_link_libraries(v143_pe_floatfloatswaption_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_pe_basketfit_probe v143_pe_basketfit/probe.cpp)
target_link_libraries(v143_pe_basketfit_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_pe_treeswaption_probe v143_pe_treeswaption/probe.cpp)
target_link_libraries(v143_pe_treeswaption_probe PRIVATE ${QUANTLIB_LIBRARY})

# --- wave: finite-difference + Monte-Carlo pricingengines (v1.43) ---------
# One probe per area; each emits references/v143/pe/<area>.json (the
# reference generator turns every underscore in the target name into a
# slash, so v143_pe_barriermc_probe -> v143/pe/barriermc.json).
#
# The add_executable MUST stay inside this loop: a previous merge lifted an
# add_executable out of a foreach body and cmake then failed at generate time
# for every probe in the file.
foreach(area
        barriermc
        mcasian
        mcfwdlb
        capfloorexpiry
        fdbs
        fdheston
        hestonbates)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/v143_pe_${area}/probe.cpp)
        add_executable(v143_pe_${area}_probe v143_pe_${area}/probe.cpp)
        target_link_libraries(v143_pe_${area}_probe PRIVATE ${QUANTLIB_LIBRARY})
    endif()
endforeach()

# --- merged from f2 (termstructures) ---
foreach(area
        fittedbond
        andreasenhuge
        blackvoldelta
        globalbootstrap
        ratehelpers
        optionletstripper
        abcd
        xabrerror
        traits
        datehelper
        helpersort)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/v143_ts_${area}/probe.cpp)
        add_executable(v143_ts_${area}_probe v143_ts_${area}/probe.cpp)
        target_link_libraries(v143_ts_${area}_probe PRIVATE ${QUANTLIB_LIBRARY})
    endif()
endforeach()

# --- merged from f3 (experimental + models tail) ---
add_executable(v143_experimental_interp_probe v143_experimental_interp/probe.cpp)
target_link_libraries(v143_experimental_interp_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_experimental_cdsntd_probe v143_experimental_cdsntd/probe.cpp)
target_link_libraries(v143_experimental_cdsntd_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_experimental_extoufd_probe v143_experimental_extoufd/probe.cpp)
target_link_libraries(v143_experimental_extoufd_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_models_hestonslvfdm_probe v143_models_hestonslvfdm/probe.cpp)
target_link_libraries(v143_models_hestonslvfdm_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_math_halton_probe v143_math_halton/probe.cpp)
target_link_libraries(v143_math_halton_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_math_complexfunctions_probe v143_math_complexfunctions/probe.cpp)
target_link_libraries(v143_math_complexfunctions_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_math_inverse_probe v143_math_inverse/probe.cpp)
target_link_libraries(v143_math_inverse_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_math_qr_probe v143_math_qr/probe.cpp)
target_link_libraries(v143_math_qr_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_math_dotproduct_probe v143_math_dotproduct/probe.cpp)
target_link_libraries(v143_math_dotproduct_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_math_pseudosqrt_probe v143_math_pseudosqrt/probe.cpp)
target_link_libraries(v143_math_pseudosqrt_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_math_modifiedbessel_probe v143_math_modifiedbessel/probe.cpp)
target_link_libraries(v143_math_modifiedbessel_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_experimental_noarbsabrmodel_probe v143_experimental_noarbsabrmodel/probe.cpp)
target_link_libraries(v143_experimental_noarbsabrmodel_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_math_errorfunction_probe v143_math_errorfunction/probe.cpp)
target_link_libraries(v143_math_errorfunction_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_experimental_xabrfit_probe v143_experimental_xabrfit/probe.cpp)
target_link_libraries(v143_experimental_xabrfit_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_experimental_lossmodels_probe v143_experimental_lossmodels/probe.cpp)
target_link_libraries(v143_experimental_lossmodels_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_experimental_clvmodels_probe v143_experimental_clvmodels/probe.cpp)
target_link_libraries(v143_experimental_clvmodels_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_experimental_laplace_probe v143_experimental_laplace/probe.cpp)
target_link_libraries(v143_experimental_laplace_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_experimental_onefactormodels_probe v143_experimental_onefactormodels/probe.cpp)
target_link_libraries(v143_experimental_onefactormodels_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_pe_volrange_probe v143_pe_volrange/probe.cpp)
target_link_libraries(v143_pe_volrange_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_experimental_extouengines_probe v143_experimental_extouengines/probe.cpp)
target_link_libraries(v143_experimental_extouengines_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_pe_analyticpdfheston_probe v143_pe_analyticpdfheston/probe.cpp)
target_link_libraries(v143_pe_analyticpdfheston_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_pe_hestonbranch_probe v143_pe_hestonbranch/probe.cpp)
target_link_libraries(v143_pe_hestonbranch_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_processes_hestondensity_probe v143_processes_hestondensity/probe.cpp)
target_link_libraries(v143_processes_hestondensity_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_processes_bates_probe v143_processes_bates/probe.cpp)
target_link_libraries(v143_processes_bates_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_math_besseloverflow_probe v143_math_besseloverflow/probe.cpp)
target_link_libraries(v143_math_besseloverflow_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_pe_hestonforward_probe v143_pe_hestonforward/probe.cpp)
target_link_libraries(v143_pe_hestonforward_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_pe_variancegamma_probe v143_pe_variancegamma/probe.cpp)
target_link_libraries(v143_pe_variancegamma_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_pe_vecer_probe v143_pe_vecer/probe.cpp)
target_link_libraries(v143_pe_vecer_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_pe_itmprobability_probe v143_pe_itmprobability/probe.cpp)
target_link_libraries(v143_pe_itmprobability_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_pe_analyticcapfloor_probe v143_pe_analyticcapfloor/probe.cpp)
target_link_libraries(v143_pe_analyticcapfloor_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_inst_capfloorimplied_probe v143_inst_capfloorimplied/probe.cpp)
target_link_libraries(v143_inst_capfloorimplied_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_capfloortermvol_probe v143_ts_capfloortermvol/probe.cpp)
target_link_libraries(v143_ts_capfloortermvol_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_optionletsmile_probe v143_ts_optionletsmile/probe.cpp)
target_link_libraries(v143_ts_optionletsmile_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_smilequotes_probe v143_ts_smilequotes/probe.cpp)
target_link_libraries(v143_ts_smilequotes_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_math_sabrfit_probe v143_math_sabrfit/probe.cpp)
target_link_libraries(v143_math_sabrfit_probe PRIVATE ${QUANTLIB_LIBRARY})
add_executable(v143_ts_xabrcalibration_probe v143_ts_xabrcalibration/probe.cpp)
target_link_libraries(v143_ts_xabrcalibration_probe PRIVATE ${QUANTLIB_LIBRARY})

# --- probes copied unchanged from JQuantLib ---
# java/common.hpp stands in for JQuantLib's: the document goes to stdout instead of a file.
file(GLOB_RECURSE java_probes RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} CONFIGURE_DEPENDS java/*_probe.cpp)
foreach(source ${java_probes})
    string(REPLACE "/" "_" target ${source})
    string(REPLACE ".cpp" "" target ${target})
    add_executable(${target} ${source})
    target_include_directories(${target} PRIVATE java)
    target_compile_definitions(${target} PRIVATE JQML_QL_COMMIT_SHA="")
    target_link_libraries(${target} PRIVATE ${QUANTLIB_LIBRARY})
endforeach()

add_executable(v143_credit_basket_probe v143_credit_basket/probe.cpp)
target_link_libraries(v143_credit_basket_probe PRIVATE ${QUANTLIB_LIBRARY})

add_executable(v143_credit_piecewise_probe v143_credit_piecewise/probe.cpp)
target_link_libraries(v143_credit_piecewise_probe PRIVATE ${QUANTLIB_LIBRARY})

add_executable(v143_indexes_zerofixing_probe v143_indexes_zerofixing/probe.cpp)
target_link_libraries(v143_indexes_zerofixing_probe PRIVATE ${QUANTLIB_LIBRARY})

add_executable(v143_inflation_curves_probe v143_inflation_curves/probe.cpp)
target_link_libraries(v143_inflation_curves_probe PRIVATE ${QUANTLIB_LIBRARY})

add_executable(v143_inflation_yoyswap_probe v143_inflation_yoyswap/probe.cpp)
target_link_libraries(v143_inflation_yoyswap_probe PRIVATE ${QUANTLIB_LIBRARY})
