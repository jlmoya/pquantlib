// migration-harness/cpp/probes/termstructures/yield/global_bootstrap_guess_probe.cpp
// Reference values for the initial guess of GlobalBootstrap: what the optimizer is given the first time, after the
// quotes change, after the evaluation date moves and after an instrument expires, and the curve it then finds.

#include <ql/version.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/math/interpolations/backwardflatinterpolation.hpp>
#include <ql/math/interpolations/loginterpolation.hpp>
#include <ql/math/optimization/levenbergmarquardt.hpp>
#include <ql/math/optimization/problem.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/globalbootstrap.hpp>
#include <ql/termstructures/globalbootstrapvars.hpp>
#include <ql/termstructures/multicurve.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/piecewisespreadyieldcurve.hpp>
#include <ql/termstructures/yield/piecewiseyieldcurve.hpp>
#include <ql/termstructures/yield/ratehelpers.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <cmath>
#include <string>
#include <vector>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    typedef PiecewiseYieldCurve<Discount, LogLinear, GlobalBootstrap> DiscountFit;
    typedef PiecewiseYieldCurve<ZeroYield, Linear, GlobalBootstrap> ZeroFit;
    typedef PiecewiseYieldCurve<ForwardRate, BackwardFlat, GlobalBootstrap> ForwardFit;
    typedef PiecewiseYieldCurve<SimpleZeroYield, Linear, GlobalBootstrap> SimpleZeroFit;
    typedef PiecewiseSpreadYieldCurve<Discount, LogLinear, GlobalBootstrap> SpreadFit;

    const Date today(15, January, 2026);
    const Real accuracy = 1.0e-12;

    // Levenberg-Marquardt that keeps the point each minimization starts from
    class Recorder : public OptimizationMethod {
      public:
        EndCriteria::Type minimize(Problem& p, const EndCriteria& endCriteria) override {
            guesses.push_back(p.currentValue());
            return lm_.minimize(p, endCriteria);
        }
        std::vector<Array> guesses;

      private:
        LevenbergMarquardt lm_{accuracy, accuracy, accuracy};
    };

    // SimpleQuoteVariables that keeps what it is told about the curve
    class Variables : public AdditionalBootstrapVariables {
      public:
        explicit Variables(const std::vector<ext::shared_ptr<SimpleQuote>>& quotes)
        : variables_(quotes, {0.01, 0.02}, {Null<Real>(), 0.0}) {}
        Array initialize(bool validData) override {
            valid.push_back(validData);
            return variables_.initialize(validData);
        }
        void update(const Array& x) override { variables_.update(x); }
        std::vector<bool> valid;

      private:
        SimpleQuoteVariables variables_;
    };

    struct Market {
        std::vector<ext::shared_ptr<SimpleQuote>> quotes;
        std::vector<ext::shared_ptr<RateHelper>> helpers;

        explicit Market(Real shift, const Handle<YieldTermStructure>& discount = {}) {
            const auto quote = [&](Real value) {
                quotes.push_back(ext::make_shared<SimpleQuote>(value));
                return Handle<Quote>(quotes.back());
            };
            for (const Integer months : {1, 3})
                helpers.push_back(ext::make_shared<DepositRateHelper>(
                    quote(0.02 + shift + 0.001 * months), months * Months, 2, TARGET(), ModifiedFollowing, true,
                    Actual360()));
            // expires on June 18th, whatever the evaluation date
            helpers.push_back(ext::make_shared<FuturesRateHelper>(quote(100.0 - 100.0 * (0.027 + shift)),
                                                                  Date(18, March, 2026), 3, TARGET(),
                                                                  ModifiedFollowing, true, Actual360()));
            for (const Integer years : {2, 5})
                helpers.push_back(ext::make_shared<SwapRateHelper>(
                    quote(0.028 + shift + 0.001 * years), years * Years, TARGET(), Annual, Unadjusted,
                    Thirty360(Thirty360::BondBasis), ext::make_shared<Euribor6M>(), Handle<Quote>(), 0 * Days,
                    discount));
        }

        void move(Real shift) const {
            for (Size i = 0; i < quotes.size(); ++i)
                quotes[i]->setValue(quotes[i]->value() + (i == 2 ? -100.0 * shift : shift));
        }
    };

    // a guess of the caller, that keeps what it is told about the curve
    struct Guess {
        std::vector<std::vector<Time>> times;
        std::vector<std::vector<Real>> data;

        Array operator()(const std::vector<Time>& t, const std::vector<Real>& d, bool discounts) {
            times.push_back(t);
            data.push_back(d);
            Array result(t.size() - 1);
            for (Size i = 0; i < result.size(); ++i)
                result[i] = discounts ? std::exp(-0.03 * t[i + 1]) : 0.03 + 0.001 * Real(i);
            return result;
        }
    };

    json array(const Array& a) {
        return std::vector<Real>(a.begin(), a.end());
    }

    template <class Curve>
    json state(const Curve& curve) {
        json dates = json::array();
        for (const Date& d : curve.dates())
            dates.push_back(d.serialNumber());
        return json{{"dates", dates}, {"data", curve.data()}, {"max_date", curve.maxDate().serialNumber()}};
    }

    template <class Curve>
    void add(ReferenceWriter& out,
             const std::string& traits,
             const ext::shared_ptr<Curve>& curve,
             const Market& market,
             const ext::shared_ptr<Recorder>& recorder,
             bool moving,
             const std::string& extra,
             const ext::shared_ptr<Variables>& additional = {},
             const ext::shared_ptr<Guess>& given = {}) {
        curve->enableExtrapolation();
        json steps = json::array();
        const auto record = [&](const std::string& step) {
            const Size before = recorder->guesses.size();
            json s = state(*curve);
            s["step"] = step;
            QL_REQUIRE(recorder->guesses.size() == before + 1, "one bootstrap expected at " << step);
            s["guess"] = array(recorder->guesses.back());
            if (additional)
                s["valid"] = bool(additional->valid.back());
            if (given) {
                QL_REQUIRE(given->times.size() == recorder->guesses.size(), "one guess expected at " << step);
                s["given"] = json{{"times", given->times.back()}, {"data", given->data.back()}};
            }
            steps.push_back(s);
        };

        Settings::instance().evaluationDate() = today;
        record("first");
        market.move(0.0025);
        record("quotes_moved");
        Settings::instance().evaluationDate() = today + 1;
        record("next_day");
        if (moving) {
            Settings::instance().evaluationDate() = Date(1, July, 2026);
            record("future_expired");
            market.move(-0.005);
            record("quotes_moved_again");
        }
        out.addCase(traits + (moving ? "/moving" : "/fixed") + (extra.empty() ? "" : "/" + extra),
                    json{{"traits", traits},
                         {"moving", moving},
                         {"variables", extra == "variables"},
                         {"guess", extra == "guess"},
                         {"multi", false}},
                    steps);
    }

    template <class Curve>
    void single(ReferenceWriter& out, const std::string& traits, bool moving) {
        Settings::instance().evaluationDate() = today;
        const Market market(0.0);
        const auto recorder = ext::make_shared<Recorder>();
        const typename Curve::bootstrap_type bootstrap(accuracy, recorder);
        const auto curve =
            moving ? ext::make_shared<Curve>(2, TARGET(), market.helpers, Actual365Fixed(), bootstrap) :
                     ext::make_shared<Curve>(TARGET().advance(today, 2 * Days), market.helpers, Actual365Fixed(),
                                             bootstrap);
        add(out, traits, curve, market, recorder, moving, "");
    }

    void withVariables(ReferenceWriter& out) {
        Settings::instance().evaluationDate() = today;
        const Market market(0.0);
        const auto recorder = ext::make_shared<Recorder>();
        const std::vector<ext::shared_ptr<SimpleQuote>> quotes = {ext::make_shared<SimpleQuote>(0.5),
                                                                  ext::make_shared<SimpleQuote>(0.5)};
        const auto variables = ext::make_shared<Variables>(quotes);
        const auto penalties = [quotes](const std::vector<Time>&, const std::vector<Real>& data) {
            return Array{quotes[0]->value() - 0.1 * data.back(), quotes[1]->value() - 0.05};
        };
        const DiscountFit::bootstrap_type bootstrap({}, nullptr, penalties, accuracy, recorder, nullptr, variables);
        const auto curve =
            ext::make_shared<DiscountFit>(2, TARGET(), market.helpers, Actual365Fixed(), bootstrap);
        add(out, "discount", curve, market, recorder, true, "variables", variables);
    }

    template <class Curve>
    void withGuess(ReferenceWriter& out, const std::string& traits) {
        Settings::instance().evaluationDate() = today;
        const Market market(0.0);
        const auto recorder = ext::make_shared<Recorder>();
        const auto given = ext::make_shared<Guess>();
        const typename Curve::bootstrap_type bootstrap(
            accuracy, recorder, nullptr, {},
            [given, discounts = traits == "discount"](const std::vector<Time>& times, const std::vector<Real>& data) {
                return (*given)(times, data, discounts);
            });
        const auto curve = ext::make_shared<Curve>(2, TARGET(), market.helpers, Actual365Fixed(), bootstrap);
        add(out, traits, curve, market, recorder, true, "guess", {}, given);
    }

    void spread(ReferenceWriter& out) {
        Settings::instance().evaluationDate() = today;
        const Market market(0.0);
        const auto recorder = ext::make_shared<Recorder>();
        const Handle<YieldTermStructure> base(ext::make_shared<FlatForward>(TARGET().advance(today, 2 * Days), 0.025,
                                                                            Actual365Fixed()));
        const SpreadFit::bootstrap_type bootstrap(accuracy, recorder);
        const auto curve = ext::make_shared<SpreadFit>(base, market.helpers, LogLinear(), bootstrap);
        add(out, "spread", curve, market, recorder, false, "");
    }

    void multi(ReferenceWriter& out) {
        Settings::instance().evaluationDate() = today;
        RelinkableHandle<YieldTermStructure> discountHandle, forecastHandle;
        const Market discountMarket(-0.005), forecastMarket(0.0, discountHandle);
        const auto recorder = ext::make_shared<Recorder>();
        auto discount = ext::make_shared<DiscountFit>(2, TARGET(), discountMarket.helpers, Actual365Fixed(),
                                                        DiscountFit::bootstrap_type(accuracy));
        auto forecast = ext::make_shared<ZeroFit>(2, TARGET(), forecastMarket.helpers, Actual365Fixed(),
                                                    ZeroFit::bootstrap_type(accuracy));
        const auto curves = ext::make_shared<MultiCurve>(
            recorder, ext::make_shared<EndCriteria>(1000, 10, accuracy, accuracy, accuracy));
        const DiscountFit& d = *discount;
        const ZeroFit& f = *forecast;
        const auto discountCurve = curves->addBootstrappedCurve(discountHandle, std::move(discount));
        const auto forecastCurve = curves->addBootstrappedCurve(forecastHandle, std::move(forecast));

        json steps = json::array();
        const auto record = [&](const std::string& step) {
            const Size before = recorder->guesses.size();
            const json first = state(d), second = state(f);
            QL_REQUIRE(recorder->guesses.size() == before + 1, "one bootstrap expected at " << step);
            steps.push_back(json{{"step", step},
                                 {"guess", array(recorder->guesses.back())},
                                 {"discount", first},
                                 {"forecast", second}});
        };
        record("first");
        discountMarket.move(0.0025);
        record("quotes_moved");
        Settings::instance().evaluationDate() = today + 1;
        record("next_day");
        Settings::instance().evaluationDate() = Date(1, July, 2026);
        record("future_expired");
        out.addCase("discount_and_zero/multi",
                    json{{"traits", "discount_and_zero"}, {"moving", true}, {"variables", false}, {"guess", false}, {"multi", true}},
                    steps);
    }
}

int main() {
    ReferenceWriter out("termstructures/yield/global_bootstrap_guess", QL_VERSION, "global_bootstrap_guess_probe");
    IborCoupon::Settings::instance().createAtParCoupons();
    for (const bool moving : {true, false}) {
        single<DiscountFit>(out, "discount", moving);
        single<ZeroFit>(out, "zero", moving);
        single<ForwardFit>(out, "forward", moving);
        single<SimpleZeroFit>(out, "simple_zero", moving);
    }
    withVariables(out);
    withGuess<DiscountFit>(out, "discount");
    withGuess<ZeroFit>(out, "zero");
    spread(out);
    multi(out);
    out.write();
    return 0;
}
