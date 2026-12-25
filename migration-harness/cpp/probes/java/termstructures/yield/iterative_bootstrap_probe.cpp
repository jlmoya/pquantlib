// migration-harness/cpp/probes/termstructures/yield/iterative_bootstrap_probe.cpp
// Yield curves built by IterativeBootstrap: its arguments (accuracy, bounds, attempts, fallback, evaluations), helpers
// that are expired, invalid or in the way of each other, a second solution that starts from the first one, moving and
// fixed curves when the evaluation date changes, and negative rates for each kind of curve.
// A case is a list of steps; a step gives the nodes of the curve or the text of the error.

#include <ql/version.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/math/interpolations/backwardflatinterpolation.hpp>
#include <ql/math/interpolations/cubicinterpolation.hpp>
#include <ql/math/interpolations/linearinterpolation.hpp>
#include <ql/math/interpolations/loginterpolation.hpp>
#include <ql/math/interpolations/mixedinterpolation.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/piecewiseyieldcurve.hpp>
#include <ql/termstructures/yield/ratehelpers.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <functional>
#include <string>
#include <vector>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    const Real none = Null<Real>();
    const Date today(16, September, 2015);

    // Quotes of deposits over 1, 3 and 6 months and of swaps over 1, 2, 3, 5 and 10 years.
    struct Market {
        std::vector<ext::shared_ptr<SimpleQuote>> quotes;
        std::vector<ext::shared_ptr<RateHelper>> helpers;

        explicit Market(const std::vector<Rate>& rates) {
            Settings::instance().evaluationDate() = today;
            auto index = ext::make_shared<Euribor6M>();
            const std::vector<Period> tenors = {1 * Months, 3 * Months, 6 * Months, 1 * Years,
                                                2 * Years,  3 * Years,  5 * Years,  10 * Years};
            for (Size i = 0; i < rates.size(); ++i) {
                quotes.push_back(ext::make_shared<SimpleQuote>(rates[i]));
                Handle<Quote> quote(quotes.back());
                if (i < 3)
                    helpers.push_back(ext::make_shared<DepositRateHelper>(quote, tenors[i], 2, TARGET(),
                                                                          ModifiedFollowing, true, Actual360()));
                else
                    helpers.push_back(ext::make_shared<SwapRateHelper>(quote, tenors[i], TARGET(), Annual, Unadjusted,
                                                                       Thirty360(Thirty360::BondBasis), index));
            }
        }
        void set(const std::vector<Rate>& rates) {
            for (Size i = 0; i < rates.size(); ++i)
                quotes[i]->setValue(rates[i]);
        }
    };

    const std::vector<Rate> normal = {0.010, 0.012, 0.015, 0.018, 0.021, 0.024, 0.028, 0.032};
    const std::vector<Rate> higher = {0.011, 0.014, 0.018, 0.022, 0.026, 0.029, 0.033, 0.036};
    const std::vector<Rate> negative = {-0.006, -0.0055, -0.005, -0.004, -0.003, -0.002, 0.001, 0.005};
    const std::vector<Rate> huge = {0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35};

    template <class Curve>
    json nodes(const Curve& curve) {
        json result;
        try {
            json dates = json::array(), data = json::array();
            for (Size i = 0; i < curve.dates().size(); ++i) {
                dates.push_back(curve.dates()[i].serialNumber());
                data.push_back(curve.data()[i]);
            }
            result["dates"] = dates;
            result["data"] = data;
            result["maxDate"] = curve.maxDate().serialNumber();
        } catch (std::exception& e) {
            result["throws"] = e.what();
        }
        return result;
    }

    template <class T, class I>
    void rates(ReferenceWriter& out, const std::string& name) {
        typedef PiecewiseYieldCurve<T, I> Curve;
        json steps = json::array();
        Market market(normal);
        Curve curve(today, market.helpers, Actual365Fixed());
        for (const auto& quotes : {normal, higher, huge, normal, negative}) {
            market.set(quotes);
            steps.push_back(nodes(curve));
        }
        Market other(negative);
        steps.push_back(nodes(Curve(today, other.helpers, Actual365Fixed())));
        out.addCase(name, json::object(), steps);
    }
}

int main() {
    ReferenceWriter out("termstructures/yield/iterative_bootstrap", QL_VERSION, "iterative_bootstrap_probe");
    typedef PiecewiseYieldCurve<Discount, LogLinear> Curve;
    typedef Curve::bootstrap_type Bootstrap;
    const DayCounter act365 = Actual365Fixed();

    // arguments of the bootstrap
    auto arguments = [&](const std::string& name, const std::function<Bootstrap()>& make) {
        json steps = json::array();
        try {
            const Bootstrap bootstrap = make();
            Market market(normal);
            Curve curve(today, market.helpers, act365, LogLinear(), bootstrap);
            steps.push_back(nodes(curve));
            market.set(higher);
            steps.push_back(nodes(curve));
        } catch (std::exception& e) {
            steps.push_back({{"throws", e.what()}});
        }
        out.addCase("arguments_" + name, json::object(), steps);
    };
    arguments("none", [] { return Bootstrap(); });
    arguments("accuracy", [] { return Bootstrap(1e-4); });
    arguments("bounds", [] { return Bootstrap(none, 0.5, 1.1); });
    arguments("bounds_too_narrow", [] { return Bootstrap(none, 0.99, 1.0); });
    arguments("bounds_extended", [] { return Bootstrap(none, 0.99, 1.0, 5, 1.5, 1.2); });
    arguments("bounds_fallback", [] { return Bootstrap(none, 0.98, 1.0, 2, 1.1, 1.05, true, 7); });
    arguments("few_evaluations", [] { return Bootstrap(none, none, none, 1, 2.0, 2.0, false, 10, 4); });
    arguments("few_evaluations_fallback", [] { return Bootstrap(none, none, none, 1, 2.0, 2.0, true, 10, 4); });
    arguments("max_factor", [] { return Bootstrap(none, none, none, 2, 0.5); });
    arguments("min_factor", [] { return Bootstrap(none, none, none, 2, 2.0, 0.5); });

    // helpers
    auto helpers = [&](const std::string& name, const std::function<json()>& make) {
        json steps = json::array();
        try {
            steps.push_back(make());
        } catch (std::exception& e) {
            steps.push_back({{"throws", e.what()}});
        }
        out.addCase("helpers_" + name, json::object(), steps);
    };
    helpers("none", [&] { return nodes(Curve(today, {}, act365)); });
    auto expired = [](const Date& fixingDate) {
        Handle<Quote> quote(ext::make_shared<SimpleQuote>(0.02));
        return ext::make_shared<DepositRateHelper>(quote, fixingDate, ext::make_shared<Euribor3M>());
    };
    helpers("expired", [&] {
        Market market(normal);
        market.helpers.push_back(expired(Date(8, June, 2015)));
        market.helpers.push_back(expired(Date(9, June, 2015)));
        return nodes(Curve(today, market.helpers, act365));
    });
    helpers("all_expired", [&] {
        return nodes(Curve(today, {expired(Date(8, June, 2015)), expired(Date(9, June, 2015))}, act365));
    });
    helpers("too_few", [&] {
        Market market({0.01});
        market.helpers.push_back(expired(Date(8, June, 2015)));
        return nodes(PiecewiseYieldCurve<ZeroYield, MixedLinearCubic>(
            today, market.helpers, act365, MixedLinearCubic(1, MixedInterpolation::ShareRanges, CubicInterpolation::Spline)));
    });
    helpers("same_pillar", [&] {
        Market market(normal), other({0.01, 0.012});
        market.helpers.push_back(other.helpers[1]);
        return nodes(Curve(today, market.helpers, act365));
    });
    helpers("unsorted", [&] {
        Market market(normal);
        std::swap(market.helpers[0], market.helpers[6]);
        std::swap(market.helpers[2], market.helpers[3]);
        return nodes(Curve(today, market.helpers, act365));
    });
    helpers("invalid_quote", [&] {
        Market market(normal);
        market.quotes[4]->reset();
        return nodes(Curve(today, market.helpers, act365));
    });
    helpers("does_not_extend", [&] {
        Market market(normal);
        Handle<Quote> quote(ext::make_shared<SimpleQuote>(0.02));
        market.helpers[3] = ext::make_shared<FraRateHelper>(quote, 3, ext::make_shared<Euribor6M>(), Pillar::CustomDate,
                                                            Date(18, February, 2016));
        return nodes(Curve(today, market.helpers, act365));
    });
    helpers("pillar_before_the_end", [&] {
        Market market({0.010, 0.012, 0.015});
        Handle<Quote> quote(ext::make_shared<SimpleQuote>(0.02));
        market.helpers.push_back(ext::make_shared<FraRateHelper>(quote, 6, ext::make_shared<Euribor6M>(),
                                                                 Pillar::CustomDate, Date(1, September, 2016)));
        market.helpers.push_back(ext::make_shared<FraRateHelper>(quote, 12, ext::make_shared<Euribor6M>()));
        return nodes(Curve(today, market.helpers, act365));
    });

    // the evaluation date moves
    for (const bool moving : {true, false}) {
        json steps = json::array();
        Market market(normal);
        auto curve = moving ? ext::make_shared<Curve>(0, TARGET(), market.helpers, act365) :
                              ext::make_shared<Curve>(today, market.helpers, act365);
        for (const Date& date : {today, today + 1, today + 40, today - 7}) {
            Settings::instance().evaluationDate() = date;
            steps.push_back(nodes(*curve));
        }
        out.addCase(moving ? "date_moving_curve" : "date_fixed_curve", json::object(), steps);
    }

    rates<Discount, LogLinear>(out, "rates_discount_loglinear");
    rates<Discount, Linear>(out, "rates_discount_linear");
    rates<Discount, MonotonicLogCubic>(out, "rates_discount_logcubic");
    rates<ZeroYield, Linear>(out, "rates_zero_linear");
    rates<ZeroYield, LogLinear>(out, "rates_zero_loglinear");
    rates<ZeroYield, Cubic>(out, "rates_zero_cubic");
    rates<ForwardRate, BackwardFlat>(out, "rates_forward_flat");
    rates<ForwardRate, Linear>(out, "rates_forward_linear");
    rates<ForwardRate, LogLinear>(out, "rates_forward_loglinear");
    rates<SimpleZeroYield, Linear>(out, "rates_simple_linear");

    out.write();
    return 0;
}
