// migration-harness/cpp/probes/v143_ts_piecewiselazy/probe.cpp
//
// Piecewise yield curves with the iterative bootstrap, asked again after their quotes, their jumps or the evaluation
// date have changed: moving and fixed reference dates, every kind of traits, and the inputs that are refused.
//
// Emits JSON on stdout; regenerate.py stores it as references/v143/ts/piecewiselazy.json.

#include <functional>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <ql/cashflows/iborcoupon.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/math/interpolations/backwardflatinterpolation.hpp>
#include <ql/math/interpolations/loginterpolation.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/piecewisespreadyieldcurve.hpp>
#include <ql/termstructures/yield/piecewiseyieldcurve.hpp>
#include <ql/termstructures/yield/ratehelpers.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>

using namespace QuantLib;

namespace {

    const Date today(15, January, 2026);

    struct Flag : Observer {
        bool up = false;
        void update() override { up = true; }
    };

    struct Market {
        std::vector<ext::shared_ptr<SimpleQuote>> quotes;
        std::vector<ext::shared_ptr<RateHelper>> helpers;

        Market() {
            const auto quote = [&](Real value) {
                quotes.push_back(ext::make_shared<SimpleQuote>(value));
                return Handle<Quote>(quotes.back());
            };
            for (const Integer months : {1, 3})
                helpers.push_back(ext::make_shared<DepositRateHelper>(quote(0.02 + 0.001 * months), months * Months, 2,
                                                                      TARGET(), ModifiedFollowing, true, Actual360()));
            // expires on June 18th, whatever the evaluation date
            helpers.push_back(ext::make_shared<FuturesRateHelper>(quote(97.3), Date(18, March, 2026), 3, TARGET(),
                                                                  ModifiedFollowing, true, Actual360()));
            for (const Integer years : {2, 5})
                helpers.push_back(ext::make_shared<SwapRateHelper>(quote(0.028 + 0.001 * years), years * Years,
                                                                   TARGET(), Annual, Unadjusted,
                                                                   Thirty360(Thirty360::BondBasis),
                                                                   ext::make_shared<Euribor6M>()));
        }

        void move(Real shift) const {
            for (Size i = 0; i < quotes.size(); ++i)
                quotes[i]->setValue(quotes[i]->value() + (i == 2 ? -100.0 * shift : shift));
        }
    };

    bool first = true;

    template <class T, class F>
    void printList(const std::vector<T>& values, const F& f) {
        std::cout << "[";
        for (Size i = 0; i < values.size(); ++i)
            std::cout << (i == 0 ? "" : ", ") << f(values[i]);
        std::cout << "]";
    }

    template <class Curve>
    void add(const std::string& traits,
             const Market& market,
             bool moving,
             const ext::shared_ptr<SimpleQuote>& jump,
             const std::function<ext::shared_ptr<Curve>()>& make) {
        const auto curve = make();
        curve->enableExtrapolation();
        Flag flag;
        flag.registerWith(curve);
        std::cout << (first ? "\n" : ",\n") << "    {\"traits\": \"" << traits
                  << "\", \"moving\": " << (moving ? "true" : "false") << ", \"jump\": " << (jump ? "true" : "false")
                  << ", \"steps\": [";
        first = false;
        bool firstStep = true;
        const auto record = [&](const std::string& step) {
            std::cout << (firstStep ? "\n" : ",\n") << "      {\"step\": \"" << step
                      << "\", \"notified\": " << (flag.up ? "true" : "false")
                      << ", \"reference_date\": " << curve->referenceDate().serialNumber()
                      << ", \"max_date\": " << curve->maxDate().serialNumber() << ", \"dates\": ";
            firstStep = false;
            printList(curve->dates(), [](const Date& d) { return d.serialNumber(); });
            std::cout << ",\n       \"data\": ";
            printList(curve->data(), [](Real x) { return x; });
            std::cout << ",\n       \"discounts\": ";
            printList(std::vector<Integer>{0, 10, 100, 350, 700, 2500},
                      [&](Integer days) { return curve->discount(curve->referenceDate() + days); });
            std::cout << "}";
            flag.up = false;
        };
        record("first");
        record("unchanged");
        market.move(0.0025);
        record("quotes_moved");
        if (jump) {
            jump->setValue(0.99);
            record("jump_moved");
        }
        Settings::instance().evaluationDate() = today + 1;
        record("next_day");
        if (moving) {
            Settings::instance().evaluationDate() = Date(1, July, 2026);
            record("future_expired");
            market.move(-0.005);
            record("quotes_moved_again");
        }
        std::cout << "]}";
    }

    template <class Curve>
    void both(const std::string& traits) {
        for (const bool moving : {true, false})
            for (const bool jumps : {false, true}) {
                Settings::instance().evaluationDate() = today;
                const Market market;
                std::vector<Handle<Quote>> quotes;
                std::vector<Date> dates;
                ext::shared_ptr<SimpleQuote> jump;
                if (jumps) {
                    jump = ext::make_shared<SimpleQuote>(0.995);
                    quotes.emplace_back(jump);
                    dates.emplace_back(31, December, 2026);
                }
                add<Curve>(traits, market, moving, jump, [&] {
                    return moving ? ext::make_shared<Curve>(2, TARGET(), market.helpers, Actual365Fixed(), quotes,
                                                            dates) :
                                    ext::make_shared<Curve>(TARGET().advance(today, 2 * Days), market.helpers,
                                                            Actual365Fixed(), quotes, dates);
                });
            }
    }

    void error(const std::string& name, bool firstCase, const std::function<void()>& f) {
        std::cout << (firstCase ? "\n" : ",\n") << "    {\"name\": \"" << name << "\", \"message\": \"";
        try {
            f();
        } catch (std::exception& e) {
            std::cout << e.what();
        }
        std::cout << "\"}";
    }

}

int main() {
    typedef PiecewiseYieldCurve<Discount, LogLinear> DiscountCurve;
    IborCoupon::Settings::instance().createAtParCoupons();
    std::cout << std::setprecision(17) << "{\n  \"curves\": [";
    both<DiscountCurve>("discount");
    both<PiecewiseYieldCurve<ZeroYield, Linear>>("zero");
    both<PiecewiseYieldCurve<ForwardRate, BackwardFlat>>("forward");
    both<PiecewiseYieldCurve<SimpleZeroYield, Linear>>("simple_zero");
    {
        typedef PiecewiseSpreadYieldCurve<Discount, LogLinear> Curve;
        Settings::instance().evaluationDate() = today;
        const Market market;
        const auto baseRate = ext::make_shared<SimpleQuote>(0.025);
        const Handle<YieldTermStructure> base(ext::make_shared<FlatForward>(
            TARGET().advance(today, 2 * Days), Handle<Quote>(baseRate), Actual365Fixed()));
        // the "jump" is the rate of the base curve
        add<Curve>("spread", market, false, baseRate,
                   [&] { return ext::make_shared<Curve>(base, market.helpers, LogLinear()); });
    }

    std::cout << "\n  ],\n  \"errors\": [";
    Settings::instance().evaluationDate() = today;
    const Market market;
    const auto curve = [&](const std::vector<ext::shared_ptr<RateHelper>>& helpers) {
        return ext::make_shared<DiscountCurve>(2, TARGET(), helpers, Actual365Fixed());
    };
    error("no_helpers", true, [&] { curve({}); });
    error("same_pillar", false, [&] {
        curve({market.helpers[0], market.helpers[0], market.helpers[3]})->discount(1.0);
    });
    error("invalid_quote", false, [&] {
        const Real value = market.quotes[1]->value();
        market.quotes[1]->reset();
        try {
            curve(market.helpers)->discount(1.0);
        } catch (...) {
            market.quotes[1]->setValue(value);
            throw;
        }
    });
    error("expired", false, [&] {
        const auto c = curve({market.helpers[2]});
        c->discount(0.1);
        Settings::instance().evaluationDate() = Date(1, July, 2026);
        c->discount(0.1);
    });
    std::cout << "\n  ]\n}\n";
    return 0;
}
