// migration-harness/cpp/probes/v143_ts_movinghelpers/probe.cpp
//
// Deposit, FRA, swap and FX-swap rate helpers while the evaluation date moves: the same helpers are asked for their
// dates and their implied quote on four evaluation dates, each time on a new curve. Helpers built from given dates
// stay where they are; "after_fixing" is the last date again, with one more stored fixing.
//
// Emits JSON on stdout; regenerate.py stores it as references/v143/ts/movinghelpers.json.

#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <vector>

#include <ql/cashflows/couponpricer.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/ratehelpers.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>

using namespace QuantLib;

namespace {

    struct Counter : public Observer {
        int n = 0;
        void update() override { ++n; }
    };

    Handle<Quote> quote(Real x) { return Handle<Quote>(ext::make_shared<SimpleQuote>(x)); }

    std::string error(const std::exception& e) {
        std::string out = "\"error: ";
        for (const char* c = e.what(); *c != 0; ++c)
            out += *c == '"' ? '\'' : *c == '\n' ? ' ' : *c;
        return out + "\"";
    }

    std::string value(const std::function<Real()>& f) {
        std::ostringstream out;
        out << std::setprecision(17);
        try {
            out << f();
        } catch (std::exception& e) {
            return error(e);
        }
        return out.str();
    }

    ext::shared_ptr<YieldTermStructure> curve(const Date& d) {
        return ext::make_shared<ZeroCurve>(std::vector<Date>{d, d + 1 * Years, d + 10 * Years},
                                           std::vector<Rate>{0.02, 0.03, 0.04}, Actual365Fixed());
    }

}

int main() {
    Settings::instance().evaluationDate() = Date(17, January, 2024);
    const auto e3 = ext::make_shared<Euribor3M>();
    const auto e6 = ext::make_shared<Euribor6M>();
    const Handle<YieldTermStructure> discount(ext::make_shared<FlatForward>(Date(1, January, 2024), 0.025,
                                                                           Actual365Fixed()));
    const DayCounter bond = Thirty360(Thirty360::BondBasis);
    const Calendar us = UnitedStates(UnitedStates::Settlement);
    const Date custom(1, August, 2024);
    const auto spread = quote(0.001);

    std::map<std::string, ext::shared_ptr<RateHelper>> helpers;
    helpers["deposit_tenor"] = ext::make_shared<DepositRateHelper>(0.03, 3 * Months, 2, TARGET(), ModifiedFollowing,
                                                                   true, Actual360());
    helpers["deposit_index"] = ext::make_shared<DepositRateHelper>(0.03, e6);
    helpers["deposit_fixing_date"] = ext::make_shared<DepositRateHelper>(0.03, Date(22, February, 2024), e6);
    helpers["fra_months"] = ext::make_shared<FraRateHelper>(0.03, 3, 9, 2, TARGET(), ModifiedFollowing, true,
                                                            Actual360());
    helpers["fra_index"] = ext::make_shared<FraRateHelper>(0.03, 1, e3);
    helpers["fra_index_maturity"] =
        ext::make_shared<FraRateHelper>(0.03, 4 * Months, e3, Pillar::MaturityDate, Date(), true);
    helpers["fra_par"] = ext::make_shared<FraRateHelper>(0.03, 3, 6, 2, TARGET(), ModifiedFollowing, true,
                                                         Actual360(), Pillar::LastRelevantDate, Date(), false);
    helpers["fra_period"] = ext::make_shared<FraRateHelper>(0.03, 1 * Years, 3, 2, TARGET(), ModifiedFollowing, true,
                                                            Actual360());
    helpers["fra_imm"] = ext::make_shared<FraRateHelper>(0.03, Natural(1), Natural(2), e3);
    helpers["fra_dates"] = ext::make_shared<FraRateHelper>(0.03, Date(15, May, 2024), Date(16, August, 2024), e3);
    helpers["fra_dates_custom"] = ext::make_shared<FraRateHelper>(0.03, Date(15, May, 2024), Date(16, August, 2024),
                                                                  e3, Pillar::CustomDate, custom, false);
    helpers["swap"] = ext::make_shared<SwapRateHelper>(0.03, 5 * Years, TARGET(), Annual, Unadjusted, bond, e6);
    helpers["swap_all"] = ext::make_shared<SwapRateHelper>(
        0.03, 3 * Years, us, Semiannual, Following, Actual360(), e3, spread, 3 * Months, discount, 3,
        Pillar::MaturityDate, Date(), true, false, Preceding, ext::make_shared<BlackIborCouponPricer>());
    helpers["swap_index"] = ext::make_shared<SwapRateHelper>(
        0.03, ext::make_shared<EuriborSwapIsdaFixA>(4 * Years), spread, 1 * Months, discount);
    helpers["swap_dates"] = ext::make_shared<SwapRateHelper>(0.03, Date(10, April, 2024), Date(10, April, 2027),
                                                             TARGET(), Annual, ModifiedFollowing, bond, e6, spread);
    helpers["swap_dates_custom"] = ext::make_shared<SwapRateHelper>(
        0.03, Date(10, June, 2024), Date(10, June, 2026), TARGET(), Annual, ModifiedFollowing, bond, e6, Handle<Quote>(),
        discount, Pillar::CustomDate, Date(10, June, 2025));
    helpers["fx_swap"] = ext::make_shared<FxSwapRateHelper>(quote(0.01), quote(1.1), 3 * Months, 2, TARGET(),
                                                            ModifiedFollowing, false, true, discount);
    helpers["fx_swap_trading"] = ext::make_shared<FxSwapRateHelper>(quote(0.01), quote(1.1), 3 * Months, 2, TARGET(),
                                                                    ModifiedFollowing, true, false, discount, us);
    helpers["fx_swap_dates"] = ext::make_shared<FxSwapRateHelper>(quote(0.01), quote(1.1), Date(2, May, 2024),
                                                                  Date(2, September, 2024), true, discount);

    std::map<std::string, ext::shared_ptr<Counter>> counters;
    for (const auto& h : helpers) {
        counters[h.first] = ext::make_shared<Counter>();
        counters[h.first]->registerWith(h.second);
    }

    std::cout << "{\n";
    bool first = true;
    const auto report = [&](const std::string& name) {
        const auto ts = curve(Settings::instance().evaluationDate());
        std::cout << (first ? "" : ",\n") << "  \"" << name << "\": {\n";
        first = false;
        bool firstHelper = true;
        for (const auto& h : helpers) {
            const auto& x = *h.second;
            const bool notified = counters[h.first]->n > 0;
            h.second->setTermStructure(ts.get());
            const auto date = [&](const std::function<Date()>& f) {
                return f() == Date() ? std::string("null") : std::to_string(f().serialNumber());
            };
            std::cout << (firstHelper ? "" : ",\n") << "    \"" << h.first
                      << "\": {\"notified\": " << (notified ? "true" : "false")
                      << ", \"dates\": [" << date([&] { return x.earliestDate(); }) << ", "
                      << date([&] { return x.maturityDate(); }) << ", " << date([&] { return x.latestRelevantDate(); })
                      << ", " << date([&] { return x.pillarDate(); }) << ", " << date([&] { return x.latestDate(); })
                      << "], \"implied_quote\": " << value([&] { return x.impliedQuote(); }) << "}";
            firstHelper = false;
        }
        std::cout << "\n  }";
        for (auto& c : counters)
            c.second->n = 0;
    };

    report("17jan");
    for (const auto& d : std::map<std::string, Date>{{"20jan", Date(20, January, 2024)},
                                                     {"28mar", Date(28, March, 2024)},
                                                     {"30apr", Date(30, April, 2024)}}) {
        Settings::instance().evaluationDate() = d.second;
        report(d.first);
    }
    e6->addFixing(Date(8, April, 2024), 0.035);
    report("after_fixing");

    std::cout << ",\n  \"refused\": {\n";
    const auto refused = [&](const std::string& name, const std::function<void()>& f, const char* end) {
        std::cout << "    \"" << name << "\": " << value([&] { f(); return 0.0; }) << end;
    };
    refused("fra_months", [&] {
        FraRateHelper(0.03, 3, 3, 2, TARGET(), ModifiedFollowing, true, Actual360());
    }, ",\n");
    refused("fra_pillar_early", [&] {
        FraRateHelper(0.03, 3, e3, Pillar::CustomDate, Date(2, May, 2024), true);
    }, ",\n");
    refused("fra_pillar_late", [&] {
        FraRateHelper(0.03, 3, e3, Pillar::CustomDate, Date(2, December, 2024), true);
    }, ",\n");
    refused("swap_once", [&] {
        SwapRateHelper(0.03, Date(10, April, 2024), Date(10, April, 2027), TARGET(), Once, ModifiedFollowing, bond, e6);
    }, ",\n");
    refused("swap_pillar_late", [&] {
        SwapRateHelper(0.03, 1 * Years, TARGET(), Annual, Unadjusted, bond, e6, Handle<Quote>(), 0 * Days,
                       Handle<YieldTermStructure>(), Null<Natural>(), Pillar::CustomDate, Date(2, December, 2026));
    }, "\n");
    std::cout << "  }\n}\n";
    return 0;
}
