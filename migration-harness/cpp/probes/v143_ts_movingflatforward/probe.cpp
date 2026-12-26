// migration-harness/cpp/probes/v143_ts_movingflatforward/probe.cpp
//
// FlatForward a number of business days after the evaluation date: one curve asked again after the evaluation date
// (holidays included) and its rate have changed.
//
// Emits JSON on stdout; regenerate.py stores it as references/v143/ts/movingflatforward.json.

#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

using namespace QuantLib;

namespace {

    struct Flag : Observer {
        bool up = false;
        void update() override { up = true; }
    };

    bool first = true;

    void record(const FlatForward& curve, Flag& flag, const std::string& step) {
        const Date fixed(1, July, 2026);
        std::cout << (first ? "\n" : ",\n") << "    {\"step\": \"" << step
                  << "\", \"evaluation_date\": " << Date(Settings::instance().evaluationDate()).serialNumber()
                  << ", \"notified\": " << (flag.up ? "true" : "false")
                  << ", \"reference_date\": " << curve.referenceDate().serialNumber()
                  << ", \"settlement_days\": " << curve.settlementDays() << ", \"discount_2y\": " << curve.discount(2.0)
                  << ", \"discount_fixed_date\": " << curve.discount(fixed) << ", \"zero_rate\": "
                  << curve.zeroRate(fixed, curve.dayCounter(), Continuous, NoFrequency).rate() << "}";
        first = false;
        flag.up = false;
    }

}

int main() {
    std::cout << std::setprecision(17) << "{\n  \"steps\": [";
    const std::vector<Date> evaluationDates = {Date(15, January, 2026), Date(17, January, 2026),
                                               Date(2, April, 2026),   Date(3, April, 2026),
                                               Date(31, December, 2025)};
    for (const Natural days : {0, 2, 5}) {
        Settings::instance().evaluationDate() = evaluationDates.front();
        const auto rate = ext::make_shared<SimpleQuote>(0.03);
        const auto curve = ext::make_shared<FlatForward>(days, TARGET(), Handle<Quote>(rate), Actual365Fixed(),
                                                         Compounded, Semiannual);
        Flag flag;
        flag.registerWith(curve);
        record(*curve, flag, "new");
        for (const Date& d : evaluationDates) {
            Settings::instance().evaluationDate() = d;
            record(*curve, flag, "evaluation_date");
            rate->setValue(rate->value() + 0.001);
            record(*curve, flag, "rate");
        }
        const FlatForward constant(days, TARGET(), 0.025, Actual365Fixed());
        record(constant, flag, "constant");
    }
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const ext::shared_ptr<Observable> dates = Settings::instance().evaluationDate();
    const auto before = dates.use_count();
    try {
        FlatForward rejected(2, Calendar(), 0.03, Actual365Fixed());
        return 1;
    } catch (const Error& e) {
        // Observer::registerWith owns one reference to the evaluation date.
        std::cout << "\n  ],\n  \"rejected\": {\"error\": \"" << e.what()
                  << "\", \"subscriptions\": " << dates.use_count() - before;
        Settings::instance().evaluationDate() = today + 1;
        std::cout << ", \"after_move\": " << dates.use_count() - before << "}\n}\n";
    }
    return 0;
}
