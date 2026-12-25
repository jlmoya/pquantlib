// migration-harness/cpp/probes/v143_indexes_fixings/probe.cpp
//
// Which fixing an interest-rate index and an Ibor coupon use, and whom a new fixing reaches.
//
// "fixings": the evaluation date is Wednesday 17 January 2024. Around it, with and without a stored fixing, the index is
// asked for its fixing and a coupon for the rate it fixes at; the value tells a stored fixing (0.01 and more) from a
// forecast on a flat curve.
//
// "digital": the rate of a digital coupon that fixes on the evaluation date, 1% if the fixing is above 3%.
//
// "notifications": how often the observers of an index, of a second index with the same name, of a coupon and of a swap
// are notified by each change.
//
// Emits JSON on stdout; regenerate.py stores it as references/v143/indexes/fixings.json.

#include <functional>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <ql/cashflows/couponpricer.hpp>
#include <ql/cashflows/digitaliborcoupon.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/indexes/indexmanager.hpp>
#include <ql/instruments/makevanillaswap.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/optionlet/constantoptionletvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

using namespace QuantLib;

namespace {

    const Date today(17, January, 2024);

    std::string value(const std::function<Real()>& f) {
        std::ostringstream out;
        out << std::setprecision(17);
        try {
            out << f();
        } catch (std::exception&) {
            return "\"error\"";
        }
        return out.str();
    }

    struct Counter : public Observer {
        int n = 0;
        void update() override { ++n; }
        int take() {
            const int result = n;
            n = 0;
            return result;
        }
    };

    void fixings() {
        std::cout << "  \"fixings\": [\n";
        const std::vector<Date> dates = {Date(15, January, 2024), Date(16, January, 2024), today,
                                         Date(18, January, 2024), Date(19, January, 2024), Date(20, January, 2024)};
        bool first = true;
        for (const bool sofr : {false, true}) {
            for (const bool enforce : {false, true}) {
                for (const bool stored : {false, true}) {
                    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(
                        Date(10, January, 2024), 0.005, Actual365Fixed()));
                    ext::shared_ptr<IborIndex> index;
                    if (sofr)
                        index = ext::make_shared<Sofr>(curve);
                    else
                        index = ext::make_shared<Euribor6M>(curve);
                    index->clearFixings();
                    if (stored)
                        for (const Date& d : dates)
                            if (index->isValidFixingDate(d))
                                index->addFixing(d, 0.01 + 0.001 * d.dayOfMonth());
                    Settings::instance().enforcesTodaysHistoricFixings() = enforce;
                    for (const Date& d : dates) {
                        const auto coupon = [&](Natural fixingDays) {
                            const Date start = index->fixingCalendar().advance(d, fixingDays, Days);
                            IborCoupon c(start + 6 * Months, 100.0, start, start + 6 * Months, fixingDays, index);
                            c.setPricer(ext::make_shared<BlackIborCouponPricer>());
                            return c.indexFixing();
                        };
                        std::cout << (first ? "" : ",\n") << "    {\"index\": \"" << (sofr ? "Sofr" : "Euribor6M")
                                  << "\", \"enforce_todays_fixing\": " << (enforce ? "true" : "false")
                                  << ", \"stored\": " << (stored ? "true" : "false")
                                  << ", \"date\": " << d.serialNumber()
                                  << ", \"fixing\": " << value([&] { return index->fixing(d); })
                                  << ", \"fixing_forecast_today\": " << value([&] { return index->fixing(d, true); })
                                  << ", \"coupon_fixing\": " << value([&] { return coupon(index->fixingDays()); })
                                  << "}";
                        first = false;
                    }
                }
            }
        }
        Settings::instance().enforcesTodaysHistoricFixings() = false;
        std::cout << "\n  ],\n";
    }

    void digital() {
        const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
        const auto index = ext::make_shared<Euribor6M>(curve);
        const auto pricer = ext::make_shared<BlackIborCouponPricer>(Handle<OptionletVolatilityStructure>(
            ext::make_shared<ConstantOptionletVolatility>(today - 1, TARGET(), Following, 0.2, Actual365Fixed())));
        std::cout << "  \"digital\": [\n";
        for (const bool enforce : {false, true}) {
            for (const bool stored : {false, true}) {
                index->clearFixings();
                if (stored)
                    index->addFixing(today, 0.035);
                Settings::instance().enforcesTodaysHistoricFixings() = enforce;
                const Date start(19, January, 2024);
                DigitalIborCoupon coupon(ext::make_shared<IborCoupon>(start + 6 * Months, 100.0, start,
                                                                      start + 6 * Months, 2, index),
                                         0.03, Position::Long, false, 0.01);
                coupon.setPricer(pricer);
                std::cout << "    {\"enforce_todays_fixing\": " << (enforce ? "true" : "false")
                          << ", \"stored\": " << (stored ? "true" : "false")
                          << ", \"rate\": " << value([&] { return coupon.rate(); }) << "}"
                          << (enforce && stored ? "\n" : ",\n");
            }
        }
        Settings::instance().enforcesTodaysHistoricFixings() = false;
        std::cout << "  ],\n";
    }

    void notifications() {
        const auto rate = ext::make_shared<SimpleQuote>(0.03);
        const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(
            today, Handle<Quote>(rate), Actual365Fixed()));
        const auto index = ext::make_shared<Euribor6M>(curve);
        const auto twin = ext::make_shared<Euribor6M>();
        const auto other = ext::make_shared<Euribor3M>(curve);
        index->clearFixings();
        const auto pricer = ext::make_shared<BlackIborCouponPricer>();
        const auto coupon = ext::make_shared<IborCoupon>(Date(19, July, 2024), 100.0, Date(19, January, 2024),
                                                         Date(19, July, 2024), 2, index);
        coupon->setPricer(pricer);
        const ext::shared_ptr<VanillaSwap> swap = MakeVanillaSwap(5 * Years, index, 0.03);

        Counter onIndex, onTwin, onOther, onCoupon, onSwap;
        onIndex.registerWith(index);
        onTwin.registerWith(twin);
        onOther.registerWith(other);
        onCoupon.registerWith(coupon);
        onSwap.registerWith(swap);

        bool first = true;
        const auto report = [&](const std::string& change) {
            std::cout << (first ? "" : ",\n") << "    \"" << change << "\": {\"index\": " << onIndex.take()
                      << ", \"twin\": " << onTwin.take() << ", \"other\": " << onOther.take()
                      << ", \"coupon\": " << (onCoupon.take() > 0 ? "true" : "false")
                      << ", \"swap\": " << (onSwap.take() > 0 ? "true" : "false") << "}";
            first = false;
        };

        // a coupon or a swap that was not calculated passes nothing on
        const auto calculate = [&] {
            coupon->amount();
            swap->NPV();
        };

        std::cout << "  \"notifications\": {\n";
        calculate();
        index->addFixing(Date(16, January, 2024), 0.031);
        report("add_fixing");
        calculate();
        const std::vector<Date> dates = {Date(11, January, 2024), Date(12, January, 2024)};
        const std::vector<Real> values = {0.032, 0.033};
        twin->addFixings(dates.begin(), dates.end(), values.begin());
        report("add_fixings");
        calculate();
        try {
            twin->addFixing(Date(13, January, 2024), 0.031);
        } catch (std::exception&) {
        }
        report("add_invalid_fixing");
        calculate();
        index->clearFixings();
        report("clear_fixings");
        calculate();
        IndexManager::instance().clearHistories();
        report("clear_histories");
        calculate();
        rate->setValue(0.04);
        report("set_quote");
        calculate();
        pricer->update();
        report("update_pricer");
        calculate();
        Settings::instance().evaluationDate() = today + 1;
        report("set_evaluation_date");
        std::cout << "\n  }\n";
    }

}

int main() {
    Settings::instance().evaluationDate() = today;
    std::cout << std::setprecision(17) << "{\n";
    fixings();
    digital();
    notifications();
    std::cout << "}\n";
    return 0;
}
