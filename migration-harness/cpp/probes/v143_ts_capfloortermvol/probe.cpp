// migration-harness/cpp/probes/v143_ts_capfloortermvol/probe.cpp
//
// CapFloorTermVolSurface and CapFloorTermVolCurve before, between and after their pillars, then after a change of a
// quote and of the evaluation date. The dates of the pillars are set again before the structure drops its old
// reference date, so they lag one change behind.
//
// Emits JSON on stdout; regenerate.py redirects it to references/v143/ts/capfloortermvol.json.

#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/capfloor/capfloortermvolcurve.hpp>
#include <ql/termstructures/volatility/capfloor/capfloortermvolsurface.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <iostream>
#include <nlohmann/json.hpp>

using namespace QuantLib;
using json = nlohmann::json;

namespace {
    const std::vector<Rate> strikes{0.01, 0.02, 0.04, 0.07};
    const std::vector<Rate> queriedStrikes{0.005, 0.01, 0.013, 0.03, 0.05, 0.08};

    json serials(const std::vector<Date>& dates) {
        json result = json::array();
        for (const Date& d : dates)
            result.push_back(d.serialNumber());
        return result;
    }

    template <class T>
    json state(const T& s, bool surface) {
        json byTime = json::array(), byTenor = json::array(), byDate = json::array();
        for (Rate k : surface ? queriedStrikes : std::vector<Rate>{0.03}) {
            for (Time t : {0.0, 0.25, 0.8, 1.0, 1.7, 2.5, 4.0, 7.3, 12.0})
                byTime.push_back({t, k, s.volatility(t, k, true)});
            for (Integer months : {1, 6, 12, 18, 30, 60, 90})
                byTenor.push_back({months, k, s.volatility(Period(months, Months), k, true)});
            for (Integer days : {10, 200, 366, 900, 3000})
                byDate.push_back({days, k, s.volatility(s.referenceDate() + days, k, true)});
        }
        return {{"reference_date", s.referenceDate().serialNumber()},
                {"max_date", s.maxDate().serialNumber()},
                {"option_dates", serials(s.optionDates())},
                {"option_times", s.optionTimes()},
                {"by_time", byTime},
                {"by_tenor", byTenor},
                {"by_date", byDate}};
    }

    template <class T>
    json scenario(const T& s, bool surface, SimpleQuote& quote) {
        Settings::instance().evaluationDate() = Date(15, January, 2026);
        json result{{"start", state(s, surface)}};
        quote.setValue(0.31);
        result["quote"] = state(s, surface);
        Settings::instance().evaluationDate() = Date(5, March, 2026);
        result["first_date"] = state(s, surface);
        Settings::instance().evaluationDate() = Date(20, November, 2026);
        result["second_date"] = state(s, surface);
        quote.setValue(0.22);
        result["second_quote"] = state(s, surface);
        return result;
    }

    template <class F>
    bool throws(const F& f) {
        try {
            f();
            return false;
        } catch (const Error&) {
            return true;
        }
    }
}

int main() {
    const Calendar calendar = TARGET();
    const DayCounter dc = Actual365Fixed();
    const std::vector<Period> tenors{1 * Years, 2 * Years, 3 * Years, 5 * Years, 10 * Years};
    json result;
    for (bool moving : {false, true}) {
        const Date today(15, January, 2026);
        Settings::instance().evaluationDate() = today;
        std::vector<std::vector<Handle<Quote>>> quotes;
        std::vector<Handle<Quote>> column;
        ext::shared_ptr<SimpleQuote> middle, single;
        for (Size i = 0; i < tenors.size(); ++i) {
            quotes.emplace_back();
            for (Size j = 0; j < strikes.size(); ++j) {
                const auto q = ext::make_shared<SimpleQuote>(0.24 - 0.012 * Real(i) + 0.003 * Real(i * i) -
                                                             0.02 * Real(j) + 0.007 * Real(j * j));
                quotes.back().emplace_back(q);
                if (i == 1 && j == 2)
                    middle = q;
            }
            single = ext::make_shared<SimpleQuote>(0.21 - 0.03 * Real(i) + 0.006 * Real(i * i));
            column.emplace_back(single);
        }
        const std::string name = moving ? "moving" : "fixed";
        if (moving) {
            const CapFloorTermVolSurface s(2, calendar, ModifiedFollowing, tenors, strikes, quotes, dc);
            result["surface_" + name] = scenario(s, true, *middle);
            Settings::instance().evaluationDate() = today;
            const CapFloorTermVolCurve c(2, calendar, ModifiedFollowing, tenors, column, dc);
            result["curve_" + name] = scenario(c, false, *single);
        } else {
            const CapFloorTermVolSurface s(today, calendar, ModifiedFollowing, tenors, strikes, quotes, dc);
            result["surface_" + name] = scenario(s, true, *middle);
            Settings::instance().evaluationDate() = today;
            const CapFloorTermVolCurve c(today, calendar, ModifiedFollowing, tenors, column, dc);
            result["curve_" + name] = scenario(c, false, *single);
        }
    }

    const Date today(15, January, 2026);
    const auto surface = [&](const std::vector<Period>& p, const std::vector<Rate>& k, Size rows, Size columns) {
        return throws([&] { CapFloorTermVolSurface(today, calendar, Following, p, k, Matrix(rows, columns, 0.2), dc); });
    };
    const auto curve = [&](const std::vector<Period>& p, Size n) {
        return throws([&] { CapFloorTermVolCurve(today, calendar, Following, p, std::vector<Volatility>(n, 0.2), dc); });
    };
    result["throws"] = {{"surface_good", surface({1 * Years, 2 * Years}, {0.01, 0.02}, 2, 2)},
                        {"surface_zero_tenor", surface({0 * Days, 2 * Years}, {0.01, 0.02}, 2, 2)},
                        {"surface_equal_tenors", surface({1 * Years, 12 * Months}, {0.01, 0.02}, 2, 2)},
                        {"surface_equal_strikes", surface({1 * Years, 2 * Years}, {0.02, 0.02}, 2, 2)},
                        {"surface_rows", surface({1 * Years, 2 * Years}, {0.01, 0.02}, 3, 2)},
                        {"surface_columns", surface({1 * Years, 2 * Years}, {0.01, 0.02}, 2, 3)},
                        {"surface_one_tenor", surface({1 * Years}, {0.01, 0.02}, 1, 2)},
                        {"curve_good", curve({1 * Years, 2 * Years}, 2)},
                        {"curve_zero_tenor", curve({0 * Days, 2 * Years}, 2)},
                        {"curve_equal_tenors", curve({1 * Years, 12 * Months}, 2)},
                        {"curve_mismatch", curve({1 * Years, 2 * Years}, 3)},
                        {"curve_one_tenor", curve({1 * Years}, 1)}};
    std::cout.precision(17);
    std::cout << result.dump(1) << "\n";
}
