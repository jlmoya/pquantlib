// migration-harness/cpp/probes/v143_indexes_zerofixing/probe.cpp
//
// Inflation indexes: the days a stored fixing covers, when a zero-inflation index reads its history and
// when it forecasts, by evaluation date, and what it says when it can do neither.
//
// Emits JSON on stdout; stored as references/v143/indexes/zerofixing.json.

#include <ql/indexes/inflation/aucpi.hpp>
#include <ql/indexes/inflation/euhicp.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/inflation/interpolatedzeroinflationcurve.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

#include <functional>
#include <iostream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

using namespace QuantLib;
using json = nlohmann::ordered_json;

namespace {

json tried(const std::function<json()>& f) {
    try {
        return f();
    } catch (std::exception& e) {
        return json{{"error", e.what()}};
    }
}

json history(const InflationIndex& index) {
    json out{{"dates", json::array()}, {"values", json::array()}};
    for (const auto& [date, value] : index.timeSeries()) {
        out["dates"].push_back(date.serialNumber());
        out["values"].push_back(value);
    }
    return out;
}

json storing(InflationIndex& index) {
    index.clearFixings();
    json out;
    index.addFixing(Date(14, February, 2024), 101.5);
    index.addFixing(Date(31, October, 2023), 100.25);
    out["stored"] = history(index);
    out["again"] = tried([&] { index.addFixing(Date(3, February, 2024), 102.5); return history(index); });
    out["forced"] = tried([&] { index.addFixing(Date(3, February, 2024), 102.5, true); return history(index); });
    out["series"] = tried([&] {
        const std::vector<Date> dates{Date(5, July, 2024)};
        const std::vector<Real> values{103.0};
        index.addFixings(dates.begin(), dates.end(), values.begin());
        return history(index);
    });
    index.clearFixings();
    return out;
}

json reading(ZeroInflationIndex& index, const Date& today, bool gaps, const std::string& curveName) {
    Settings::instance().evaluationDate() = today;
    index.clearFixings();
    // a whole number of quarters, the last ones too early to be known
    for (Integer m = 0; m < 24; ++m) {
        const Date d = Date(1, January, 2023) + m * Months;
        const auto period = inflationPeriod(d, index.frequency());
        if (d != period.first)
            continue;
        if (gaps && (d == Date(1, October, 2023) || d == Date(1, January, 2024) || d == Date(1, March, 2024)))
            continue;
        index.addFixing(d + 10, 110.0 + 0.375 * m + (d > today ? 90.0 : 0.0));
    }
    RelinkableHandle<ZeroInflationTermStructure> handle;
    const Date base(1, January, 2024);
    if (curveName == "curve")
        handle.linkTo(ext::make_shared<ZeroInflationCurve>(
            today, std::vector<Date>{base, base + 6 * Months, base + 2 * Years},
            std::vector<Rate>{0.021, 0.023, 0.026}, index.frequency(), Actual365Fixed()));
    else if (curveName == "collapse")
        handle.linkTo(ext::make_shared<ZeroInflationCurve>(
            today, std::vector<Date>{base, base + 2 * Years}, std::vector<Rate>{-1.5, 0.026},
            index.frequency(), Actual365Fixed()));
    const auto linked = index.clone(handle);

    json out{{"index", index.familyName()},
             {"today", today.serialNumber()},
             {"gaps", gaps},
             {"curve", curveName},
             {"last", linked->lastFixingDate().serialNumber()},
             {"rows", json::array()}};
    for (const Date& d : {Date(1, September, 2023), Date(31, October, 2023), Date(15, December, 2023),
                          Date(1, January, 2024), Date(29, February, 2024), Date(1, March, 2024),
                          Date(20, March, 2024), Date(1, April, 2024), Date(17, May, 2024), Date(30, June, 2024),
                          Date(1, July, 2024), Date(12, December, 2024), Date(2, February, 2025),
                          Date(5, May, 2026)}) {
        const Real past = linked->pastFixing(d);
        out["rows"].push_back({{"date", d.serialNumber()},
                               {"needs_forecast", linked->needsForecast(d)},
                               {"past", past == Null<Real>() ? json() : json(past)},
                               {"fixing", tried([&] { return json(linked->fixing(d)); })}});
    }
    index.clearFixings();
    return out;
}

}

int main() {
    json out;
    out["probe"] = "v143_indexes_zerofixing";
    EUHICP euhicp;
    AUCPI aucpi(Quarterly, false);
    YYEUHICP yoy;
    out["storing"] = {{"EUHICP", storing(euhicp)}, {"AUCPI", storing(aucpi)}, {"YYEUHICP", storing(yoy)}};
    out["empty"] = {{"zero", tried([&] { return json(euhicp.lastFixingDate().serialNumber()); })},
                    {"yoy", tried([&] { return json(yoy.lastFixingDate().serialNumber()); })}};
    yoy.addFixing(Date(20, May, 2024), 0.02);
    out["yoy_last"] = yoy.lastFixingDate().serialNumber();
    yoy.clearFixings();
    for (auto* index : std::vector<ZeroInflationIndex*>{&euhicp, &aucpi}) {
        for (const Date& today : {Date(10, January, 2024), Date(1, April, 2024), Date(30, April, 2024),
                                  Date(10, June, 2024), Date(15, August, 2024)}) {
            for (bool gaps : {false, true}) {
                for (const std::string curve : {"none", "curve", "collapse"})
                    out["reading"].push_back(reading(*index, today, gaps, curve));
            }
        }
    }
    YoYInflationIndex ratio(ext::make_shared<EUHICP>());
    euhicp.addFixing(Date(20, May, 2024), 120.0);
    out["ratio_last"] = ratio.lastFixingDate().serialNumber();
    std::cout << out.dump(1) << '\n';
    return 0;
}
