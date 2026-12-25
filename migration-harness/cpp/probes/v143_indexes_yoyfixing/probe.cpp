// migration-harness/cpp/probes/v143_indexes_yoyfixing/probe.cpp
//
// Pins where a year-on-year inflation index reads its history and where it
// asks its curve (YoYInflationIndex::needsForecast, inflationindex.cpp), and
// what CPI::laggedYoYRate makes of it.
//
// The evaluation date is April 10th, 2024 and the index is published with a
// lag of one month, so
//   * a fixing before March 2024 has to be stored, or the call throws;
//   * the one of March is read if it is there and forecast if it is not;
//   * the one of April or later is forecast even if a value is stored.
// A ratio index takes the same decision from its underlying index, but
// forecasts on its own year-on-year curve.
//
// Every index is queried without and with the fixing of March 2024, and once
// with a curve and once without. The value stored for April is never right.
//
// interpolated_ is deprecated in 1.43 and can only be set by a derived class;
// it still decides which fixings are needed.
//
// clone() keeps the history and, for a ratio index, the underlying index. It
// does not keep interpolated_: the clone is a plain YoYInflationIndex.
//
// A value is a number or the message of the exception.
//
// Emits JSON on stdout; stored as references/v143/indexes/yoyfixing.json.

#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <ql/currencies/europe.hpp>
#include <ql/indexes/inflation/euhicp.hpp>
#include <ql/math/interpolations/linearinterpolation.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/inflation/interpolatedyoyinflationcurve.hpp>
#include <ql/time/daycounters/thirty360.hpp>

using namespace QuantLib;

namespace {

class InterpolatedQuoted : public YoYInflationIndex {
  public:
    explicit InterpolatedQuoted(const Handle<YoYInflationTermStructure>& h)
    : YoYInflationIndex("YY_HICP", EURegion(), false, Monthly, 1 * Months, EURCurrency(), h) {
        QL_DEPRECATED_DISABLE_WARNING
        interpolated_ = true;
        QL_DEPRECATED_ENABLE_WARNING
    }
};

class InterpolatedRatio : public YoYInflationIndex {
  public:
    InterpolatedRatio(const ext::shared_ptr<ZeroInflationIndex>& u,
                      const Handle<YoYInflationTermStructure>& h)
    : YoYInflationIndex(u, h) {
        QL_DEPRECATED_DISABLE_WARNING
        interpolated_ = true;
        QL_DEPRECATED_ENABLE_WARNING
    }
};

std::string outcome(const std::function<Real()>& f) {
    std::ostringstream s;
    try {
        s << std::setprecision(17) << f();
    } catch (const std::exception& e) {
        s << "\"" << e.what() << "\"";
    }
    return s.str();
}

// rising with a wobble, so that no two year-on-year rates agree
Real level(Size i) {
    return 100.0 + 0.25 * Real(i) + 0.125 * Real((i * i) % 7);
}

Real rate(Size i) {
    return 0.02 + 0.0005 * Real((i * i) % 11);
}

} // namespace

int main() {
    Settings::instance().evaluationDate() = Date(10, April, 2024);

    std::vector<Date> curveDates = {Date(1, February, 2024), Date(1, February, 2025),
                                    Date(1, February, 2027), Date(1, February, 2034)};
    std::vector<Rate> curveRates = {0.031, 0.027, 0.0235, 0.021};
    Handle<YoYInflationTermStructure> curve(
        ext::make_shared<InterpolatedYoYInflationCurve<Linear>>(
            Date(10, April, 2024), curveDates, curveRates, Monthly,
            Thirty360(Thirty360::BondBasis)));
    Handle<YoYInflationTermStructure> none;

    // January 2022 to February 2024
    auto hicp = ext::make_shared<EUHICP>();
    YYEUHICP quoted;
    std::vector<Date> months;
    std::vector<Real> levels, rates;
    for (Size i = 0; i < 26; ++i) {
        months.push_back(Date(1, January, 2022) + Period(Integer(i), Months));
        levels.push_back(level(i));
        rates.push_back(rate(i));
        hicp->addFixing(months.back(), levels.back());
        quoted.addFixing(months.back(), rates.back());
    }
    const Date march(1, March, 2024), april(1, April, 2024);
    const Real marchLevel = 107.0, marchRate = 0.0215;
    hicp->addFixing(april, 200.0);
    quoted.addFixing(april, 1.0);

    std::vector<std::pair<std::string, std::function<ext::shared_ptr<YoYInflationIndex>(
                                           const Handle<YoYInflationTermStructure>&)>>>
        indexes = {
            {"quoted", [&](const auto& h) { return ext::make_shared<YYEUHICP>(h); }},
            {"quoted_interpolated",
             [&](const auto& h) { return ext::make_shared<InterpolatedQuoted>(h); }},
            {"ratio", [&](const auto& h) { return ext::make_shared<YoYInflationIndex>(hicp, h); }},
            {"ratio_interpolated",
             [&](const auto& h) { return ext::make_shared<InterpolatedRatio>(hicp, h); }}};

    const std::vector<Date> fixingDates = {
        Date(15, November, 2021), Date(1, January, 2023),   Date(20, January, 2023),
        Date(15, January, 2024),  Date(1, February, 2024),  Date(15, February, 2024),
        Date(29, February, 2024), Date(1, March, 2024),     Date(15, March, 2024),
        Date(1, April, 2024),     Date(15, April, 2024),    Date(1, May, 2024),
        Date(20, June, 2025),     Date(31, December, 2029)};

    std::cout << std::setprecision(17) << std::boolalpha << "{\n";
    std::cout << "  \"evaluation_date\": " << Date(10, April, 2024).serialNumber() << ",\n";
    auto list = [](const std::string& key, const auto& values, const auto& print) {
        std::cout << "  \"" << key << "\": [";
        for (Size i = 0; i < values.size(); ++i)
            std::cout << (i ? ", " : "") << print(values[i]);
        std::cout << "],\n";
    };
    auto serial = [](const Date& d) { return d.serialNumber(); };
    auto number = [](Real x) { return x; };
    list("fixing_months", months, serial);
    list("fixing_levels", levels, number);
    list("fixing_rates", rates, number);
    std::cout << "  \"march_level\": " << marchLevel << ",\n";
    std::cout << "  \"march_rate\": " << marchRate << ",\n";
    list("curve_dates", curveDates, serial);
    list("curve_rates", curveRates, number);

    for (bool withMarch : {false, true}) {
        if (withMarch) {
            hicp->addFixing(march, marchLevel);
            quoted.addFixing(march, marchRate);
        }
        std::cout << "  \"" << (withMarch ? "with_march" : "without_march") << "\": {\n";
        for (Size k = 0; k < indexes.size(); ++k) {
            const auto linked = indexes[k].second(curve);
            const auto unlinked = indexes[k].second(none);
            std::cout << "    \"" << indexes[k].first << "\": [\n";
            for (Size i = 0; i < fixingDates.size(); ++i) {
                const Date d = fixingDates[i];
                std::cout << "      {\"date\": " << d.serialNumber()
                          << ", \"needs_forecast\": " << linked->needsForecast(d)
                          << ",\n       \"fixing\": " << outcome([&] { return linked->fixing(d); })
                          << ",\n       \"fixing_without_curve\": "
                          << outcome([&] { return unlinked->fixing(d); });
                QL_DEPRECATED_DISABLE_WARNING
                const std::vector<std::pair<std::string, CPI::InterpolationType>> types = {
                    {"as_index", CPI::AsIndex}, {"flat", CPI::Flat}, {"linear", CPI::Linear}};
                QL_DEPRECATED_ENABLE_WARNING
                for (const auto& type : types)
                    std::cout << ",\n       \"lagged_" << type.first
                              << "\": " << outcome([&] {
                                     return CPI::laggedYoYRate(linked, d, 2 * Months, type.second);
                                 });
                std::cout << "}" << (i + 1 < fixingDates.size() ? "," : "") << "\n";
            }
            std::cout << "    ]" << (k + 1 < indexes.size() ? "," : "") << "\n";
        }
        std::cout << "  },\n";
    }

    // February is stored; an interpolated index would also use March.
    const Date d(15, February, 2024);
    std::cout << "  \"clones\": {\"date\": " << d.serialNumber();
    for (const auto& index : indexes) {
        const auto clone = index.second(none)->clone(curve);
        QL_DEPRECATED_DISABLE_WARNING
        std::cout << ",\n    \"" << index.first << "\": {\"name\": \"" << clone->name()
                  << "\", \"interpolated\": " << clone->interpolated()
                  << ", \"ratio\": " << clone->ratio() << ",\n      \"past\": "
                  << outcome([&] { return clone->fixing(d); }) << ", \"forecast\": "
                  << outcome([&] { return clone->fixing(april); }) << "}";
        QL_DEPRECATED_ENABLE_WARNING
    }
    std::cout << "\n  }\n}\n";
    return 0;
}
