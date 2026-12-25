// migration-harness/cpp/probes/v143_ts_abcdatmvolcurve/probe.cpp
//
// AbcdAtmVolCurve (ql/experimental/volatility/abcdatmvolcurve.{hpp,cpp}): the
// state of the curve when it is new, after its first use, after a change of a
// quote and after a change of the evaluation date. C++ fits in the constructor
// and again, from the last result, at the next use after a change; the
// inspectors of the fit do not start one.
//
// Volatilities for which C++ throws are printed as "throws".
//
// Emits JSON on stdout; redirect to references/v143/ts/abcdatmvolcurve.json.

#include <ql/experimental/volatility/abcdatmvolcurve.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

#include <functional>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace QuantLib;

namespace {

    template <class C>
    void print(const char* key, const C& v) {
        std::cout << ", \"" << key << "\": [";
        for (Size i = 0; i < v.size(); ++i)
            std::cout << (i == 0 ? "" : ", ") << v[i];
        std::cout << "]";
    }

    void print(const char* key, const std::vector<Time>& at, const std::function<Real(Time)>& f) {
        std::cout << ", \"" << key << "\": [";
        for (Size i = 0; i < at.size(); ++i) {
            std::cout << (i == 0 ? "" : ", ");
            try {
                std::cout << f(at[i]);
            } catch (std::exception&) {
                std::cout << "\"throws\"";
            }
        }
        std::cout << "]";
    }

    void printFit(const char* key, const AbcdAtmVolCurve& curve) {
        std::cout << ", \"" << key << "\": {\"rms_error\": " << curve.rmsError()
                  << ", \"max_error\": " << curve.maxError()
                  << ", \"end_criteria\": " << Integer(curve.endCriteria());
        print("fitted", std::vector<Real>{curve.a(), curve.b(), curve.c(), curve.d()});
        print("k", curve.k());
        std::cout << "}";
    }

    void printState(const char* name, const AbcdAtmVolCurve& curve, const std::vector<Time>& at) {
        std::cout << "      {\"state\": \"" << name << "\"";
        std::vector<Integer> dates;
        for (const Date& d : curve.optionDates())
            dates.push_back(d.serialNumber());
        print("option_dates", dates);
        print("option_times", curve.optionTimes());
        std::cout << ", \"tenors_in_interpolation\": " << curve.optionTenorsInInterpolation().size();
        printFit("before_use", curve);
        print("vols", at, [&](Time t) { return curve.atmVol(t, true); });
        print("variances", at, [&](Time t) { return curve.atmVariance(t, true); });
        print("k_at", at, [&](Time t) { return curve.k(t); });
        std::cout << ", \"max_date\": " << curve.maxDate().serialNumber();
        printFit("after_use", curve);
        std::cout << "}";
    }

}

int main() {
    std::cout << std::setprecision(17);

    const std::vector<Period> tenors = {1 * Years, 2 * Years, 3 * Years,
                                        5 * Years, 7 * Years, 10 * Years};
    const std::vector<Volatility> vols = {0.15, 0.18, 0.20, 0.22, 0.21, 0.19};
    const std::vector<Time> at = {0.0, 0.5, 1.0, 1.5, 2.5, 4.0, 6.0, 9.0, 10.0, 12.0};
    const Date today(15, May, 2026), later(20, November, 2026);

    std::cout << "{\n";
    std::cout << "  \"today\": " << today.serialNumber() << ", \"later\": " << later.serialNumber()
              << ",\n  \"tenors_in_years\": [1, 2, 3, 5, 7, 10]";
    print("vols", vols);
    print("at", at);
    std::cout << ",\n  \"cases\": [\n";

    const std::vector<std::vector<bool>> flags = {{true}, {true, true, false, true, true, true}};
    for (Size f = 0; f < flags.size(); ++f) {
        Settings::instance().evaluationDate() = today;
        std::vector<ext::shared_ptr<SimpleQuote>> quotes;
        std::vector<Handle<Quote>> handles;
        for (Volatility v : vols) {
            quotes.push_back(ext::make_shared<SimpleQuote>(v));
            handles.emplace_back(quotes.back());
        }
        AbcdAtmVolCurve curve(2, TARGET(), tenors, handles, flags[f], Following,
                              Actual365Fixed());
        std::cout << "    {\"included\": [";
        for (Size i = 0; i < flags[f].size(); ++i)
            std::cout << (i == 0 ? "" : ", ") << (flags[f][i] ? "true" : "false");
        std::cout << "], \"states\": [\n";
        printState("new", curve, at);
        quotes[1]->setValue(0.17);
        std::cout << ",\n";
        printState("changed quote", curve, at);
        Settings::instance().evaluationDate() = later;
        std::cout << ",\n";
        printState("changed evaluation date", curve, at);
        quotes[1]->setValue(0.18);
        std::cout << ",\n";
        printState("changed quote again", curve, at);
        std::cout << "\n    ]}" << (f + 1 < flags.size() ? "," : "") << "\n";
    }
    std::cout << "  ]\n}\n";
    return 0;
}
