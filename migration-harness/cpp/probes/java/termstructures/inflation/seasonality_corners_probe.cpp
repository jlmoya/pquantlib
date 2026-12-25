// migration-harness/cpp/probes/termstructures/inflation/seasonality_corners_probe.cpp
// Seasonalities: the frequencies and numbers of factors they take, corrections at the base date of the curve, factors
// of zero, and the periods of inflation indexes.

#include <ql/version.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/inflation/interpolatedzeroinflationcurve.hpp>
#include <ql/termstructures/inflation/seasonality.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("termstructures/inflation/seasonality_corners", QL_VERSION, "seasonality_corners_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const auto call = [&](const std::string& name, const std::function<json()>& f) {
        json e;
        try {
            e = {{"value", f()}};
        } catch (const Error& error) {
            e = {{"message", error.what()}};
        }
        out.addCase(name, json::object(), e);
    };
    const std::vector<Frequency> frequencies = {NoFrequency, Once, Annual, Semiannual, EveryFourthMonth, Quarterly,
                                                Bimonthly, Monthly, EveryFourthWeek, Biweekly, Weekly, Daily,
                                                OtherFrequency};
    const Date base(1, July, 2015), start(1, January, 2015);
    const auto curve = ext::make_shared<ZeroInflationCurve>(
        today, std::vector<Date>{base, base + 5 * Years}, std::vector<Rate>{0.02, 0.03}, Monthly, Actual365Fixed());
    for (const Frequency f : frequencies) {
        const std::string name = std::to_string(Integer(f));
        call("period, " + name, [&]() -> json {
            const auto p = inflationPeriod(today, f);
            return {p.first.serialNumber(), p.second.serialNumber()};
        });
        for (const Size n : {0, 1, 12, 24}) {
            const std::string s = name + ", " + std::to_string(n);
            std::vector<Rate> factors(n);
            for (Size i = 0; i < n; ++i)
                factors[i] = 1.0 + 0.001 * Real((i % 12) * (12 - i % 12));
            call("seasonality, " + s, [&]() -> json {
                const MultiplicativePriceSeasonality seasonality(start, f, factors);
                return {seasonality.seasonalityFactor(Date(20, April, 2017)),
                        seasonality.seasonalityFactor(Date(20, April, 2012)), seasonality.seasonalityFactor(start),
                        seasonality.isConsistent(*curve)};
            });
            call("correction, " + s, [&]() -> json {
                const MultiplicativePriceSeasonality seasonality(start, f, factors);
                return {seasonality.correctZeroRate(Date(20, April, 2017), 0.02, *curve),
                        seasonality.correctYoYRate(Date(20, April, 2017), 0.02, *curve)};
            });
        }
    }
    std::vector<Rate> two(24), monthly(12), zeros(12, 0.0);
    for (Size i = 0; i < 24; ++i)
        two[i] = 1.0 + 0.002 * Real(i);
    for (Size i = 0; i < 12; ++i)
        monthly[i] = 1.0 + 0.002 * Real(i);
    const MultiplicativePriceSeasonality different(start, Monthly, two), plain(start, Monthly, monthly),
        zero(start, Monthly, zeros);
    const KerkhofSeasonality kerkhof(start, monthly), late(base, monthly), noKerkhof(start, two), zeroKerkhof(base, zeros);
    call("not consistent", [&] { return different.isConsistent(*curve); });
    const std::vector<std::pair<std::string, const MultiplicativePriceSeasonality*>> all = {
        {"plain", &plain}, {"zeros", &zero}, {"Kerkhof", &kerkhof}, {"late Kerkhof", &late},
        {"wrong Kerkhof", &noKerkhof}, {"Kerkhof of zeros", &zeroKerkhof}};
    for (const auto& s : all)
        for (const Date& d : {base, base + 10, Date(20, February, 2015), Date(20, February, 2017)}) {
            const std::string name = s.first + " " + std::to_string(d.serialNumber());
            call(name + ", factor", [&] { return s.second->seasonalityFactor(d); });
            call(name + ", zero rate", [&] { return s.second->correctZeroRate(d, 0.02, *curve); });
            call(name + ", year-on-year rate", [&] { return s.second->correctYoYRate(d, 0.02, *curve); });
        }
    call("Kerkhof with one factor", [&] { return KerkhofSeasonality(start, {1.0}).frequency(); });

    out.write();
    return 0;
}
