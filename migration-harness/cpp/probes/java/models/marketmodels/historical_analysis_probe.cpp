// migration-harness/cpp/probes/models/marketmodels/historical_analysis_probe.cpp
// Statistics of historical rates and of the forward rates of curves built on them, with missing and impossible fixings.

#include <ql/version.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/indexmanager.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/math/interpolations/backwardflatinterpolation.hpp>
#include <ql/math/interpolations/linearinterpolation.hpp>
#include <ql/math/interpolations/loginterpolation.hpp>
#include <ql/math/statistics/sequencestatistics.hpp>
#include <ql/models/marketmodels/historicalforwardratesanalysis.hpp>
#include <ql/models/marketmodels/historicalratesanalysis.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/bootstraptraits.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <sstream>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    const Date first(5, January, 2015), last(27, March, 2015);

    json dates(const std::vector<Date>& ds) {
        json result = json::array();
        for (const auto& d : ds)
            result.push_back(d.serialNumber());
        return result;
    }

    json statistics(const SequenceStatistics& s) {
        json covariance = json::array();
        if (s.samples() > 1) {
            const Matrix c = s.covariance();
            for (Size i = 0; i < c.rows(); ++i)
                covariance.push_back(std::vector<Real>(c.row_begin(i), c.row_end(i)));
        }
        return {{"samples", s.samples()}, {"mean", s.samples() > 0 ? json(s.mean()) : json()}, {"covariance", covariance}};
    }

    template <class Traits, class Interpolator>
    void forwards(ReferenceWriter& out, const std::string& name, const std::vector<ext::shared_ptr<IborIndex>>& deposits,
                  const std::vector<ext::shared_ptr<SwapIndex>>& swaps, const Period& step) {
        const auto s = ext::make_shared<SequenceStatistics>(0);
        const HistoricalForwardRatesAnalysisImpl<Traits, Interpolator> analysis(
            s, first, last, step, deposits[1], 6 * Months, 4 * Years, deposits, swaps, Actual365Fixed(), 1.0e-12);
        json periods = json::array();
        for (const auto& p : analysis.fixingPeriods()) {
            std::ostringstream text;
            text << p;
            periods.push_back(text.str());
        }
        json result = statistics(*s);
        result["periods"] = periods;
        result["skipped"] = dates(analysis.skippedDates());
        result["skipped messages"] = analysis.skippedDatesErrorMessage();
        result["failed"] = dates(analysis.failedDates());
        result["failed messages"] = analysis.failedDatesErrorMessage();
        result["evaluation date"] = Date(Settings::instance().evaluationDate()).serialNumber();
        result["enforces"] = Settings::instance().enforcesTodaysHistoricFixings();
        out.addCase(name, {{"step", step.length()}}, result);
    }

}

int main() {
    ReferenceWriter out("models/marketmodels/historical_analysis", QL_VERSION, "historical_analysis_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    // The curve would forecast a missing fixing.
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(Date(1, January, 2015), 0.03, Actual365Fixed()));
    const std::vector<ext::shared_ptr<IborIndex>> deposits = {ext::make_shared<Euribor3M>(curve), ext::make_shared<Euribor6M>(curve)};
    const std::vector<ext::shared_ptr<SwapIndex>> swaps = {ext::make_shared<EuriborSwapIsdaFixA>(2 * Years, curve),
                                                           ext::make_shared<EuriborSwapIsdaFixA>(5 * Years, curve)};
    // Tuesdays, which the weekly analyses meet; the one of rates meets the 28th of January.
    const Date missing(27, January, 2015), impossible(17, February, 2015);
    Size i = 0;
    for (Date d = first; d <= last; ++d) {
        if (!TARGET().isBusinessDay(d))
            continue;
        ++i;
        const Real x = Real(i % 7) - 3.0, y = Real(i % 5) - 2.0;
        deposits[0]->addFixing(d, 0.010 + 0.0002 * x);
        if (d != missing && d != missing + 1)
            deposits[1]->addFixing(d, 0.012 + 0.0002 * y);
        swaps[0]->addFixing(d, 0.015 + 0.0001 * x + 0.0001 * y);
        swaps[1]->addFixing(d, d == impossible ? -3.0 : 0.02 - 0.0001 * x + 0.0002 * y);
    }

    forwards<Discount, LogLinear>(out, "discount", deposits, swaps, 1 * Weeks);
    forwards<ZeroYield, Linear>(out, "zero yield", deposits, swaps, 1 * Weeks);
    forwards<ForwardRate, BackwardFlat>(out, "forward rate", deposits, swaps, 1 * Weeks);

    const auto s = ext::make_shared<SequenceStatistics>(0);
    const std::vector<ext::shared_ptr<InterestRateIndex>> all = {deposits[0], deposits[1], swaps[1]};
    const HistoricalRatesAnalysis analysis(s, first, last, 2 * Days, all);
    json result = statistics(*s);
    result["skipped"] = dates(analysis.skippedDates());
    result["skipped messages"] = analysis.skippedDatesErrorMessage();
    out.addCase("rates", {{"step", 2}}, result);

    const auto annual = ext::make_shared<Euribor1Y>();
    for (Date d = first; d <= first + 7; ++d)
        if (TARGET().isBusinessDay(d))
            annual->addFixing(d, d == first + 1 ? 0.0 : 0.01);
    const HistoricalRatesAnalysis zero(s, first, first + 4, 1 * Days, {annual});
    // null stands for an infinity
    out.addCase("a rate of zero", {{"step", 1}}, {{"samples", s->samples()}, {"min", s->min()}, {"max", s->max()}});
    out.write();
    return 0;
}
