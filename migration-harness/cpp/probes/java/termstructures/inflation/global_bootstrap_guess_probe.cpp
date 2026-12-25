// migration-harness/cpp/probes/termstructures/inflation/global_bootstrap_guess_probe.cpp
// Reference values for zero-inflation curves with GlobalBootstrap: the curve the optimizer starts from, the first time
// and after the quotes change, and the curve it finds. Covers expired helpers and two helpers on one pillar.

#include <ql/version.hpp>
#include <ql/indexes/inflation/euhicp.hpp>
#include <ql/math/interpolations/linearinterpolation.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/globalbootstrap.hpp>
#include <ql/termstructures/inflation/inflationhelpers.hpp>
#include <ql/termstructures/inflation/piecewisezeroinflationcurve.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <string>
#include <vector>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    typedef PiecewiseZeroInflationCurve<Linear, GlobalBootstrap> Curve;

    // Keeps the curve data seen by the first valuation of each bootstrap, that is the initial guess
    class Recorder : public ZeroCouponInflationSwapHelper {
      public:
        using ZeroCouponInflationSwapHelper::ZeroCouponInflationSwapHelper;
        Real impliedQuote() const override {
            if (armed) {
                armed = false;
                guess = curve->data();
            }
            return ZeroCouponInflationSwapHelper::impliedQuote();
        }
        const Curve* curve = nullptr;
        mutable bool armed = true;
        mutable std::vector<Real> guess;
    };

    struct Swap {
        Date start;
        Integer years;
        Rate rate;
    };

    json serials(const std::vector<Date>& dates) {
        json a = json::array();
        for (const Date& d : dates)
            a.push_back(d.serialNumber());
        return a;
    }

    void add(ReferenceWriter& out,
             const std::string& name,
             const std::vector<Swap>& swaps,
             CPI::InterpolationType type) {
        const Date today(4, February, 2026);
        const Date baseDate(1, November, 2025);
        const DayCounter dayCounter = Thirty360(Thirty360::BondBasis);
        Settings::instance().evaluationDate() = today;

        const auto index = ext::make_shared<EUHICPXT>();
        for (Integer month = 1; month <= 12; ++month)
            index->addFixing(Date(1, Month(month), 2025), 126.0 + 0.2 * month, true);

        std::vector<ext::shared_ptr<SimpleQuote>> quotes;
        std::vector<ext::shared_ptr<Recorder>> recorders;
        std::vector<ext::shared_ptr<BootstrapHelper<ZeroInflationTermStructure>>> helpers;
        json terms = json::array();
        for (const Swap& s : swaps) {
            quotes.push_back(ext::make_shared<SimpleQuote>(s.rate));
            recorders.push_back(ext::make_shared<Recorder>(Handle<Quote>(quotes.back()), 3 * Months, s.start,
                                                           s.start + s.years * Years, TARGET(), ModifiedFollowing,
                                                           dayCounter, index, type));
            helpers.push_back(recorders.back());
            terms.push_back(json{{"start", s.start.serialNumber()}, {"years", s.years}, {"rate", s.rate}});
        }
        const Curve curve(today, baseDate, Monthly, dayCounter, helpers, {}, 1.0e-12);
        for (const auto& r : recorders)
            r->curve = &curve;

        json steps = json::array();
        const auto record = [&](const std::string& step) {
            for (const auto& r : recorders)
                r->armed = true;
            const std::vector<Real> data = curve.data();
            steps.push_back(json{{"step", step},
                                 {"guess", recorders.back()->guess},
                                 {"dates", serials(curve.dates())},
                                 {"max_date", curve.maxDate().serialNumber()},
                                 {"data", data}});
        };
        record("first");
        for (const auto& q : quotes)
            q->setValue(q->value() + 0.0025);
        record("quotes_moved");
        for (const auto& q : quotes)
            q->setValue(q->value() - 0.0040);
        record("quotes_moved_again");
        out.addCase(name,
                    json{{"today", today.serialNumber()},
                         {"base_date", baseDate.serialNumber()},
                         {"swaps", terms},
                         {"linear", type == CPI::Linear}},
                    steps);
        index->clearFixings();
    }
}

int main() {
    ReferenceWriter out("termstructures/inflation/global_bootstrap_guess", QL_VERSION, "global_bootstrap_guess_probe");
    const Date early(6, February, 2026), late(20, February, 2026);
    for (const auto type : {CPI::Flat, CPI::Linear}) {
        const std::string suffix = type == CPI::Linear ? "/linear" : "/flat";
        add(out, "early_in_month" + suffix,
            {{early, 1, 0.0205}, {early, 2, 0.0215}, {early, 5, 0.0225}, {early, 10, 0.0235}}, type);
        add(out, "late_in_month" + suffix,
            {{late, 1, 0.0205}, {late, 2, 0.0215}, {late, 5, 0.0225}, {late, 10, 0.0235}}, type);
        add(out, "unsorted" + suffix,
            {{early, 5, 0.0225}, {early, 1, 0.0205}, {early, 10, 0.0235}, {early, 2, 0.0215}}, type);
        add(out, "expired" + suffix,
            {{Date(6, February, 2025), 1, 0.0195}, {early, 1, 0.0205}, {early, 2, 0.0215}, {early, 5, 0.0225}}, type);
        add(out, "shared_pillar" + suffix,
            {{early, 1, 0.0205}, {early, 2, 0.0215}, {early + 1, 2, 0.0235}, {early, 5, 0.0225}}, type);
    }
    out.write();
    return 0;
}
