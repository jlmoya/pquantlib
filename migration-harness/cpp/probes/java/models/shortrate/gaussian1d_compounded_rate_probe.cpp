// migration-harness/cpp/probes/models/shortrate/gaussian1d_compounded_rate_probe.cpp
// The rate that a Gaussian1dModel gives to an overnight coupon, for every way to observe the fixings.

#include <ql/version.hpp>
#include <ql/cashflows/overnightindexedcoupon.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/models/shortrate/onefactormodels/gsr.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("models/shortrate/gaussian1d_compounded_rate", QL_VERSION,
                        "gaussian1d_compounded_rate_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
    const Handle<YieldTermStructure> other(ext::make_shared<FlatForward>(today, 0.025, Actual360()));
    const auto model = ext::make_shared<Gsr>(curve, std::vector<Date>{Date(16, September, 2016)},
                                             std::vector<Real>{0.012, 0.009}, 0.02, 60.0);
    const auto sofr = ext::make_shared<Sofr>(curve);
    const auto lagged = ext::make_shared<OvernightIndex>("lagged", 2, EURCurrency(), TARGET(),
                                                         Thirty360(Thirty360::BondBasis), curve);

    struct Terms {
        std::string name;
        ext::shared_ptr<OvernightIndex> index;
        Natural lookback = Null<Natural>(), lockout = 0;
        bool shift = false, telescopic = false;
        RateAveraging::Type averaging = RateAveraging::Compound;
        Date rateStart, rateEnd;
    };
    const Natural own = Null<Natural>();
    const auto compound = RateAveraging::Compound;
    const std::vector<Terms> terms{
        {"plain", sofr},
        {"shift without lookback", sofr, own, 0, true},
        {"lookback of zero, shift", sofr, 0, 0, true},
        {"lookback", sofr, 5},
        {"lookback, shift", sofr, 5, 0, true},
        {"lookback, shift, lockout", sofr, 5, 2, true},
        {"lookback, shift, telescopic", sofr, 5, 0, true, true},
        {"lockout", sofr, own, 3},
        {"telescopic", sofr, own, 0, false, true},
        {"averaged", sofr, own, 0, false, false, RateAveraging::Simple},
        {"rate of another period", sofr, own, 0, false, false, compound, Date(16, June, 2016), Date(14, September, 2016)},
        {"lagged index", lagged},
        {"lagged index, shift", lagged, own, 0, true},
        {"lagged index, lookback, shift", lagged, 5, 0, true},
    };
    // The period starts on a Sunday and ends on a Saturday.
    const auto coupon = [&](const Terms& t, const Date& start, const Date& end) {
        return OvernightIndexedCoupon(end + 5, 1.0e6, start, end, t.index, 0.7, 0.001, Date(), Date(), Actual365Fixed(),
                                      t.telescopic, t.averaging, t.lookback, t.lockout, t.shift, false, t.rateStart,
                                      t.rateEnd);
    };
    const std::vector<Date> dates{Date(), today, Date(10, June, 2016), Date(16, September, 2016),
                                  Date(20, September, 2016), Date(15, November, 2016), Date(1, February, 2017)};
    const auto rate = [&](const OvernightIndexedCoupon& c, const Date& d, Real y, const Handle<YieldTermStructure>& yts) -> json {
        try {
            return model->compoundedRate(c, d, y, yts);
        } catch (const std::exception& e) {
            return e.what();
        }
    };
    for (const auto& t : terms) {
        const auto c = coupon(t, Date(18, September, 2016), Date(17, December, 2016));
        json rates = json::array();
        for (const Date& d : dates)
            for (const Real y : {-1.5, 0.0, 2.0})
                for (const auto& yts : {Handle<YieldTermStructure>(), other})
                    rates.push_back(rate(c, d, y, yts));
        out.addCase(t.name, json::object(), {{"rates", rates}});
    }
    const auto running = coupon(terms[0], Date(1, September, 2015), Date(1, December, 2015));
    json rates = json::array();
    for (const Date& d : {Date(), today, Date(1, October, 2015)})
        rates.push_back(rate(running, d, 0.0, Handle<YieldTermStructure>()));
    out.addCase("running", json::object(), {{"rates", rates}});
    out.write();
    return 0;
}
