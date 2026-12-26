// migration-harness/cpp/probes/java/termstructures/yield/bond_helper_copy_probe.cpp
// A bond helper copies the bond that it is given, as an object of class Bond: the original keeps its engine and value,
// the copy hears of the same changes, and a callable bond is priced without its rights.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/experimental/callablebonds/callablebond.hpp>
#include <ql/experimental/callablebonds/treecallablebondengine.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/bonds/fixedratebond.hpp>
#include <ql/instruments/bonds/floatingratebond.hpp>
#include <ql/instruments/bonds/zerocouponbond.hpp>
#include <ql/models/shortrate/onefactormodels/hullwhite.hpp>
#include <ql/pricingengines/bond/discountingbondengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/bondhelpers.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/piecewiseyieldcurve.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    class Counter : public Observer {
      public:
        int count = 0;
        void update() override { ++count; }
    };

    struct Curve {
        ext::shared_ptr<SimpleQuote> rate;
        ext::shared_ptr<YieldTermStructure> curve;
        explicit Curve(Rate r)
        : rate(ext::make_shared<SimpleQuote>(r)),
          curve(ext::make_shared<FlatForward>(Date(16, September, 2015), Handle<Quote>(rate), Actual365Fixed())) {}
        ext::shared_ptr<PricingEngine> engine() const {
            return ext::make_shared<DiscountingBondEngine>(Handle<YieldTermStructure>(curve));
        }
    };
}

int main() {
    ReferenceWriter out("java/termstructures/yield/bond/helper/copy", QL_VERSION, "bond_helper_copy_probe");
    const Date today(16, September, 2015);
    const DayCounter thirty360 = Thirty360(Thirty360::BondBasis);
    const auto schedule = [&](Integer years) {
        return Schedule(Date(18, September, 2015), Date(18, September, 2015 + years), 1 * Years, TARGET(), Following,
                        Following, DateGeneration::Forward, false);
    };
    const auto fixed = [&](Integer years, Rate coupon) {
        return ext::make_shared<FixedRateBond>(2, 100.0, schedule(years), std::vector<Rate>{coupon}, thirty360);
    };
    const auto add = [&](const std::string& name, const std::function<json()>& f) {
        Settings::instance().evaluationDate() = today;
        json expected;
        try {
            expected = f();
        } catch (const std::exception& e) {
            expected = e.what();
        }
        out.addCase(name, json::object(), expected);
    };
    const auto quote = [](Real p) { return Handle<Quote>(ext::make_shared<SimpleQuote>(p)); };

    add("bootstrap", [&] {
        const Curve own(0.05);
        std::vector<ext::shared_ptr<Bond>> bonds = {fixed(2, 0.02), fixed(5, 0.03),
                                                    ext::make_shared<ZeroCouponBond>(2, TARGET(), 100.0, Date(18, September, 2023))};
        const std::vector<Real> prices = {101.0, 102.5, 80.0};
        std::vector<ext::shared_ptr<BondHelper>> helpers;
        json result = json::array();
        for (Size i = 0; i < bonds.size(); ++i) {
            bonds[i]->setPricingEngine(own.engine());
            result.push_back(bonds[i]->NPV());
            helpers.push_back(ext::make_shared<BondHelper>(quote(prices[i]), bonds[i]));
        }
        const PiecewiseYieldCurve<Discount, LogLinear> curve(
            today, std::vector<ext::shared_ptr<RateHelper>>(helpers.begin(), helpers.end()), Actual365Fixed());
        for (const Date& d : curve.dates())
            result.push_back(curve.discount(d));
        for (Size i = 0; i < bonds.size(); ++i) {
            result.push_back(bonds[i]->cleanPrice());
            result.push_back(helpers[i]->bond()->cleanPrice());
        }
        own.rate->setValue(0.04);
        for (Size i = 0; i < bonds.size(); ++i) {
            result.push_back(bonds[i]->NPV());
            result.push_back(helpers[i]->bond()->NPV());
        }
        return result;
    });
    add("two helpers", [&] {
        const auto bond = fixed(5, 0.03);
        BondHelper first(quote(100.0), bond), second(quote(100.0), bond, Bond::Price::Dirty);
        const Curve low(0.01), high(0.06);
        first.setTermStructure(low.curve.get());
        second.setTermStructure(high.curve.get());
        json result = {first.impliedQuote(), second.impliedQuote(), first.impliedQuote()};
        const Curve own(0.03);
        bond->setPricingEngine(own.engine());
        first.bond()->setPricingEngine(own.engine());
        for (const Real x : {bond->cleanPrice(), first.impliedQuote(), second.impliedQuote()})
            result.push_back(x);
        first.setTermStructure(high.curve.get()); // the engine that replaced its own does not follow
        result.push_back(first.impliedQuote());
        return result;
    });
    add("frozen", [&] {
        const auto bond = fixed(5, 0.03);
        const Curve own(0.05), low(0.01), high(0.06);
        bond->setPricingEngine(own.engine());
        json result = {bond->NPV()};
        bond->freeze();
        BondHelper helper(quote(100.0), bond);
        result.push_back(helper.bond()->NPV());
        helper.setTermStructure(low.curve.get());
        result.push_back(helper.bond()->NPV());
        result.push_back(helper.impliedQuote());
        result.push_back(helper.bond()->NPV());
        helper.setTermStructure(high.curve.get());
        result.push_back(helper.bond()->NPV());
        result.push_back(helper.impliedQuote());
        return result;
    });
    add("without a curve", [&] { return BondHelper(quote(100.0), fixed(5, 0.03)).impliedQuote(); });
    add("bond without a curve", [&] {
        const auto bond = fixed(5, 0.03);
        const Curve own(0.05);
        bond->setPricingEngine(own.engine());
        bond->NPV();
        return BondHelper(quote(100.0), bond).bond()->NPV();
    });
    add("callable bond", [&] {
        const Schedule dates = schedule(5);
        CallabilitySchedule rights = {ext::make_shared<Callability>(Bond::Price(100.0, Bond::Price::Clean),
                                                                    Callability::Call, dates.date(2))};
        const auto bond = ext::make_shared<CallableFixedRateBond>(2, 100.0, dates, std::vector<Rate>{0.05}, thirty360,
                                                                  Following, 100.0, Date(), rights);
        const Curve own(0.03), other(0.02);
        bond->setPricingEngine(ext::make_shared<TreeCallableFixedRateBondEngine>(
            ext::make_shared<HullWhite>(Handle<YieldTermStructure>(own.curve)), 20));
        json result = {bond->NPV()};
        BondHelper helper(quote(100.0), bond);
        helper.setTermStructure(other.curve.get());
        for (const Real x : {helper.impliedQuote(), helper.bond()->NPV(), bond->NPV()})
            result.push_back(x);
        return result;
    });
    add("notifications", [&] {
        const Curve own(0.05), forwarding(0.02), other(0.03);
        const auto index = ext::make_shared<Euribor1Y>(Handle<YieldTermStructure>(forwarding.curve));
        const auto bond = ext::make_shared<FloatingRateBond>(2, 100.0, schedule(5), index, Actual365Fixed());
        index->addFixing(today, 0.02);
        bond->setPricingEngine(own.engine());
        bond->NPV();
        BondHelper helper(quote(100.0), bond);
        const ext::shared_ptr<Bond> copy = helper.bond();
        Counter ofBond, ofCopy;
        ofBond.registerWith(bond);
        ofCopy.registerWith(copy);
        json steps = json::array();
        const auto step = [&](const std::function<void()>& change) {
            bond->NPV();
            if (steps.empty())
                helper.setTermStructure(other.curve.get());
            helper.impliedQuote();
            const int before = ofBond.count, beforeCopy = ofCopy.count;
            change();
            steps.push_back({ofBond.count - before, ofCopy.count - beforeCopy});
        };
        step([&] { own.rate->setValue(0.051); });
        step([&] { forwarding.rate->setValue(0.021); });
        step([&] { other.rate->setValue(0.031); });
        step([&] { index->addFixing(Date(15, September, 2015), 0.02); });
        step([&] { helper.setTermStructure(own.curve.get()); });
        step([&] { helper.setTermStructure(own.curve.get()); });
        step([&] { bond->setPricingEngine(other.engine()); });
        step([&] { Settings::instance().evaluationDate() = today + 1; });
        return steps;
    });
    out.write();
    return 0;
}
