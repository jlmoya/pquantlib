// Optionlet volatilities of another tenor on bases whose smile sections are not just their volatilities: stripped
// optionlets (the section is a spline through the strikes, the volatility is linear), sections of another volatility
// type or range of strikes than the surface, and sections without an ATM level.

#include <functional>

#include <ql/currencies/europe.hpp>
#include <ql/experimental/basismodels/tenoroptionletvts.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/math/interpolations/linearinterpolation.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/flatsmilesection.hpp>
#include <ql/termstructures/volatility/optionlet/constantoptionletvol.hpp>
#include <ql/termstructures/volatility/optionlet/strippedoptionlet.hpp>
#include <ql/termstructures/volatility/optionlet/strippedoptionletadapter.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/version.hpp>
#include "common.hpp"

using namespace QuantLib;
using json = nlohmann::json;

namespace {
    const Date today(15, January, 2024);

    json outcome(const std::function<Real()>& f) {
        try {
            return f();
        } catch (std::exception& e) {
            return e.what();
        }
    }

    ext::shared_ptr<IborIndex> ibor(const Period& tenor) {
        Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
        return ext::make_shared<IborIndex>("Ibor", tenor, 2, EURCurrency(), NullCalendar(), ModifiedFollowing, false,
                                           Actual360(), curve);
    }

    // A surface whose sections have a volatility, type, ATM level and strikes of their own.
    class Sections : public OptionletVolatilityStructure {
      public:
        Sections(VolatilityType type, Real atm)
        : OptionletVolatilityStructure(today, NullCalendar(), ModifiedFollowing, Actual365Fixed()), type_(type), atm_(atm) {}
        Date maxDate() const override { return Date::maxDate(); }
        Rate minStrike() const override { return -0.05; }
        Rate maxStrike() const override { return 0.15; }
        VolatilityType volatilityType() const override { return Normal; }

      protected:
        class Section : public FlatSmileSection {
          public:
            using FlatSmileSection::FlatSmileSection;
            Real minStrike() const override { return -0.01; }
            Real maxStrike() const override { return 0.10; }
        };
        ext::shared_ptr<SmileSection> smileSectionImpl(Time t) const override {
            const bool normal = type_ == Normal;
            return ext::make_shared<Section>(t, (normal ? 0.0060 : 0.20) + 0.001 * t, dayCounter(), atm_, type_,
                                             normal ? 0.0 : 0.02);
        }
        Volatility volatilityImpl(Time, Rate) const override { return 0.0099; }

      private:
        VolatilityType type_;
        Real atm_;
    };

    ext::shared_ptr<OptionletVolatilityStructure> stripped(VolatilityType type, Size n) {
        const std::vector<Rate> allStrikes = {-0.01, 0.0, 0.01, 0.03, 0.05, 0.08};
        const std::vector<Rate> strikes(allStrikes.begin(), allStrikes.begin() + n);
        std::vector<Date> dates;
        std::vector<std::vector<Handle<Quote>>> vols;
        for (Integer years : {1, 2, 5, 10}) {
            dates.push_back(today + years * Years);
            std::vector<Handle<Quote>> row;
            for (Size j = 0; j < n; ++j) {
                const Real x = strikes[j] - 0.03;
                const Real v = 0.0070 + 0.0001 * years - 0.01 * x + 0.8 * x * x;
                row.push_back(Handle<Quote>(ext::make_shared<SimpleQuote>(type == Normal ? v : 30.0 * v)));
            }
            vols.push_back(row);
        }
        auto optionlets = ext::make_shared<StrippedOptionlet>(0, NullCalendar(), ModifiedFollowing, ibor(3 * Months), dates,
                                                              strikes, vols, Actual365Fixed(), type,
                                                              type == Normal ? 0.0 : 0.02);
        return ext::make_shared<StrippedOptionletAdapter>(optionlets);
    }

    json values(const ext::shared_ptr<OptionletVolatilityStructure>& base, const Period& target) {
        static const std::vector<Real> times = {0.0, 30.0}, rhos = {0.2, 0.8}, betas = {0.05, 0.5};
        auto correlation = ext::make_shared<TenorOptionletVTS::TwoParameterCorrelation>(
            ext::make_shared<LinearInterpolation>(times.begin(), times.end(), rhos.begin()),
            ext::make_shared<LinearInterpolation>(times.begin(), times.end(), betas.begin()));
        const TenorOptionletVTS vts(Handle<OptionletVolatilityStructure>(base), ibor(3 * Months), ibor(target), correlation);
        json result;
        for (Time t : {1.0, 4.0, 8.5}) {
            const auto section = vts.smileSection(t);
            json vols = json::array();
            for (Rate k : {-0.005, 0.005, 0.02, 0.04, 0.06})
                vols.push_back(outcome([&] { return section->volatility(k); }));
            result.push_back({{"min strike", section->minStrike()},
                              {"max strike", section->maxStrike()},
                              {"atm", section->atmLevel()},
                              {"section", vols},
                              {"surface", outcome([&] { return vts.volatility(t, 0.02); })},
                              {"variance", outcome([&] { return vts.blackVariance(t, 0.02); })}});
        }
        return result;
    }
}

int main() {
    jqml_harness::ReferenceWriter out("experimental/basismodels/tenor/optionlets", QL_VERSION, "tenor_optionlets_probe");
    Settings::instance().evaluationDate() = today;
    const json inputs{{"times", {1.0, 4.0, 8.5}}, {"strikes", {-0.005, 0.005, 0.02, 0.04, 0.06}}, {"targets", {"6M", "12M"}}};
    const auto add = [&](const std::string& name, const ext::shared_ptr<OptionletVolatilityStructure>& base) {
        out.addCase(name, inputs, json{{"6M", values(base, 6 * Months)}, {"12M", values(base, 12 * Months)}});
    };
    add("stripped, 6 strikes", stripped(Normal, 6));
    add("stripped, 3 strikes", stripped(Normal, 3));
    add("stripped, lognormal", stripped(ShiftedLognormal, 6));
    add("normal sections", ext::make_shared<Sections>(Normal, 0.03));
    add("lognormal sections", ext::make_shared<Sections>(ShiftedLognormal, 0.03));
    add("lognormal sections without atm", ext::make_shared<Sections>(ShiftedLognormal, Null<Real>()));
    for (const VolatilityType type : {Normal, ShiftedLognormal})
        add(type == Normal ? "constant, normal" : "constant, lognormal",
            ext::make_shared<ConstantOptionletVolatility>(today, NullCalendar(), ModifiedFollowing, 0.0070, Actual365Fixed(),
                                                          type));
    out.write();
    return 0;
}
