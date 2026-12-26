// migration-harness/cpp/probes/java/experimental/credit/credit_messages_probe.cpp
// What the classes of ql/experimental/credit refuse and with which words, and the results next to these checks:
// one-factor copulas and latent models on a quote, simulated default times over long horizons, the keys of a pool.

#include <ql/currencies/europe.hpp>
#include <ql/experimental/credit/basecorrelationstructure.hpp>
#include <ql/experimental/credit/basket.hpp>
#include <ql/experimental/credit/cdo.hpp>
#include <ql/experimental/credit/constantlosslatentmodel.hpp>
#include <ql/experimental/credit/interpolatedaffinehazardratecurve.hpp>
#include <ql/experimental/credit/onefactorgaussiancopula.hpp>
#include <ql/experimental/credit/onefactorstudentcopula.hpp>
#include <ql/experimental/credit/randomdefaultmodel.hpp>
#include <ql/experimental/credit/recoveryratequote.hpp>
#include <ql/math/interpolations/backwardflatinterpolation.hpp>
#include <ql/math/interpolations/bilinearinterpolation.hpp>
#include <ql/math/interpolations/linearinterpolation.hpp>
#include <ql/models/shortrate/onefactormodels/coxingersollross.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/credit/flathazardrate.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <ql/version.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    const Date today(16, September, 2015);

    std::string message(const std::function<void()>& f) {
        try {
            f();
        } catch (const std::exception& e) {
            return e.what();
        }
        return "none";
    }

    Handle<Quote> quote(Real value) { return Handle<Quote>(ext::make_shared<SimpleQuote>(value)); }

    Handle<DefaultProbabilityTermStructure> hazard(Real rate) {
        auto curve = ext::make_shared<FlatHazardRate>(today, quote(rate), Actual365Fixed());
        curve->enableExtrapolation();
        return Handle<DefaultProbabilityTermStructure>(curve);
    }

    void baseCorrelation(ReferenceWriter& out) {
        typedef BaseCorrelationTermStructure<BilinearInterpolation> Structure;
        auto make = [](const std::vector<Period>& tenors, const std::vector<Real>& losses, Size rows, Size columns) {
            std::vector<std::vector<Handle<Quote>>> correlations(rows, std::vector<Handle<Quote>>(columns, quote(0.3)));
            return ext::make_shared<Structure>(2, TARGET(), ModifiedFollowing, tenors, losses, correlations, Actual365Fixed());
        };
        const std::vector<std::vector<Period>> tenors = {
            {-1 * Months, 5 * Years}, {0 * Days, 5 * Years}, {5 * Years, 18 * Months}, {1 * Years, 12 * Months}};
        for (Size i = 0; i < tenors.size(); ++i)
            out.addCase("base correlation, tenors " + std::to_string(i), {{"check", "tenors"}, {"case", i}},
                        message([&] { make(tenors[i], {0.03, 0.06}, 2, 2); }));
        const std::vector<std::vector<Real>> losses = {{0.0, 0.06}, {-0.015, 0.06}, {1.25, 1.5}, {0.03, 0.03},
                                                       {0.03, 0.06, 0.0575}, {0.03, 1.0625}, {0.03, 1.0}};
        for (Size i = 0; i < losses.size(); ++i) {
            std::vector<Period> years;
            for (Size j = 1; j <= losses[i].size(); ++j)
                years.push_back(Integer(j) * Years);
            out.addCase("base correlation, losses " + std::to_string(i), {{"check", "losses"}, {"levels", losses[i]}},
                        message([&] { make(years, losses[i], years.size(), years.size())->checkLosses(); }));
        }
        out.addCase("base correlation, rows", {{"check", "size"}, {"rows", 3}, {"columns", 2}},
                    message([&] { make({1 * Years, 5 * Years}, {0.03, 0.06}, 3, 2); }));
        out.addCase("base correlation, columns", {{"check", "size"}, {"rows", 2}, {"columns", 3}},
                    message([&] { make({1 * Years, 5 * Years}, {0.03, 0.06}, 2, 3); }));
    }

    typedef std::function<ext::shared_ptr<OneFactorCopula>(const Handle<Quote>&)> MakeCopula;

    std::vector<std::pair<std::string, MakeCopula>> copulas() {
        return {{"Gaussian", [](const Handle<Quote>& q) { return ext::make_shared<OneFactorGaussianCopula>(q); }},
                {"Gaussian, 10", [](const Handle<Quote>& q) { return ext::make_shared<OneFactorGaussianCopula>(q, 10.0, 200); }},
                {"Student", [](const Handle<Quote>& q) { return ext::make_shared<OneFactorStudentCopula>(q, 5, 4); }},
                {"Gaussian Student", [](const Handle<Quote>& q) { return ext::make_shared<OneFactorGaussianStudentCopula>(q, 5); }},
                {"Student Gaussian", [](const Handle<Quote>& q) { return ext::make_shared<OneFactorStudentGaussianCopula>(q, 4); }}};
    }

    void oneFactorCopulas(ReferenceWriter& out) {
        for (const auto& [name, make] : copulas()) {
            for (Real correlation : {-1.25, 1.5})
                out.addCase(name + " copula, correlation " + std::to_string(correlation),
                            {{"copula", name}, {"correlation", correlation}},
                            message([&, make = make] { make(quote(correlation)); }));
            for (Real correlation : {0.0, 0.3, 1.0}) {
                const auto copula = make(quote(correlation));
                json messages = json::array();
                for (Real tolerance : {0.5, 0.1, 0.05, 0.02, 0.01, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-9})
                    messages.push_back(message([&] { copula->checkMoments(tolerance); }));
                out.addCase(name + " copula, moments at " + std::to_string(correlation),
                            {{"copula", name}, {"correlation", correlation}, {"moments", true}}, messages);
            }
            // the correlation is read from the quote and checked in the constructor only
            const auto q = ext::make_shared<SimpleQuote>(0.3);
            const auto copula = make(Handle<Quote>(q));
            json values = json::array();
            for (Real correlation : {0.3, 0.6}) {
                q->setValue(correlation);
                values.push_back({{"correlation", copula->correlation()}, {"y", copula->inverseCumulativeY(0.02)},
                                  {"conditional", copula->conditionalProbability(0.02, -1.5)}});
            }
            q->setValue(1.5);
            out.addCase(name + " copula on a quote", {{"copula", name}, {"quote", true}},
                        {{"values", values}, {"correlation", copula->correlation()},
                         {"probability", message([&] { copula->integral(1.5); })}});
        }
        out.addCase("Student copula, 2 degrees of freedom", {{"degrees", true}},
                    {message([] { OneFactorStudentCopula(quote(0.3), 2, 5); }),
                     message([] { OneFactorStudentCopula(quote(0.3), 5, 2); }),
                     message([] { OneFactorGaussianStudentCopula(quote(0.3), 2); }),
                     message([] { OneFactorStudentGaussianCopula(quote(0.3), 2); })});
    }

    ext::shared_ptr<Pool> pool(const std::vector<std::string>& names, const std::vector<Real>& rates) {
        auto p = ext::make_shared<Pool>();
        const NorthAmericaCorpDefaultKey key(EURCurrency(), SeniorSec, Period(), 1.0);
        for (Size i = 0; i < names.size(); ++i)
            p->add(names[i], Issuer({{key, hazard(rates[i])}}), key);
        return p;
    }

    void randomDefaults(ReferenceWriter& out) {
        const std::vector<std::string> names = {"a", "b", "c", "d"};
        const std::vector<Real> rates = {0.02, 0.5, 1e-4, 30.0};
        for (Real tmax : {5.0, 50.0, 1000.0, 1e7, 1e12, 1e20, 1e30, QL_MAX_REAL})
            for (Real correlation : {0.3, 1.0}) {
                const auto p = pool(names, rates);
                const auto copula = Handle<OneFactorCopula>(ext::make_shared<OneFactorGaussianCopula>(quote(correlation)));
                GaussianRandomDefaultModel model(p, p->defaultKeys(), copula, 1e-6, 42);
                json paths = json::array();
                const std::string m = message([&] {
                    for (int i = 0; i < 3; ++i) {
                        model.nextSequence(tmax);
                        json times = json::array();
                        for (const auto& name : names)
                            times.push_back(p->getTime(name));
                        paths.push_back(times);
                    }
                });
                out.addCase("default times to " + std::to_string(tmax) + " at " + std::to_string(correlation),
                            {{"tmax", tmax}, {"correlation", correlation}, {"times", true}}, {{"paths", paths}, {"message", m}});
            }
    }

    void latentModels(ReferenceWriter& out) {
        const auto g = LatentModelIntegrationType::GaussianQuadrature;
        out.addCase("latent model, sizes", {{"model", "sizes"}},
                    {message([&] { GaussianConstantLossLM(quote(0.3), {0.4, 0.4}, g, 3, 0); }),
                     message([&] { GaussianConstantLossLM({{0.5}, {0.5}, {0.5}}, {0.4, 0.4}, g, 0); }),
                     message([&] { GaussianConstantLossLM({{0.5}, {0.5, 0.1}}, {0.4, 0.4}, g, 0); }),
                     message([&] { GaussianConstantLossLM(quote(1.0), {0.4, 0.4}, g, 2, 0); })});

        const std::vector<std::string> names = {"a", "b", "c"};
        const Date date = today + 5 * Years;
        for (const std::string& kind : {std::string("Gaussian"), std::string("Student")}) {
            const auto correlation = ext::make_shared<SimpleQuote>(0.3);
            const auto basket = ext::make_shared<Basket>(today, names, std::vector<Real>(3, 100.0), pool(names, {0.02, 0.05, 0.01}));
            if (kind == "Gaussian")
                basket->setLossModel(ext::make_shared<ConstantLossModel<GaussianCopulaPolicy>>(
                    Handle<Quote>(correlation), std::vector<Real>{0.4, 0.3, 0.2}, g, 3, 0));
            else {
                TCopulaPolicy::initTraits orders;
                orders.tOrders = {5, 7};
                basket->setLossModel(ext::make_shared<ConstantLossModel<TCopulaPolicy>>(
                    Handle<Quote>(correlation), std::vector<Real>{0.4, 0.3, 0.2}, g, 3, orders));
            }
            json values = json::array();
            for (Real c : {0.3, 0.6}) {
                correlation->setValue(c);
                values.push_back({basket->probAtLeastNEvents(1, date), basket->probAtLeastNEvents(2, date),
                                  basket->defaultCorrelation(date, 0, 1), basket->recoveryRate(date, 1)});
            }
            out.addCase(kind + " latent model on a quote", {{"model", kind}}, values);
        }
    }

    void pools(ReferenceWriter& out) {
        Pool p;
        auto seniorities = [&] {
            json s = json::array();
            for (const auto& key : p.defaultKeys())
                s.push_back(Integer(key.seniority()));
            return s;
        };
        const Issuer issuer({{NorthAmericaCorpDefaultKey(EURCurrency(), SecDom), hazard(0.02)}});
        p.add("zeta", issuer, NorthAmericaCorpDefaultKey(EURCurrency(), SecDom));
        p.add("Beta", issuer, NorthAmericaCorpDefaultKey(EURCurrency(), SnrFor));
        p.add("alpha", issuer, NorthAmericaCorpDefaultKey(EURCurrency(), SubLT2));
        json steps = json::array({{{"names", p.names()}, {"seniorities", seniorities()}}});
        p.clear();
        p.add("gamma", issuer);
        steps.push_back({{"names", p.names()}, {"seniorities", seniorities()}});
        const DefaultProbKey key = p.defaultKey("gamma");
        const auto failure = ext::dynamic_pointer_cast<FailureToPay>(key.eventTypes()[0]);
        out.addCase("keys of a pool", {{"pool", true}},
                    {{"steps", steps}, {"events", key.eventTypes().size()}, {"amount", failure->amountRequired()},
                     {"missing", message([&] { p.defaultKey("alpha"); })}});
    }

    template <class Interpolator>
    void affineCurve(ReferenceWriter& out, const std::string& interpolation) {
        const auto model = ext::make_shared<CoxIngersollRoss>(0.02, 0.04, 0.5, 0.1, true);
        const Date first(30, October, 2015);
        const std::vector<std::pair<std::vector<Date>, std::vector<Real>>> nodes = {
            {{first}, {0.01}},
            {{first}, {0.01, 0.02}},
            {{first, first + 1}, {0.01, 0.02}},
            {{first, first + 90, first + 60}, {0.01, 0.02, 0.03}},
            {{first, first + 90, first + 90}, {0.01, 0.02, 0.03}},
            {{first, first + 90, first + 400}, {0.01, 0.02}},
            {{first, first + 90, first + 400}, {0.01, -0.02, 0.03}}};
        for (Size i = 0; i < nodes.size(); ++i) {
            for (bool thirty : {false, true}) {
                const DayCounter counter = thirty ? DayCounter(Thirty360(Thirty360::BondBasis)) : DayCounter(Actual365Fixed());
                json dates = json::array(), values = json::array();
                for (const Date& d : nodes[i].first)
                    dates.push_back(d.serialNumber());
                const std::string text = message([&] {
                    const InterpolatedAffineHazardRateCurve<Interpolator> curve(nodes[i].first, nodes[i].second, counter, model);
                    for (Time t : {0.0, 0.1, 0.5, 3.0}) {
                        values.push_back(curve.hazardRate(t, true));
                        values.push_back(curve.survivalProbability(t, true));
                    }
                });
                out.addCase("affine curve, " + interpolation + ", nodes " + std::to_string(i) + (thirty ? ", 30/360" : ""),
                            {{"affine", interpolation}, {"dates", dates}, {"rates", nodes[i].second}, {"thirty", thirty}},
                            text == "none" ? values : json(text));
            }
        }
    }

    void others(ReferenceWriter& out) {
        out.addCase("default types", {{"types", true}},
                    {message([] { DefaultType(AtomicDefault::Restructuring, Restructuring::NoRestructuring); }),
                     message([] { DefaultType(AtomicDefault::Bankruptcy, Restructuring::FullRestructuring); }),
                     message([] { DefaultType(AtomicDefault::Restructuring, Restructuring::AnyRestructuring); })});

        const auto names = std::vector<std::string>{"a", "b"};
        const auto two = pool(names, {0.02, 0.03});
        auto basket = [&](const std::vector<Real>& notionals, Real attachment, Real detachment) {
            return message([&] { Basket(today, names, notionals, two, attachment, detachment); });
        };
        out.addCase("baskets", {{"baskets", true}},
                    {basket({}, 0.0, 1.0), basket({1.0, 1.0}, 0.5, 0.25), basket({1.0, 1.0}, -0.5, 0.25),
                     basket({1.0, 1.0}, 0.5, 1.25), basket({1.0}, 0.0, 1.0)});

        const Handle<YieldTermStructure> discount(ext::make_shared<FlatForward>(today, 0.03, Actual360()));
        const Handle<OneFactorCopula> copula(ext::make_shared<OneFactorGaussianCopula>(quote(0.3)));
        const Schedule schedule = MakeSchedule().from(today).to(today + 2 * Years).withTenor(6 * Months).withCalendar(TARGET());
        auto cdo = [&](Real attachment, Real detachment, const std::vector<Real>& nominals, Size size) {
            return message([&] {
                CDO(attachment, detachment, nominals, std::vector<Handle<DefaultProbabilityTermStructure>>(size, hazard(0.02)),
                    copula, true, schedule, 0.02, Actual360(), 0.4, 0.0, discount, 20);
            });
        };
        out.addCase("CDOs", {{"cdos", true}},
                    {cdo(0.0, 0.1, {1.0}, 0), cdo(-0.1, 0.1, {1.0}, 2), cdo(0.1, 0.1, {1.0}, 2), cdo(0.1, 1.5, {1.0}, 2),
                     cdo(0.0, 0.1, {1.0, 1.0, 1.0}, 2), cdo(0.0, 0.1, {1.0}, 2)});

        const Real recoveries[] = {0.7, 0.45, 0.25};
        json map = json::object();
        for (const auto& [seniority, recovery] : RecoveryRateQuote::makeIsdaMap(recoveries))
            map[std::to_string(int(seniority))] = recovery;
        out.addCase("recoveries by seniority", {{"recoveries", {0.7, 0.45, 0.25}}}, map);

        for (Real correlation : {0.0, 0.3, 0.7, 1.0})
            for (Real y : {-1.2, 0.0, 0.8})
                out.addCase("cumulative Y by sums", {{"correlation", correlation}, {"summed to", y}},
                            OneFactorGaussianCopula(quote(correlation)).testCumulativeY(y));
    }
}

int main() {
    ReferenceWriter out("experimental/credit/credit_messages", QL_VERSION, "credit_messages_probe");
    Settings::instance().evaluationDate() = today;
    baseCorrelation(out);
    oneFactorCopulas(out);
    randomDefaults(out);
    latentModels(out);
    pools(out);
    affineCurve<BackwardFlat>(out, "backward flat");
    affineCurve<Linear>(out, "linear");
    others(out);
    out.write();
    return 0;
}
