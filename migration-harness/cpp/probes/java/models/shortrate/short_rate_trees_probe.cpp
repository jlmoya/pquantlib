// migration-harness/cpp/probes/models/shortrate/short_rate_trees_probe.cpp
// The trees that G2 and Black-Karasinski build, node by node, and what they give for swaptions, swaps, caps and discount
// bonds. The dynamics of Black-Karasinski fit the model again, on fifty steps up to the end of the curve.

#include <ql/version.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/discretizedasset.hpp>
#include <ql/exercise.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/capfloor.hpp>
#include <ql/instruments/swaption.hpp>
#include <ql/instruments/vanillaswap.hpp>
#include <ql/methods/lattices/trinomialtree.hpp>
#include <ql/models/shortrate/onefactormodels/blackkarasinski.hpp>
#include <ql/models/shortrate/twofactormodels/g2.hpp>
#include <ql/pricingengines/capfloor/treecapfloorengine.hpp>
#include <ql/pricingengines/swap/treeswapengine.hpp>
#include <ql/pricingengines/swaption/treeswaptionengine.hpp>
#include <ql/processes/ornsteinuhlenbeckprocess.hpp>
#include <ql/processes/stochasticprocessarray.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json numbers(const Array& a) {
        return std::vector<Real>(a.begin(), a.end());
    }

    // the nodes of the first slices of a lattice, as its rollback and its state prices use them
    template <class Tree>
    json nodes(const ext::shared_ptr<Lattice>& lattice, Size branches, Size slices) {
        const auto tree = ext::dynamic_pointer_cast<Tree>(lattice);
        json result = json::array();
        for (Size i = 0; i < slices; i++) {
            json discounts = json::array(), probabilities = json::array(), descendants = json::array();
            for (Size j = 0; j < tree->size(i); j++) {
                discounts.push_back(tree->discount(i, j));
                for (Size b = 0; b < branches; b++) {
                    probabilities.push_back(tree->probability(i, j, b));
                    descendants.push_back(tree->descendant(i, j, b));
                }
            }
            result.push_back({{"size", tree->size(i)}, {"discounts", discounts}, {"probabilities", probabilities},
                              {"descendants", descendants}, {"state prices", numbers(tree->statePrices(i))}});
        }
        return result;
    }

    Real bond(const ext::shared_ptr<Lattice>& lattice, Time maturity) {
        DiscretizedDiscountBond asset;
        asset.initialize(lattice, maturity);
        asset.rollback(0.0);
        return asset.presentValue();
    }

    // a model with the numerical fit that a tree for one factor offers itself
    class Fitted : public BlackKarasinski {
      public:
        Fitted(const Handle<YieldTermStructure>& curve, Real a, Real sigma)
        : BlackKarasinski(curve, a, sigma), a_(a), sigma_(sigma) {}
        ext::shared_ptr<Lattice> tree(const TimeGrid& grid) const override {
            TermStructureFittingParameter phi(termStructure());
            const auto dynamics = ext::make_shared<Rates>(phi, a_, sigma_);
            const auto trinomial = ext::make_shared<TrinomialTree>(dynamics->process(), grid);
            return ext::make_shared<ShortRateTree>(
                trinomial, dynamics,
                ext::dynamic_pointer_cast<TermStructureFittingParameter::NumericalImpl>(phi.implementation()), grid);
        }

      private:
        class Rates : public ShortRateDynamics {
          public:
            Rates(Parameter phi, Real a, Real sigma)
            : ShortRateDynamics(ext::make_shared<OrnsteinUhlenbeckProcess>(a, sigma)), phi_(std::move(phi)) {}
            Real variable(Time t, Rate r) const override { return std::log(r) - phi_(t); }
            Real shortRate(Time t, Real x) const override { return std::exp(x + phi_(t)); }

          private:
            Parameter phi_;
        };
        Real a_, sigma_;
    };
}

int main() {
    ReferenceWriter out("models/shortrate/short_rate_trees", QL_VERSION, "short_rate_trees_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual365Fixed();
    const Handle<YieldTermStructure> curve(ext::make_shared<ZeroCurve>(
        std::vector<Date>{today, today + 1 * Years, today + 3 * Years, today + 5 * Years, today + 10 * Years},
        std::vector<Rate>{0.01, 0.015, 0.022, 0.026, 0.031}, dc));
    const auto add = [&](const std::string& name, const std::function<json()>& f) {
        try {
            out.addCase(name, json::object(), f());
        } catch (const std::exception& e) {
            out.addCase(name, json::object(), e.what());
        }
    };
    const std::vector<Time> times = {0.4, 1.0, 1.1, 2.5};
    const TimeGrid grid(times.begin(), times.end(), 10);
    const auto g2 = [&](Real rho) { return ext::make_shared<G2>(curve, 0.1, 0.01, 0.25, 0.013, rho); };

    for (const Real rho : {-0.6, 0.0, 0.35}) {
        const std::string name = "g2/" + std::string(rho < 0.0 ? "negative" : rho > 0.0 ? "positive" : "no") + " correlation/";
        const auto tree = g2(rho)->tree(grid);
        add(name + "nodes", [&] { return nodes<TwoFactorModel::ShortRateTree>(tree, 9, 4); });
        add(name + "discount bonds", [&] { return json{bond(tree, 0.4), bond(tree, 1.1), bond(tree, 2.5)}; });
        add(name + "process", [&] {
            const auto dynamics = g2(rho)->dynamics();
            const auto process = dynamics->process();
            const Array x = {0.01, -0.02};
            const auto matrix = [](const Matrix& m) { return std::vector<Real>(m.begin(), m.end()); };
            return json{{"size", process->size()},
                        {"factors", process->factors()},
                        {"start", numbers(process->initialValues())},
                        {"drift", numbers(process->drift(1.0, x))},
                        {"diffusion", matrix(process->diffusion(1.0, x))},
                        {"covariance", matrix(process->covariance(1.0, x, 0.5))},
                        {"short rate", dynamics->shortRate(1.0, 0.01, -0.02)}};
        });
    }
    add("g2/grid of the lattice", [&] { return numbers(g2(0.1)->tree(grid)->grid(1.0)); });
    add("g2/after the last time", [&] { return bond(g2(0.1)->tree(grid), 3.0); });

    const auto rates = [](const ext::shared_ptr<OneFactorModel::ShortRateDynamics>& dynamics, const TimeGrid& g) {
        json result = json::array();
        for (Size i = 0; i + 1 < g.size(); i++)
            result.push_back(dynamics->shortRate(g[i], 0.1));
        return result;
    };
    const TimeGrid whole(curve->maxTime(), 50);
    for (const bool own : {true, false}) {
        const std::string name = own ? "black-karasinski/" : "numerical fit/";
        const auto model = own ? ext::make_shared<BlackKarasinski>(curve, 0.1, 0.25)
                               : ext::shared_ptr<BlackKarasinski>(ext::make_shared<Fitted>(curve, 0.1, 0.25));
        const auto tree = model->tree(grid);
        add(name + "nodes", [&] { return nodes<OneFactorModel::ShortRateTree>(tree, 3, grid.size() - 1); });
        add(name + "discount bonds", [&] { return json{bond(tree, 0.4), bond(tree, 1.1), bond(tree, 2.5)}; });
    }
    {
        const auto model = ext::make_shared<BlackKarasinski>(curve, 0.1, 0.25);
        const auto dynamics = model->dynamics();
        add("black-karasinski/short rates", [&] { return rates(dynamics, whole); });
        add("black-karasinski/variable", [&] { return dynamics->variable(whole[3], 0.04); });
        add("black-karasinski/between the times", [&] { return dynamics->shortRate(0.123, 0.0); });
        const auto tree = model->tree(grid);
        add("black-karasinski/dynamics after a tree", [&] { return dynamics->shortRate(whole[3], 0.0); });
        add("black-karasinski/dynamics on the grid of the tree", [&] { return rates(dynamics, grid); });
        model->dynamics();
        add("black-karasinski/tree after new dynamics", [&] { return bond(tree, 2.5); });
        Array parameters = {0.2, 0.15};
        model->setParams(parameters);
        add("black-karasinski/other parameters", [&] { return rates(model->dynamics(), whole); });
    }

    const auto euribor = ext::make_shared<Euribor6M>(curve);
    const TARGET calendar;
    const Date expiry = calendar.advance(today, 1 * Years), start = calendar.advance(expiry, 2 * Days);
    const auto schedule = [&](const Period& tenor) {
        return Schedule(start, calendar.advance(start, 5 * Years), tenor, calendar, ModifiedFollowing,
                        ModifiedFollowing, DateGeneration::Forward, false);
    };
    const Schedule annual = schedule(1 * Years), semiannual = schedule(6 * Months);
    std::vector<Time> mandatory = {dc.yearFraction(today, expiry)};
    for (const Date& d : semiannual.dates())
        mandatory.push_back(dc.yearFraction(today, d));
    const TimeGrid given(mandatory.begin(), mandatory.end(), 20);
    const Leg leg = IborLeg(semiannual, euribor).withNotionals(1.0e6).withPaymentDayCounter(Actual360());
    for (const bool two : {true, false}) {
        const auto model = two ? ext::shared_ptr<ShortRateModel>(g2(-0.6))
                               : ext::shared_ptr<ShortRateModel>(ext::make_shared<BlackKarasinski>(curve, 0.1, 0.25));
        const std::string name = two ? "g2/" : "black-karasinski/";
        for (const Swap::Type type : {Swap::Payer, Swap::Receiver}) {
            const std::string side = type == Swap::Payer ? "payer" : "receiver";
            const auto swap = ext::make_shared<VanillaSwap>(type, 1.0e6, annual, 0.032, Thirty360(Thirty360::BondBasis),
                                                            semiannual, euribor, 0.0, Actual360());
            for (const bool several : {false, true}) {
                Swaption swaption(swap, several ? ext::shared_ptr<Exercise>(ext::make_shared<BermudanExercise>(
                                                      std::vector<Date>{expiry, annual.date(1), annual.date(3)}))
                                                : ext::make_shared<EuropeanExercise>(expiry));
                const std::string option = std::string(several ? "bermudan " : "european ") + side + " swaption";
                swaption.setPricingEngine(ext::make_shared<TreeSwaptionEngine>(model, 20));
                add(name + option, [&] { return swaption.NPV(); });
                swaption.setPricingEngine(ext::make_shared<TreeSwaptionEngine>(model, given));
                add(name + option + " on a grid", [&] { return swaption.NPV(); });
            }
            swap->setPricingEngine(ext::make_shared<TreeVanillaSwapEngine>(model, 20));
            add(name + side + " swap", [&] { return swap->NPV(); });
        }
        Cap cap(leg, {0.032});
        cap.setPricingEngine(ext::make_shared<TreeCapFloorEngine>(model, 20));
        add(name + "cap", [&] { return cap.NPV(); });
    }
    out.write();
    return 0;
}
