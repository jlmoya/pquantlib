// probe: v143_pe_markovswaption
//
// MarkovFunctional::swaptionPriceInternal is private. This is its body, line by
// line, with the public functions of the model: the value of the swaption that
// MarkovFunctionalSwaptionEngine of the port gives.
//
// Reference: migration-harness/references/v143/pe/markovswaption.json

#include <ql/quantlib.hpp>
#include <nlohmann/json.hpp>

#include <iostream>

using namespace QuantLib;
using json = nlohmann::json;
using Settings_ = MarkovFunctional::ModelSettings;

Real price(const MarkovFunctional& m, const ext::shared_ptr<SwapIndex>& index, Option::Type type,
           const Date& expiry, const Period& tenor, Rate strike, int points, int adjustments) {
    const Real stdDevs = 5.0;
    const Time t = m.termStructure()->timeFromReference(expiry);
    const Array yg = m.yGrid(stdDevs, points, t, 0.0, 0.0), z = m.yGrid(stdDevs, points);
    Array p(yg.size());
    for (Size i = 0; i < yg.size(); ++i) {
        const Real annuity = m.swapAnnuity(expiry, tenor, expiry, yg[i], index);
        const Rate atm = m.swapRate(expiry, tenor, expiry, yg[i], index);
        p[i] = annuity * std::max((type == Option::Call ? 1.0 : -1.0) * (atm - strike), 0.0) / m.numeraire(t, yg[i]);
    }
    CubicInterpolation f(z.begin(), z.end(), p.begin(), CubicInterpolation::Spline, true,
                         CubicInterpolation::Lagrange, 0.0, CubicInterpolation::Lagrange, 0.0);
    const auto integral = [&](Size i, Real from, Real to) {
        return Gaussian1dModel::gaussianShiftedPolynomialIntegral(0.0, f.cCoefficients()[i], f.bCoefficients()[i],
                                                                  f.aCoefficients()[i], p[i], z[i], from, to);
    };
    Real sum = 0.0;
    for (Size i = 0; i < z.size() - 1; ++i)
        sum += integral(i, z[i], z[i + 1]);
    const Size n = z.size();
    if ((adjustments & Settings_::NoPayoffExtrapolation) == 0) {
        if ((adjustments & Settings_::ExtrapolatePayoffFlat) != 0) {
            sum += Gaussian1dModel::gaussianShiftedPolynomialIntegral(0.0, 0.0, 0.0, 0.0, p[n - 2], z[n - 2], z[n - 1], 100.0);
            sum += Gaussian1dModel::gaussianShiftedPolynomialIntegral(0.0, 0.0, 0.0, 0.0, p[0], z[0], -100.0, z[0]);
        } else if (type == Option::Call)
            sum += integral(n - 2, z[n - 1], 100.0);
        else
            sum += integral(0, -100.0, z[0]);
    }
    return m.numeraire(0.0, 0.0) * sum;
}

int main() {
    const Date today(14, May, 2026);
    Settings::instance().evaluationDate() = today;
    const Actual365Fixed dc;
    const TARGET calendar;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, dc));
    const std::vector<Date> expiries{calendar.advance(today, 1 * Years), calendar.advance(today, 2 * Years),
                                     calendar.advance(today, 3 * Years)};
    const Period tenor = 10 * Years;
    const ext::shared_ptr<SwapIndex> index = ext::make_shared<EuriborSwapIsdaFixA>(tenor, curve, curve);
    const Handle<SwaptionVolatilityStructure> vol(
        ext::make_shared<ConstantSwaptionVolatility>(today, calendar, ModifiedFollowing, 0.20, dc));

    json cases = json::array();
    const std::vector<std::pair<std::string, int>> adjustments{{"NoPayoffExtrapolation", Settings_::NoPayoffExtrapolation},
                                                               {"ExtrapolatePayoffFlat", Settings_::ExtrapolatePayoffFlat},
                                                               {"AdjustNone", Settings_::AdjustNone}};
    for (const auto& a : adjustments) {
        const MarkovFunctional model(curve, 0.01, expiries, std::vector<Real>(4, 0.01), vol, expiries,
                                     std::vector<Period>(3, tenor), index,
                                     Settings_(32, 5.0, 16, 1.0e-5, 1.0e-7, 0.001, 1.5, a.second));
        for (int points : {32, 64})
            for (const auto& o : {std::pair<Option::Type, Rate>(Option::Call, 0.03), {Option::Call, 0.05}, {Option::Put, 0.01}})
                cases.push_back({{"adjustment", a.first}, {"grid_points", points},
                                 {"type", o.first == Option::Call ? "Payer" : "Receiver"}, {"strike", o.second},
                                 {"npv", price(model, index, o.first, expiries[0], tenor, o.second, points, a.second)}});
    }
    std::cout << json{{"swaptions", cases}}.dump(1) << std::endl;
    return 0;
}
