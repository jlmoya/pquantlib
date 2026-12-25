// The classes whose C++ versions take gamma, chi-squared and Student's t functions from Boost.

#include <ql/version.hpp>
#include <ql/experimental/math/gaussiannoncentralchisquaredpolynomial.hpp>
#include <ql/experimental/math/tcopulapolicy.hpp>
#include <ql/experimental/models/squarerootclvmodel.hpp>
#include <ql/experimental/volatility/noarbsabr.hpp>
#include <ql/math/integrals/gaussianquadratures.hpp>
#include <ql/methods/finitedifferences/utilities/cevrndcalculator.hpp>
#include <ql/methods/finitedifferences/utilities/squarerootprocessrndcalculator.hpp>
#include <ql/pricingengines/vanilla/analyticcevengine.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/processes/hestonprocess.hpp>
#include <ql/processes/squarerootprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../../../common.hpp"

using namespace QuantLib;
using jqml_harness::ReferenceWriter;
using json = nlohmann::json;

namespace {

    std::vector<Real> toVector(const Array& a) {
        return std::vector<Real>(a.begin(), a.end());
    }

    const std::vector<Real> probabilities = {1.0e-6, 0.001, 0.05, 0.3, 0.5, 0.8, 0.99, 0.99999};

    void squareRootProcess(ReferenceWriter& out) {
        // v0, kappa, theta, sigma; the last has a stationary shape of 200
        const Real sets[][4] = {{0.17, 1.0, 0.09, 0.2}, {0.04, 0.5, 0.04, 1.0}, {0.09, 1.2, 0.08, 1.8},
                                {0.05, 4.0, 0.1, 0.0632455532033676}};
        int n = 0;
        for (const auto& s : sets) {
            ++n;
            const SquareRootProcessRNDCalculator c(s[0], s[1], s[2], s[3]);
            for (Time t : {0.01, 0.75, 10.0}) {
                std::vector<Real> v, pdf, cdf, inverse;
                for (Real r : {0.01, 0.5, 0.9, 1.0, 1.3, 3.0}) {
                    v.push_back(r * s[0]);
                    pdf.push_back(c.pdf(v.back(), t));
                    cdf.push_back(c.cdf(v.back(), t));
                }
                for (Real q : probabilities)
                    inverse.push_back(c.invcdf(q, t));
                out.addCase("square_root/" + std::to_string(n) + "/" + std::to_string(t),
                            json{{"kind", "square_root"}, {"p", std::vector<Real>(s, s + 4)}, {"t", t}, {"x", v}, {"u", probabilities}},
                            json{{"pdf", pdf}, {"cdf", cdf}, {"invcdf", inverse}});
            }
            std::vector<Real> v, pdf, cdf, inverse;
            for (Real r : {0.01, 0.5, 0.9, 1.0, 1.3, 3.0}) {
                v.push_back(r * s[2]);
                pdf.push_back(c.stationary_pdf(v.back()));
                cdf.push_back(c.stationary_cdf(v.back()));
            }
            for (Real q : probabilities)
                inverse.push_back(c.stationary_invcdf(q));
            out.addCase("stationary/" + std::to_string(n),
                        json{{"kind", "stationary"}, {"p", std::vector<Real>(s, s + 4)}, {"x", v}, {"u", probabilities}},
                        json{{"pdf", pdf}, {"cdf", cdf}, {"invcdf", inverse}});
        }
    }

    void cev(ReferenceWriter& out) {
        // f0, alpha, beta
        const Real sets[][3] = {{100.0, 2.0, 0.5}, {2.1, 0.75, 0.6}, {0.05, 0.2, 0.25}, {1.2, 0.35, 0.9}, {100.0, 0.02, 1.4}, {1.3, 0.3, 2.5}};
        for (const auto& s : sets) {
            const CEVRNDCalculator c(s[0], s[1], s[2]);
            const CEVCalculator v(s[0], s[1], s[2]);
            for (Time t : {0.1, 1.0, 5.0}) {
                std::vector<Real> f, pdf, cdf, call, put;
                json inverse = json::array();
                for (Real r : {0.3, 0.7, 0.95, 1.0, 1.1, 1.8, 4.0}) {
                    f.push_back(r * s[0]);
                    pdf.push_back(c.pdf(f.back(), t));
                    cdf.push_back(c.cdf(f.back(), t));
                    call.push_back(v.value(Option::Call, f.back(), t));
                    put.push_back(v.value(Option::Put, f.back(), t));
                }
                for (Real q : probabilities) {
                    // the solver may leave the range of the distribution
                    try {
                        inverse.push_back(c.invcdf(q, t));
                    } catch (const std::exception&) {
                        inverse.push_back("failure");
                    }
                }
                out.addCase("cev/" + std::to_string(s[2]) + "/" + std::to_string(t),
                            json{{"kind", "cev"}, {"p", std::vector<Real>(s, s + 3)}, {"t", t}, {"x", f}, {"u", probabilities}},
                            json{{"mass", c.massAtZero(t)}, {"pdf", pdf}, {"cdf", cdf}, {"call", call}, {"put", put}, {"invcdf", inverse}});
            }
        }
    }

    void absorption(ReferenceWriter& out) {
        // forward, expiry, alpha, beta, nu, rho
        const Real sets[][6] = {{0.0488, 1.0, 0.026, 0.5, 0.4, -0.1}, {0.03, 0.1, 0.06, 0.1, 0.2, 0.5}, {0.01, 10.0, 0.05, 0.7, 0.6, -0.6},
                                {0.02, 28.0, 0.15, 0.95, 0.75, 0.9}, {0.05, 5.0, 0.03, 0.3, 0.005, -0.9}, {0.03, 2.0, 0.6, 0.93, 0.3, 0.0}};
        int n = 0;
        for (const auto& s : sets)
            out.addCase("absorption/" + std::to_string(++n), json{{"kind", "absorption"}, {"p", std::vector<Real>(s, s + 6)}},
                        json{{"value", detail::D0Interpolator(s[0], s[1], s[2], s[3], s[4], s[5])()}});
    }

    void polynomial(ReferenceWriter& out) {
        const Real sets[][2] = {{4.0, 1.0}, {1.0, 1.0}, {0.44, 3.2}, {10.0, 60.0}, {3.0, 0.02}};
        for (const auto& s : sets) {
            const GaussNonCentralChiSquaredPolynomial p(s[0], s[1]);
            const std::vector<Real> x = {0.001, 0.4, 2.0, 9.0, 50.0, 90.0};
            std::vector<Real> w, moments;
            for (Real v : x)
                w.push_back(p.w(v));
            for (Size i = 0; i < 16; ++i)
                moments.push_back(p.moment(i));
            GaussianQuadrature q(6, p);
            out.addCase("polynomial/" + std::to_string(s[0]) + "/" + std::to_string(s[1]),
                        json{{"kind", "polynomial"}, {"p", std::vector<Real>(s, s + 2)}, {"x", x}},
                        json{{"w", w}, {"moments", moments}, {"nodes", toVector(q.x())}, {"weights", toVector(q.weights())}});
        }
    }

    void copula(ReferenceWriter& out) {
        TCopulaPolicy::initTraits traits;
        traits.tOrders = {3, 5, 7};
        const std::vector<std::vector<Real> > weights = {{0.4, 0.3}, {0.1, 0.8}};
        const TCopulaPolicy c(weights, traits);
        const std::vector<Real> x = {-4.0, -1.1, 0.0, 0.3, 2.2, 6.0};
        std::vector<Real> z, density, y0, y1, iz, d0, d1, iy0;
        for (Real v : x) {
            z.push_back(c.cumulativeZ(v));
            density.push_back(c.density({v, 0.7 - v}));
            y0.push_back(c.cumulativeY(v, 0));
            y1.push_back(c.cumulativeY(v, 1));
        }
        for (Real q : probabilities) {
            iz.push_back(c.inverseCumulativeZ(q));
            d0.push_back(c.inverseCumulativeDensity(q, 0));
            d1.push_back(c.inverseCumulativeDensity(q, 1));
        }
        for (Real q : {0.05, 0.3, 0.8, 0.99})
            iy0.push_back(c.inverseCumulativeY(q, 0));
        out.addCase("copula", json{{"kind", "copula"}, {"orders", traits.tOrders}, {"weights", weights}, {"x", x}, {"u", probabilities}},
                    json{{"z", z}, {"density", density}, {"y0", y0}, {"y1", y1}, {"inverse_z", iz}, {"inverse_0", d0}, {"inverse_1", d1},
                         {"inverse_y0", iy0}});
    }

    void heston(ReferenceWriter& out, const Date& today) {
        const DayCounter dc = Actual365Fixed();
        const Handle<YieldTermStructure> r(ext::make_shared<FlatForward>(today, 0.05, dc));
        const Handle<YieldTermStructure> q(ext::make_shared<FlatForward>(today, 0.02, dc));
        const Handle<Quote> spot(ext::make_shared<SimpleQuote>(100.0));
        // v0, kappa, theta, sigma, rho
        const Real sets[][5] = {{1.0, 1.0, 1.2, 0.8, -0.6}, {2.0, 0.5, 1.5, 1.0, 0.3}, {0.8, 2.0, 0.9, 0.9, -0.75}};
        int n = 0;
        for (const auto& s : sets) {
            const HestonProcess p(r, q, spot, s[0], s[1], s[2], s[3], s[4]);
            ++n;
            // C++ takes its integration bound from a fourth derivative by finite differences. For small variances that is noise:
            // with v0 = 0.04 and t = 0.5 the density goes from 0.14 to 0.85 when v0 changes in its last bit.
            // The same happens, at 1e-6, for the third set and t = 8.
            for (Time t : {5.0, 8.0}) {
                if (n == 3 && t == 8.0)
                    continue;
                std::vector<Real> x, v, pdf;
                for (Real i : {-1.5, -0.2, 0.9}) {
                    for (Real j : {0.3, 1.0, 2.1}) {
                        x.push_back(std::log(100.0) + i * std::sqrt(s[0] * t));
                        v.push_back(j * s[0]);
                        pdf.push_back(p.pdf(x.back(), v.back(), t, 1e-4));
                    }
                }
                out.addCase("heston/" + std::to_string(n) + "/" + std::to_string(t),
                            json{{"kind", "heston"}, {"p", std::vector<Real>(s, s + 5)}, {"t", t}, {"x", x}, {"v", v}}, json{{"pdf", pdf}});
            }
        }
    }

    void clv(ReferenceWriter& out, const Date& today) {
        const DayCounter dc = Actual365Fixed();
        const auto bs = ext::make_shared<GeneralizedBlackScholesProcess>(
            Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)),
            Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, 0.02, dc)),
            Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, 0.05, dc)),
            Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today, NullCalendar(), 0.2, dc)));
        // b, a, sigma, x0
        const Real sets[][4] = {{0.09, 1.0, 0.8, 0.09}, {0.2, 0.75, 0.5, 0.1}};
        const Date maturity = today + 180;
        int n = 0;
        for (const auto& s : sets) {
            ++n;
            const auto process = ext::make_shared<SquareRootProcess>(s[0], s[1], s[2], s[3]);
            const SquareRootCLVModel open(bs, process, {maturity}, 5);
            const SquareRootCLVModel clipped(bs, process, {maturity}, 5, 1.0 - 1e-5, 1e-3);
            out.addCase("clv/" + std::to_string(n), json{{"kind", "clv"}, {"p", std::vector<Real>(s, s + 4)}},
                        json{{"x", toVector(open.collocationPointsX(maturity))}, {"y", toVector(open.collocationPointsY(maturity))},
                             {"clipped_x", toVector(clipped.collocationPointsX(maturity))},
                             {"clipped_y", toVector(clipped.collocationPointsY(maturity))}});
        }
    }
}

int main() {
    ReferenceWriter out("methods/finitedifferences/utilities/boost_backed_calculators", QL_VERSION, "boost_backed_calculators_probe");
    const Date today(15, June, 2026);
    Settings::instance().evaluationDate() = today;
    squareRootProcess(out);
    cev(out);
    absorption(out);
    polynomial(out);
    copula(out);
    heston(out, today);
    clv(out, today);
    out.write();
    return 0;
}
