// migration-harness/cpp/probes/v143_ts_abcdfit/probe.cpp
//
// AbcdCalibration (ql/termstructures/volatility/abcdcalibration.cpp) and
// AbcdInterpolation (ql/math/interpolations/abcdinterpolation.hpp) with free
// parameters. v143_ts_abcd has the cases without a fit.
//
// "calibrations": the fitted parameters, both errors and the end criterion for
// several curves, starts, fixed parameters and weights, with the default
// optimizer and with others, plus the inputs that C++ refuses.
// "interpolations": the state after the first and after the second update(),
// which starts from the result of the first.
//
// Every case prints its arguments. NaN and infinity are printed as strings;
// "throws" replaces the result if C++ throws.
//
// Emits JSON on stdout; redirect to references/v143/ts/abcdfit.json.

#include <ql/math/interpolations/abcdinterpolation.hpp>
#include <ql/math/optimization/conjugategradient.hpp>
#include <ql/math/optimization/endcriteria.hpp>
#include <ql/math/optimization/levenbergmarquardt.hpp>
#include <ql/math/optimization/simplex.hpp>
#include <ql/termstructures/volatility/abcdcalibration.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using namespace QuantLib;

namespace {

    void print(Real v) {
        if (std::isfinite(v))
            std::cout << v;
        else
            std::cout << "\"" << (std::isnan(v) ? "nan" : v > 0 ? "inf" : "-inf") << "\"";
    }

    template <class C>
    void print(const char* key, const C& v) {
        std::cout << ", \"" << key << "\": [";
        for (Size i = 0; i < v.size(); ++i) {
            std::cout << (i == 0 ? "" : ", ");
            print(Real(v[i]));
        }
        std::cout << "]";
    }

    void print(const char* key, Real v) {
        std::cout << ", \"" << key << "\": ";
        print(v);
    }

    struct Fit {
        std::string name, curve;
        std::vector<Real> t, vols, start;
        std::vector<bool> isFixed;
        bool vegaWeighted;
        std::string optimizer;
        Size maxIterations; // 0 for the default end criteria
    };

    ext::shared_ptr<OptimizationMethod> optimizer(const std::string& name) {
        if (name == "LevenbergMarquardt")
            return ext::make_shared<LevenbergMarquardt>(1.0e-12, 1.0e-12, 1.0e-12);
        if (name == "LevenbergMarquardt, own Jacobian")
            return ext::make_shared<LevenbergMarquardt>(1.0e-8, 1.0e-8, 1.0e-8, true);
        if (name == "Simplex")
            return ext::make_shared<Simplex>(0.1);
        if (name == "ConjugateGradient")
            return ext::make_shared<ConjugateGradient>();
        return {};
    }

    ext::shared_ptr<EndCriteria> endCriteria(Size maxIterations) {
        if (maxIterations == 0)
            return {};
        return ext::make_shared<EndCriteria>(maxIterations, maxIterations / 2, 1.0e-9, 1.0e-9, 1.0e-9);
    }

    const std::vector<Real> points = {0.0, 0.1, 0.8, 1.7, 4.2, 12.0};

    void begin(const Fit& f, bool& first) {
        std::cout << (first ? "" : ",") << "\n    {\"name\": \"" << f.name << "\", \"curve\": \"" << f.curve
                  << "\", \"optimizer\": \"" << f.optimizer << "\", \"max_iterations\": " << f.maxIterations
                  << ", \"vega_weighted\": " << (f.vegaWeighted ? "true" : "false");
        first = false;
        print("times", f.t);
        print("vols", f.vols);
        print("start", f.start);
        print("fixed", f.isFixed);
        std::cout << ",\n     ";
    }

    void calibrate(const Fit& f) {
        try {
            AbcdCalibration c(f.t, f.vols, f.start[0], f.start[1], f.start[2], f.start[3], f.isFixed[0],
                              f.isFixed[1], f.isFixed[2], f.isFixed[3], f.vegaWeighted,
                              endCriteria(f.maxIterations), optimizer(f.optimizer));
            c.compute();
            const std::vector<Real> fitted = {c.a(), c.b(), c.c(), c.d()};
            std::vector<Real> values;
            for (Real t : points)
                values.push_back(c.value(t));
            const std::vector<Real> k = c.k(f.t, f.vols);
            const Array errors = c.errors();
            std::cout << "\"end_criteria\": " << Integer(c.endCriteria());
            print("fitted", fitted);
            print("error", c.error());
            print("max_error", c.maxError());
            print("errors", errors);
            print("k", k);
            print("values", values);
        } catch (const std::exception& e) {
            std::cout << "\"throws\": \"" << e.what() << "\"";
        }
        std::cout << "}";
    }

    void state(const char* key, AbcdInterpolation& i, const Fit& f) {
        const std::vector<Real> fitted = {i.a(), i.b(), i.c(), i.d()};
        std::vector<Real> values, k;
        for (Real t : points) {
            values.push_back(i(t, true));
            if (f.t.size() > 1) // the linear interpolation of k needs two points
                k.push_back(i.k(std::min(std::max(t, f.t.front()), f.t.back()), f.t.begin(), f.t.end()));
        }
        std::cout << "\"" << key << "\": {\"end_criteria\": " << Integer(i.endCriteria());
        print("fitted", fitted);
        print("rms_error", i.rmsError());
        print("max_error", i.maxError());
        print("k", i.k());
        print("k_at_points", k);
        print("values", values);
        std::cout << "}";
    }

    void interpolate(const Fit& f) {
        try {
            AbcdInterpolation i(f.t.begin(), f.t.end(), f.vols.begin(), f.start[0], f.start[1], f.start[2],
                                f.start[3], f.isFixed[0], f.isFixed[1], f.isFixed[2], f.isFixed[3], f.vegaWeighted,
                                endCriteria(f.maxIterations), optimizer(f.optimizer));
            state("first", i, f);
            std::cout << ",\n     ";
            i.update();
            state("second", i, f);
        } catch (const std::exception& e) {
            std::cout << "\"throws\": \"" << e.what() << "\"";
        }
        std::cout << "}";
    }

}

int main() {
    std::cout << std::setprecision(17) << "{\n  \"points\": [";
    for (Size i = 0; i < points.size(); ++i)
        std::cout << (i == 0 ? "" : ", ") << points[i];
    std::cout << "],";

    using Curve = std::pair<std::vector<Real>, std::vector<Real>>;
    const std::vector<std::pair<std::string, Curve>> curves = {
        {"hump", {{0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0}, {0.157, 0.171, 0.183, 0.179, 0.168, 0.149, 0.141, 0.133}}},
        {"falling", {{0.5, 1.0, 1.5, 4.0, 9.0}, {0.31, 0.27, 0.262, 0.21, 0.174}}},
        {"rising", {{1.0, 2.0, 5.0, 10.0, 20.0}, {0.11, 0.118, 0.131, 0.139, 0.142}}},
        {"five points", {{0.1, 1.2, 2.3, 3.4, 4.5}, {0.2, 0.2, 0.2, 0.2, 0.2}}}};
    const std::vector<std::pair<std::string, std::vector<Real>>> starts = {
        {"default start", {-0.06, 0.17, 0.54, 0.17}}, {"other start", {0.05, 0.08, 1.1, 0.12}}};
    const std::vector<std::pair<std::string, std::vector<bool>>> masks = {
        {"all free", {false, false, false, false}},
        {"b fixed", {false, true, false, false}},
        {"a and d fixed", {true, false, false, true}},
        {"only d free", {true, true, true, false}}};

    std::vector<Fit> fits;
    for (const auto& [curveName, curve] : curves)
        for (const auto& [startName, start] : starts)
            for (const auto& [maskName, mask] : masks)
                for (bool vega : {false, true})
                    fits.push_back({startName + ", " + maskName, curveName, curve.first, curve.second, start, mask,
                                    vega, "", 0});
    const Curve hump = curves[0].second;
    const std::vector<Real> start = starts[0].second;
    const std::vector<bool> freeAll = masks[0].second;
    for (const char* name : {"LevenbergMarquardt", "LevenbergMarquardt, own Jacobian", "Simplex", "ConjugateGradient"})
        for (Size n : {0, 5, 200})
            fits.push_back({name, "hump", hump.first, hump.second, start, freeAll, false, name, n});
    fits.push_back({"few iterations", "hump", hump.first, hump.second, start, freeAll, false, "", 4});
    fits.push_back({"all fixed", "hump", hump.first, hump.second, start, {true, true, true, true}, true, "", 0});
    // what C++ refuses, and where
    fits.push_back({"negative time, all fixed", "bad", {-0.5, 1.0}, {0.2, 0.2}, start, {true, true, true, true}, false, "", 0});
    fits.push_back({"negative time", "bad", {-0.5, 1.0, 2.0, 3.0}, {0.2, 0.2, 0.2, 0.2}, start, freeAll, false, "", 0});
    fits.push_back({"c is zero", "bad", hump.first, hump.second, {0.1, 0.1, 0.0, 0.1}, freeAll, false, "", 0});
    fits.push_back({"d is negative", "bad", hump.first, hump.second, {0.3, 0.1, 0.5, -0.1}, freeAll, false, "", 0});
    fits.push_back({"a+d is negative", "bad", hump.first, hump.second, {-0.3, 0.1, 0.5, 0.1}, freeAll, false, "", 0});
    fits.push_back({"negative minimum", "bad", hump.first, hump.second, {0.1, -0.9, 0.5, 0.1}, freeAll, false, "", 0});
    fits.push_back({"positive minimum", "hump", hump.first, hump.second, {0.1, -0.05, 0.5, 0.15}, freeAll, false, "", 0});
    fits.push_back({"a+d is zero", "hump", hump.first, hump.second, {-0.17, 0.17, 0.54, 0.17}, freeAll, false, "", 0});
    fits.push_back({"d is zero", "hump", hump.first, hump.second, {0.1, 0.1, 0.54, 0.0}, freeAll, false, "", 0});
    fits.push_back({"two points, all fixed", "short", {0.5, 1.0}, {0.2, 0.25}, start, {true, true, true, true}, false, "", 0});
    fits.push_back({"two points", "short", {0.5, 1.0}, {0.2, 0.25}, start, freeAll, false, "", 0});

    bool first = true;
    std::cout << "\n  \"calibrations\": [";
    for (const Fit& f : fits) {
        begin(f, first);
        calibrate(f);
    }
    const std::vector<Fit> single = {
        {"one point, all fixed", "short", {0.5}, {0.2}, start, {true, true, true, true}, false, "", 0},
        {"one point, d free", "short", {0.5}, {0.2}, start, {true, true, true, false}, false, "", 0},
        {"fewer vols than times", "bad", {0.5, 1.0, 2.0}, {0.2, 0.2}, start, freeAll, false, "", 0}};
    for (const Fit& f : single) {
        begin(f, first);
        calibrate(f);
    }
    std::cout << "\n  ],\n  \"interpolations\": [";
    first = true;
    for (const Fit& f : fits) {
        begin(f, first);
        interpolate(f);
    }
    begin(single[0], first);
    interpolate(single[0]);
    std::cout << "\n  ]\n}\n";
}
