// Reference values for the locations of Concentrating1dMesher.

#include <ql/version.hpp>
#include <ql/methods/finitedifferences/meshers/concentrating1dmesher.hpp>
#include <tuple>
#include <vector>
#include "../../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    json locations(const Concentrating1dMesher& mesher) {
        json j = json::array();
        for (Real x : mesher.locations())
            j.push_back(x);
        return j;
    }

}

int main() {
    ReferenceWriter out("methods/finitedifferences/meshers/concentrating1d_mesher", QL_VERSION,
                        "concentrating1d_mesher_probe");

    const struct {
        std::string name;
        Real start, end;
        Size size;
        Real cPoint, density;
        bool require;
    } single[] = {{"single", 1.0, 7.0, 41, 4.6, 0.1, false},
                  {"single_required", 1.0, 7.0, 41, 4.6, 0.1, true},
                  {"single_dense", -5.0, 1.0, 33, 0.95, 1e-6, false},
                  {"single_dense_required", -5.0, 1.0, 33, 0.95, 1e-6, true},
                  {"single_at_start", 0.0, 2.0, 21, 0.0, 0.05, true},
                  {"single_near_end", 0.0, 2.0, 21, 1.999, 0.05, true}};
    for (const auto& c : single)
        out.addCase(c.name,
                    json{{"start", c.start}, {"end", c.end}, {"size", c.size}, {"cPoint", c.cPoint},
                         {"density", c.density}, {"require", c.require}},
                    locations(Concentrating1dMesher(c.start, c.end, c.size, std::make_pair(c.cPoint, c.density),
                                                    c.require)));

    const struct {
        std::string name;
        Real start, end;
        Size size;
        std::vector<std::tuple<Real, Real, bool>> points;
        Real tol;
    } multiple[] = {
        {"log", -11.5, -1.2, 51, {{-11.5, 1.0, false}, {-3.0, 10.0, true}, {-1.2, 100.0, false}}, 1e-12},
        {"plain", 0.001, 0.31, 51, {{0.001, 0.0001, false}, {0.05, 0.1, true}}, 1e-12},
        {"power", 0.000075, 0.62, 51, {{0.000075, 0.005, false}, {0.05, 1.0, true}}, 1e-12},
        {"two_required", 0.0, 10.0, 81, {{2.0, 0.05, true}, {7.0, 0.05, true}}, 1e-8},
        {"three_required", 1.0, 8.0, 65, {{1.0, 0.02, true}, {3.3, 0.02, true}, {8.0, 0.1, true}}, 1e-8},
        {"dense_right", 0.0, 1.0, 41, {{0.9, 1e-4, true}}, 1e-8}};
    for (const auto& c : multiple) {
        json points = json::array();
        for (const auto& p : c.points)
            points.push_back(json{{"location", std::get<0>(p)}, {"density", std::get<1>(p)},
                                  {"require", std::get<2>(p)}});
        out.addCase(c.name,
                    json{{"start", c.start}, {"end", c.end}, {"size", c.size}, {"points", points}, {"tol", c.tol}},
                    locations(Concentrating1dMesher(c.start, c.end, c.size, c.points, c.tol)));
    }

    out.write();
    return 0;
}
