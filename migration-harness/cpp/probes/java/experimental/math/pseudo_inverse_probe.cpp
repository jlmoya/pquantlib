// migration-harness/cpp/probes/java/experimental/math/pseudo_inverse_probe.cpp
// moorePenroseInverse: all entries for tall, square and singular matrices, with and without a tolerance, and the
// error for a matrix with more columns than rows.

#include "../../common.hpp"
#include <ql/experimental/math/moorepenroseinverse.hpp>
#include <ql/version.hpp>

using namespace QuantLib;
using jqml_harness::json;

namespace {
    using Rows = std::vector<std::vector<Real>>;

    Matrix matrix(const Rows& rows) {
        Matrix m(rows.size(), rows[0].size());
        for (Size i = 0; i < m.rows(); ++i)
            std::copy(rows[i].begin(), rows[i].end(), m.row_begin(i));
        return m;
    }

    json entries(const Matrix& m) {
        json r = json::array();
        for (Size i = 0; i < m.rows(); ++i)
            r.push_back(std::vector<Real>(m.row_begin(i), m.row_end(i)));
        return r;
    }
}

int main() {
    jqml_harness::ReferenceWriter out("experimental/math/pseudo/inverse", QL_VERSION, "pseudo_inverse_probe");
    struct Case { std::string name; Rows a; Real tol; };
    const std::vector<Case> cases{
        {"tall of rank three",
         {{64, 2, 3, 61, 60, 6}, {9, 55, 54, 12, 13, 51}, {17, 47, 46, 20, 21, 43}, {40, 26, 27, 37, 36, 30},
          {32, 34, 35, 29, 28, 38}, {41, 23, 22, 44, 45, 19}, {49, 15, 14, 52, 53, 11}, {8, 58, 59, 5, 4, 62}},
         Null<Real>()},
        {"tall of full rank", {{1.0, 0.2}, {-0.3, 2.0}, {0.7, 0.1}}, Null<Real>()},
        {"square", {{4.0, 1.0, 0.5}, {1.0, 3.0, 0.2}, {0.5, 0.2, 2.0}}, Null<Real>()},
        {"singular", {{1.0, 2.0}, {2.0, 4.0}}, Null<Real>()},
        {"small singular value", {{1.0, 0.0}, {0.0, 1e-3}}, Null<Real>()},
        {"small singular value below the tolerance", {{1.0, 0.0}, {0.0, 1e-3}}, 1e-2},
        {"all below the tolerance", {{1.0, 0.0}, {0.0, 1e-3}}, 2.0},
        {"one column", {{3.0}, {4.0}}, Null<Real>()},
        {"zero", {{0.0, 0.0}, {0.0, 0.0}}, Null<Real>()},
        {"more columns than rows", {{1.0, 2.0, 3.0}, {0.5, -1.0, 2.0}}, Null<Real>()}};
    for (const auto& c : cases) {
        json expected;
        try {
            expected = entries(moorePenroseInverse(matrix(c.a), c.tol));
        } catch (std::exception& e) {
            expected = e.what();
        }
        out.addCase(c.name, {{"a", c.a}, {"tol", c.tol == Null<Real>() ? json(nullptr) : json(c.tol)}}, expected);
    }
    out.write();
    return 0;
}
