// migration-harness/cpp/probes/v143_inst_btpstart/probe.cpp
//
// The cash flows of a CCTEU and a BTP built without a start date, for three evaluation dates.
//
// Emits JSON on stdout; regenerate.py stores it as references/v143/inst/btpstart.json.

#include <iostream>

#include <ql/instruments/bonds/btp.hpp>
#include <ql/settings.hpp>

using namespace QuantLib;

namespace {

    void bond(const char* name, const Bond& b, const char* end) {
        std::cout << "\"" << name << "\": {\"start\": " << b.startDate().serialNumber() << ", \"dates\": [";
        for (Size i = 0; i < b.cashflows().size(); ++i)
            std::cout << (i == 0 ? "" : ", ") << b.cashflows()[i]->date().serialNumber();
        std::cout << "]}" << end;
    }

}

int main() {
    const std::vector<Date> dates = {Date(16, June, 2026), Date(15, October, 2027), Date(2, August, 2032)};
    std::cout << "{\"cases\": [\n";
    for (const Date& d : dates) {
        Settings::instance().evaluationDate() = d;
        std::cout << "  {\"evaluation_date\": " << d.serialNumber() << ", ";
        bond("ccteu", CCTEU(Date(15, October, 2033), 0.0075), ", ");
        bond("btp", BTP(Date(1, August, 2033), 0.0435), d == dates.back() ? "}\n" : "},\n");
    }
    std::cout << "]}\n";
    return 0;
}
