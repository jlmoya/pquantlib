// migration-harness/cpp/probes/v143_inst_oissettlement/probe.cpp
//
// Start date MakeOIS gives a swap on each overnight index, by default and with
// one settlement day asked for (makeois.cpp:57-70). A clone is a plain
// OvernightIndex, so it takes the default of the unknown indexes.
//
// Emits JSON on stdout; stored as references/v143/inst/oissettlement.json.

#include <iostream>
#include <string>

#include <ql/indexes/ibor/aonia.hpp>
#include <ql/indexes/ibor/corra.hpp>
#include <ql/indexes/ibor/destr.hpp>
#include <ql/indexes/ibor/eonia.hpp>
#include <ql/indexes/ibor/estr.hpp>
#include <ql/indexes/ibor/fedfunds.hpp>
#include <ql/indexes/ibor/kofr.hpp>
#include <ql/indexes/ibor/nzocr.hpp>
#include <ql/indexes/ibor/saron.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/indexes/ibor/sonia.hpp>
#include <ql/indexes/ibor/swestr.hpp>
#include <ql/indexes/ibor/tonar.hpp>
#include <ql/instruments/makeois.hpp>
#include <ql/instruments/overnightindexedswap.hpp>
#include <ql/settings.hpp>

using namespace QuantLib;

namespace {

    void emit(const std::string& key, const ext::shared_ptr<OvernightIndex>& index) {
        ext::shared_ptr<OvernightIndexedSwap> byDefault = MakeOIS(6 * Months, index, 0.01);
        ext::shared_ptr<OvernightIndexedSwap> asked =
            MakeOIS(6 * Months, index, 0.01).withSettlementDays(1);
        std::cout << ",\n  \"" << key << "\": [" << byDefault->startDate().serialNumber() << ", "
                  << asked->startDate().serialNumber() << "]";
    }

} // namespace

int main() {
    const Date today(12, May, 2025);
    Settings::instance().evaluationDate() = today;
    std::cout << "{\n  \"today\": " << today.serialNumber();
    emit("Sonia", ext::make_shared<Sonia>());
    emit("Corra", ext::make_shared<Corra>());
    emit("Eonia", ext::make_shared<Eonia>());
    emit("Estr", ext::make_shared<Estr>());
    emit("FedFunds", ext::make_shared<FedFunds>());
    emit("Sofr", ext::make_shared<Sofr>());
    emit("Aonia", ext::make_shared<Aonia>());
    emit("Tonar", ext::make_shared<Tonar>());
    emit("Saron", ext::make_shared<Saron>());
    emit("Nzocr", ext::make_shared<Nzocr>());
    emit("Destr", ext::make_shared<Destr>());
    emit("Swestr", ext::make_shared<Swestr>());
    emit("Kofr", ext::make_shared<Kofr>());
    emit("cloned Corra", ext::dynamic_pointer_cast<OvernightIndex>(
                             Corra().clone(Handle<YieldTermStructure>())));
    std::cout << "\n}\n";
    return 0;
}
