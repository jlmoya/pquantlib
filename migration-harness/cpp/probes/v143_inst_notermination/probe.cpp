// migration-harness/cpp/probes/v143_inst_notermination/probe.cpp
//
// The swap builders after a termination date was given and taken back again with a null date: the tenor is gone, too.
//
// Emits JSON on stdout; regenerate.py stores it as references/v143/inst/notermination.json.

#include <functional>
#include <iostream>

#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/makemultipleresetsswap.hpp>
#include <ql/instruments/makevanillaswap.hpp>
#include <ql/settings.hpp>

using namespace QuantLib;

namespace {

    std::string outcome(const std::function<void()>& f) {
        try {
            f();
            return "built";
        } catch (std::exception& e) {
            return e.what();
        }
    }

}

int main() {
    Settings::instance().evaluationDate() = Date(17, April, 2025);
    const auto index = ext::make_shared<Euribor3M>();
    const Date end(17, April, 2027);
    std::cout << "{\n  \"vanilla\": \"" << outcome([&] {
        MakeVanillaSwap make(2 * Years, index, 0.03);
        make.withTerminationDate(end).withTerminationDate(Date());
        ext::shared_ptr<VanillaSwap> swap = make;
    }) << "\",\n  \"multiple_resets\": \"" << outcome([&] {
        MakeMultipleResetsSwap make(2 * Years, index, 2);
        make.withFixedRate(0.03);
        make.withTerminationDate(end).withTerminationDate(Date());
        ext::shared_ptr<MultipleResetsSwap> swap = make;
    }) << "\"\n}\n";
    return 0;
}
