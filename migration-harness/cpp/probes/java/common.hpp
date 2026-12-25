// Lets a probe of JQuantLib's harness compile here unchanged: the same writer, but the document goes to stdout.

#ifndef PQUANTLIB_HARNESS_JAVA_COMMON_HPP
#define PQUANTLIB_HARNESS_JAVA_COMMON_HPP

#include <nlohmann/json.hpp>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace jqml_harness {

using json = nlohmann::json;

class ReferenceWriter {
public:
    ReferenceWriter(std::string test_group, std::string cpp_version, std::string)
        : test_group_(std::move(test_group)), cpp_version_(std::move(cpp_version)) {}

    void addCase(const std::string& name, json inputs, json expected) {
        cases_.push_back({{"name", name}, {"inputs", std::move(inputs)}, {"expected", std::move(expected)}});
    }

    void write() const {
        const json doc = {{"test_group", test_group_}, {"cpp_version", cpp_version_}, {"cases", cases_}};
        std::cout << doc.dump(1) << '\n';
    }

private:
    std::string test_group_, cpp_version_;
    json cases_ = json::array();
};

} // namespace jqml_harness

#endif
