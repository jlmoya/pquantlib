// migration-harness/cpp/probes/java/time/shared_holidays_probe.cpp
// The holidays that are added to a calendar or removed from it: which other calendars change with it, and what
// the calendars without shared rules do.

#include <ql/version.hpp>
#include <ql/time/calendars/argentina.hpp>
#include <ql/time/calendars/australia.hpp>
#include <ql/time/calendars/austria.hpp>
#include <ql/time/calendars/bespokecalendar.hpp>
#include <ql/time/calendars/botswana.hpp>
#include <ql/time/calendars/brazil.hpp>
#include <ql/time/calendars/canada.hpp>
#include <ql/time/calendars/chile.hpp>
#include <ql/time/calendars/china.hpp>
#include <ql/time/calendars/croatia.hpp>
#include <ql/time/calendars/czechrepublic.hpp>
#include <ql/time/calendars/denmark.hpp>
#include <ql/time/calendars/finland.hpp>
#include <ql/time/calendars/france.hpp>
#include <ql/time/calendars/germany.hpp>
#include <ql/time/calendars/hongkong.hpp>
#include <ql/time/calendars/hungary.hpp>
#include <ql/time/calendars/iceland.hpp>
#include <ql/time/calendars/india.hpp>
#include <ql/time/calendars/indonesia.hpp>
#include <ql/time/calendars/israel.hpp>
#include <ql/time/calendars/italy.hpp>
#include <ql/time/calendars/japan.hpp>
#include <ql/time/calendars/jointcalendar.hpp>
#include <ql/time/calendars/malaysia.hpp>
#include <ql/time/calendars/malta.hpp>
#include <ql/time/calendars/mexico.hpp>
#include <ql/time/calendars/montenegro.hpp>
#include <ql/time/calendars/newzealand.hpp>
#include <ql/time/calendars/northmacedonia.hpp>
#include <ql/time/calendars/norway.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/calendars/philippines.hpp>
#include <ql/time/calendars/poland.hpp>
#include <ql/time/calendars/romania.hpp>
#include <ql/time/calendars/russia.hpp>
#include <ql/time/calendars/saudiarabia.hpp>
#include <ql/time/calendars/serbia.hpp>
#include <ql/time/calendars/singapore.hpp>
#include <ql/time/calendars/slovakia.hpp>
#include <ql/time/calendars/slovenia.hpp>
#include <ql/time/calendars/southafrica.hpp>
#include <ql/time/calendars/southkorea.hpp>
#include <ql/time/calendars/sweden.hpp>
#include <ql/time/calendars/switzerland.hpp>
#include <ql/time/calendars/taiwan.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/thailand.hpp>
#include <ql/time/calendars/turkey.hpp>
#include <ql/time/calendars/ukraine.hpp>
#include <ql/time/calendars/unitedkingdom.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <ql/time/calendars/uzbekistan.hpp>
#include <ql/time/calendars/weekendsonly.hpp>
#include <functional>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("java/time/shared/holidays", QL_VERSION, "shared_holidays_probe");
    const std::vector<std::pair<std::string, std::function<Calendar()>>> calendars = {
        {"argentina_merval", [] { return Calendar(Argentina(Argentina::Merval)); }},
        {"australia_settlement", [] { return Calendar(Australia(Australia::Settlement)); }},
        {"australia_asx", [] { return Calendar(Australia(Australia::ASX)); }},
        {"austria_settlement", [] { return Calendar(Austria(Austria::Settlement)); }},
        {"austria_exchange", [] { return Calendar(Austria(Austria::Exchange)); }},
        {"brazil_settlement", [] { return Calendar(Brazil(Brazil::Settlement)); }},
        {"brazil_exchange", [] { return Calendar(Brazil(Brazil::Exchange)); }},
        {"canada_settlement", [] { return Calendar(Canada(Canada::Settlement)); }},
        {"canada_tsx", [] { return Calendar(Canada(Canada::TSX)); }},
        {"chile_sse", [] { return Calendar(Chile(Chile::SSE)); }},
        {"china_sse", [] { return Calendar(China(China::SSE)); }},
        {"china_ib", [] { return Calendar(China(China::IB)); }},
        {"croatia_zse", [] { return Calendar(Croatia(Croatia::ZSE)); }},
        {"czech_republic_pse", [] { return Calendar(CzechRepublic(CzechRepublic::PSE)); }},
        {"france_settlement", [] { return Calendar(France(France::Settlement)); }},
        {"france_exchange", [] { return Calendar(France(France::Exchange)); }},
        {"germany_settlement", [] { return Calendar(Germany(Germany::Settlement)); }},
        {"germany_frankfurt_stock_exchange", [] { return Calendar(Germany(Germany::FrankfurtStockExchange)); }},
        {"germany_xetra", [] { return Calendar(Germany(Germany::Xetra)); }},
        {"germany_eurex", [] { return Calendar(Germany(Germany::Eurex)); }},
        {"germany_euwax", [] { return Calendar(Germany(Germany::Euwax)); }},
        {"hong_kong_hkex", [] { return Calendar(HongKong(HongKong::HKEx)); }},
        {"iceland_icex", [] { return Calendar(Iceland(Iceland::ICEX)); }},
        {"india_nse", [] { return Calendar(India(India::NSE)); }},
        {"indonesia_bej", [] { return Calendar(Indonesia(Indonesia::BEJ)); }},
        {"indonesia_jsx", [] { return Calendar(Indonesia(Indonesia::JSX)); }},
        {"indonesia_idx", [] { return Calendar(Indonesia(Indonesia::IDX)); }},
        {"italy_settlement", [] { return Calendar(Italy(Italy::Settlement)); }},
        {"italy_exchange", [] { return Calendar(Italy(Italy::Exchange)); }},
        {"malta_mse", [] { return Calendar(Malta(Malta::MSE)); }},
        {"mexico_bmv", [] { return Calendar(Mexico(Mexico::BMV)); }},
        {"montenegro_mnse", [] { return Calendar(Montenegro(Montenegro::MNSE)); }},
        {"new_zealand_wellington", [] { return Calendar(NewZealand(NewZealand::Wellington)); }},
        {"new_zealand_auckland", [] { return Calendar(NewZealand(NewZealand::Auckland)); }},
        {"north_macedonia_mse", [] { return Calendar(NorthMacedonia(NorthMacedonia::MSE)); }},
        {"poland_settlement", [] { return Calendar(Poland(Poland::Settlement)); }},
        {"poland_wse", [] { return Calendar(Poland(Poland::WSE)); }},
        {"romania_public", [] { return Calendar(Romania(Romania::Public)); }},
        {"romania_bvb", [] { return Calendar(Romania(Romania::BVB)); }},
        {"russia_settlement", [] { return Calendar(Russia(Russia::Settlement)); }},
        {"russia_moex", [] { return Calendar(Russia(Russia::MOEX)); }},
        {"saudi_arabia_tadawul", [] { return Calendar(SaudiArabia(SaudiArabia::Tadawul)); }},
        {"serbia_bse", [] { return Calendar(Serbia(Serbia::BSE)); }},
        {"singapore_sgx", [] { return Calendar(Singapore(Singapore::SGX)); }},
        {"slovakia_bsse", [] { return Calendar(Slovakia(Slovakia::BSSE)); }},
        {"slovenia_lse", [] { return Calendar(Slovenia(Slovenia::LSE)); }},
        {"south_korea_settlement", [] { return Calendar(SouthKorea(SouthKorea::Settlement)); }},
        {"south_korea_krx", [] { return Calendar(SouthKorea(SouthKorea::KRX)); }},
        {"taiwan_tsec", [] { return Calendar(Taiwan(Taiwan::TSEC)); }},
        {"thailand_set", [] { return Calendar(Thailand()); }},
        {"ukraine_use", [] { return Calendar(Ukraine(Ukraine::USE)); }},
        {"united_kingdom_settlement", [] { return Calendar(UnitedKingdom(UnitedKingdom::Settlement)); }},
        {"united_kingdom_exchange", [] { return Calendar(UnitedKingdom(UnitedKingdom::Exchange)); }},
        {"united_kingdom_metals", [] { return Calendar(UnitedKingdom(UnitedKingdom::Metals)); }},
        {"united_states_settlement", [] { return Calendar(UnitedStates(UnitedStates::Settlement)); }},
        {"united_states_nyse", [] { return Calendar(UnitedStates(UnitedStates::NYSE)); }},
        {"united_states_government_bond", [] { return Calendar(UnitedStates(UnitedStates::GovernmentBond)); }},
        {"united_states_nerc", [] { return Calendar(UnitedStates(UnitedStates::NERC)); }},
        {"united_states_libor_impact", [] { return Calendar(UnitedStates(UnitedStates::LiborImpact)); }},
        {"united_states_federal_reserve", [] { return Calendar(UnitedStates(UnitedStates::FederalReserve)); }},
        {"united_states_sofr", [] { return Calendar(UnitedStates(UnitedStates::SOFR)); }},
        {"israel_tase", [] { return Calendar(Israel(Israel::TASE)); }},
        {"israel_shir", [] { return Calendar(Israel(Israel::SHIR)); }},
        {"israel_telbor", [] { return Calendar(Israel(Israel::Telbor)); }},
        {"malaysia_klse", [] { return Calendar(Malaysia(Malaysia::KLSE)); }},
        {"philippines_pse", [] { return Calendar(Philippines(Philippines::PSE)); }},
        {"botswana", [] { return Calendar(Botswana()); }},
        {"denmark", [] { return Calendar(Denmark()); }},
        {"finland", [] { return Calendar(Finland()); }},
        {"hungary", [] { return Calendar(Hungary()); }},
        {"japan", [] { return Calendar(Japan()); }},
        {"norway", [] { return Calendar(Norway()); }},
        {"south_africa", [] { return Calendar(SouthAfrica()); }},
        {"sweden", [] { return Calendar(Sweden()); }},
        {"switzerland", [] { return Calendar(Switzerland()); }},
        {"target", [] { return Calendar(TARGET()); }},
        {"turkey", [] { return Calendar(Turkey()); }},
        {"uzbekistan", [] { return Calendar(Uzbekistan()); }},
        {"weekends_only", [] { return Calendar(WeekendsOnly()); }},
        {"null", [] { return Calendar(NullCalendar()); }},
        {"bespoke", [] { return Calendar(BespokeCalendar("bespoke")); }},
        {"joint", [] { return Calendar(JointCalendar(TARGET(), UnitedStates(UnitedStates::NYSE))); }}};

    // a Thursday on which every one of them is open
    const Date day(17, September, 2015);
    for (const auto& calendar : calendars) {
        const Calendar changed = calendar.second();
        QL_REQUIRE(changed.isBusinessDay(day), calendar.first << " is closed on " << day);
        Calendar(changed).addHoliday(day);
        json closed = json::array();
        for (const auto& other : calendars)
            if (other.second().isHoliday(day))
                closed.push_back(other.first);
        const json seen = {{"itself", changed.isHoliday(day)},
                           {"closed", closed},
                           {"added", changed.addedHolidays().size()},
                           {"added to a new one", calendar.second().addedHolidays().size()}};
        // a new instance takes it back
        calendar.second().removeHoliday(day);
        const bool open = changed.isBusinessDay(day);
        Calendar(changed).resetAddedAndRemovedHolidays();
        out.addCase(calendar.first, {{"day", day.serialNumber()}},
                    {{"added", seen}, {"open again", open}, {"open after a reset", changed.isBusinessDay(day)}});
    }

    const auto error = [](const std::function<void()>& f) -> json {
        try {
            f();
            return "no error";
        } catch (const std::exception& e) {
            return e.what();
        }
    };
    Calendar none;
    out.addCase("no calendar", {{"day", day.serialNumber()}},
                {{"add", error([&] { none.addHoliday(day); })},
                 {"remove", error([&] { none.removeHoliday(day); })},
                 {"added", error([&] { none.addedHolidays(); })},
                 {"removed", error([&] { none.removedHolidays(); })},
                 {"business day", error([&] { none.isBusinessDay(day); })}});
    out.write();
    return 0;
}
