"""Quote handle abstraction — market observables.

# C++ parity: ql/quote.hpp + ql/quotes/{simplequote,derivedquote,
              compositequote}.hpp
# C++ parity: ql/quotes/{impliedstddevquote,eurodollarfuturesquote,
              forwardvaluequote,forwardswapquote,futuresconvadjustmentquote,
              lastfixingquote,multicompositequote}.hpp

One snake_case module per C++ class; import the class from its own module
(``from pquantlib.quotes.last_fixing_quote import LastFixingQuote``) — this
package exports nothing itself.
"""
