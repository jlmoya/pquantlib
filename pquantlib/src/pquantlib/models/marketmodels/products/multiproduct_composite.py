"""MultiProductComposite — composite exposing the union of sub-products.

# C++ parity: ql/models/marketmodels/products/multiproductcomposite.{hpp,cpp}
# (v1.42.1).

The composite's ``number_of_products`` is the sum of the sub-products'; each
sub-product's outputs are laid into the global buffers at its product offset,
with time indices remapped into the merged cash-flow-time vector and amounts
scaled by the sub-product multiplier.
"""

from __future__ import annotations

import copy

from pquantlib import qassert
from pquantlib.models.marketmodels.curve_state import CurveState
from pquantlib.models.marketmodels.multi_product import (
    CashFlow,
    MarketModelMultiProduct,
)
from pquantlib.models.marketmodels.products.composite_product import (
    MarketModelComposite,
)


class MultiProductComposite(MarketModelComposite):
    """Composition of one or more market-model products (union semantics).

    # C++ parity: multiproductcomposite.hpp MultiProductComposite.
    """

    def number_of_products(self) -> int:
        return sum(c.product.number_of_products() for c in self._components)

    def max_number_of_cash_flows_per_product_per_step(self) -> int:
        return max(
            (
                c.product.max_number_of_cash_flows_per_product_per_step()
                for c in self._components
            ),
            default=0,
        )

    def next_time_step(
        self,
        current_state: CurveState,
        number_cash_flows_this_step: list[int],
        cash_flows_generated: list[list[CashFlow]],
    ) -> bool:
        qassert.require(self._finalized, "composite not finalized")
        done = True
        offset = 0
        for n, sub in enumerate(self._components):
            n_products = sub.product.number_of_products()
            if self._is_in_subset[n][self._current_index] and not sub.done:
                this_done = sub.product.next_time_step(
                    current_state, sub.number_of_cashflows, sub.cashflows
                )
                counts = sub.number_of_cashflows
                number_cash_flows_this_step[offset : offset + n_products] = counts
                time_indices = sub.time_indices
                multiplier = sub.multiplier
                for j, count in enumerate(counts):
                    if count == 0:
                        continue
                    sources = sub.cashflows[j]
                    targets = cash_flows_generated[j + offset]
                    for k in range(count):
                        src, dst = sources[k], targets[k]
                        dst.time_index = time_indices[src.time_index]
                        dst.amount = src.amount * multiplier
                done = done and this_done
            else:
                for j in range(n_products):
                    number_cash_flows_this_step[j + offset] = 0
            offset += n_products
        self._current_index += 1
        return done

    def clone(self) -> MarketModelMultiProduct:
        return copy.deepcopy(self)
