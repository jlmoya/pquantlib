"""TreeLattice2D — two-dimensional tree-based lattice.

# C++ parity: ql/methods/lattices/lattice2d.hpp (v1.43) —
#             ``template <class Impl, class T = TrinomialTree>
#              class TreeLattice2D``.

Two independent trinomial trees are laid out as a single index space —
node ``index`` at slice ``i`` means ``(index % size1(i), index // size1(i))``
— and the branch index is split the same way. The joint branch
probability is the product of the two marginals plus a correlation
correction ``rho * m[branch1][branch2] / 36``, where ``m`` is one of two
hard-coded 3x3 integer patterns selected by the *sign* of the
correlation (``rho`` itself enters as ``|correlation|``).

The lattice is primarily used for the G2 short-rate model, whose
``TwoFactorModel::ShortRateTree`` supplies the missing ``discount``.

Two C++ members have no useful 2-D meaning and are dead ends there too:

  * ``grid(Time)`` is overridden to ``QL_FAIL("not implemented")``
    (lattice2d.hpp:52, flagged "smelly" in the source);
  * ``underlying(i, index)`` simply does not exist on the 2-D lattice —
    C++ never instantiates ``TreeLattice1D`` here, so nothing asks for
    it. PQuantLib's ``Lattice`` derives from ``Tree``, which declares
    ``underlying`` abstract, so the port has to answer the question;
    it answers it the same way the C++ ``grid`` does, by failing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt

from pquantlib import qassert
from pquantlib.math.array import Array
from pquantlib.methods.lattices.tree_lattice import TreeLattice

if TYPE_CHECKING:
    from pquantlib.methods.lattices.trinomial_tree import TrinomialTree

# C++ parity: lattice2d.hpp:77-98. The two 3x3 patterns are reflections of
# each other about the anti-diagonal; ``correlation < 0`` selects the second.
# Stored as tuples rather than a ``Matrix`` because they are compile-time
# constants in every practical sense and are only ever read element-wise.
_M_NEGATIVE_CORRELATION: Final[tuple[tuple[float, ...], ...]] = (
    (-1.0, -4.0, 5.0),
    (-4.0, 8.0, -4.0),
    (5.0, -4.0, -1.0),
)
_M_POSITIVE_CORRELATION: Final[tuple[tuple[float, ...], ...]] = (
    (5.0, -4.0, -1.0),
    (-4.0, 8.0, -4.0),
    (-1.0, -4.0, 5.0),
)


class TreeLattice2D(TreeLattice):
    """Two-dimensional lattice built from two trinomial trees.

    # C++ parity: ``TreeLattice2D<Impl, T>`` (lattice2d.hpp:41-57 +
    # the template definitions at lattice2d.hpp:62-131).

    C++ templates on the tree type ``T`` (defaulting to ``TrinomialTree``)
    and reads ``T::branches``; ``TrinomialTree`` is the only instantiation
    in the library and the hard-coded 3x3 ``m_`` patterns only make sense
    for a 3-branch tree, so the port pins the parameter to
    :class:`TrinomialTree`.
    """

    def __init__(
        self,
        tree1: TrinomialTree,
        tree2: TrinomialTree,
        correlation: float,
    ) -> None:
        # C++ parity: lattice2d.hpp:70-99 — the base gets tree1's time grid
        # and ``T::branches * T::branches`` branches (9 for trinomial trees).
        branches = tree1.branches
        super().__init__(time_grid=tree1.time_grid, n_branches=branches * branches)
        self._tree1: TrinomialTree = tree1
        self._tree2: TrinomialTree = tree2
        self._branches: int = branches
        # C++ parity: ``rho_(std::fabs(correlation))`` (lattice2d.hpp:75) —
        # the sign is consumed entirely by the ``m_`` selection below.
        self._rho: float = abs(correlation)
        self._m: tuple[tuple[float, ...], ...] = (
            _M_NEGATIVE_CORRELATION
            if (correlation < 0.0 and branches == 3)
            else _M_POSITIVE_CORRELATION
        )
        self._branches_of_slice: dict[int, list[tuple[npt.NDArray[np.int64], Array]]] = {}

    # --- inspectors -------------------------------------------------------

    @property
    def tree1(self) -> TrinomialTree:
        """First factor's tree.

        # C++ parity: protected ``tree1_`` (lattice2d.hpp:50).
        """
        return self._tree1

    @property
    def tree2(self) -> TrinomialTree:
        """Second factor's tree.

        # C++ parity: protected ``tree2_`` (lattice2d.hpp:50).
        """
        return self._tree2

    # --- Tree contract ----------------------------------------------------

    def size(self, i: int) -> int:
        """Joint node count = ``size1(i) * size2(i)``.

        # C++ parity: ``TreeLattice2D<Impl,T>::size`` (lattice2d.hpp:63-65).
        """
        return self._tree1.size(i) * self._tree2.size(i)

    def descendant(self, i: int, index: int, branch: int) -> int:
        """Joint descendant index at slice ``i + 1``.

        # C++ parity: ``TreeLattice2D<Impl,T>::descendant`` (lattice2d.hpp:102-115).
        """
        modulo = self._tree1.size(i)
        index1 = index % modulo
        index2 = index // modulo
        branch1 = branch % self._branches
        branch2 = branch // self._branches

        modulo = self._tree1.size(i + 1)
        return self._tree1.descendant(i, index1, branch1) + (
            self._tree2.descendant(i, index2, branch2) * modulo
        )

    def probability(self, i: int, index: int, branch: int) -> float:
        """Joint branch probability, with the correlation correction.

        # C++ parity: ``TreeLattice2D<Impl,T>::probability`` (lattice2d.hpp:117-131).
        """
        modulo = self._tree1.size(i)
        index1 = index % modulo
        index2 = index // modulo
        branch1 = branch % self._branches
        branch2 = branch // self._branches

        prob1 = self._tree1.probability(i, index1, branch1)
        prob2 = self._tree2.probability(i, index2, branch2)
        # C++ leaves the literal 36 in place with a "does this depend on
        # T::branches?" comment (lattice2d.hpp:129); carried verbatim.
        return prob1 * prob2 + self._rho * self._m[branch1][branch2] / 36.0

    # --- all nodes of a slice at once ---------------------------------------

    def discounts(self, i: int) -> Array:
        """``discount`` for all nodes of slice ``i``."""
        return np.array([self.discount(i, j) for j in range(self.size(i))], dtype=np.float64)

    def _slice(self, i: int) -> list[tuple[npt.NDArray[np.int64], Array]]:
        """``descendant`` and ``probability`` for all nodes of slice ``i``, by branch."""
        if i not in self._branches_of_slice:
            tree1, tree2, branches = self._tree1, self._tree2, range(self._branches)
            size1, size2 = tree1.size(i), tree2.size(i)
            next_size1 = tree1.size(i + 1)
            down1 = [np.array([tree1.descendant(i, j, b) for j in range(size1)], dtype=np.int64) for b in branches]
            down2 = [np.array([tree2.descendant(i, j, b) for j in range(size2)], dtype=np.int64) for b in branches]
            prob1 = [np.array([tree1.probability(i, j, b) for j in range(size1)]) for b in branches]
            prob2 = [np.array([tree2.probability(i, j, b) for j in range(size2)]) for b in branches]
            self._branches_of_slice[i] = [
                (
                    np.add.outer(down2[b2] * next_size1, down1[b1]).ravel(),
                    np.multiply.outer(prob2[b2], prob1[b1]).ravel() + self._rho * self._m[b1][b2] / 36.0,
                )
                for b2 in branches
                for b1 in branches
            ]
        return self._branches_of_slice[i]

    def stepback(self, i: int, values: Array) -> Array:
        """The step of the base class for the whole slice: the two trees have thousands of nodes together."""
        new_values = np.zeros(self.size(i), dtype=np.float64)
        for descendants, probabilities in self._slice(i):
            new_values += probabilities * values[descendants]
        return new_values * self.discounts(i)

    # --- members with no 2-D meaning --------------------------------------

    def grid(self, t: float) -> Array:
        """Always fails — a 2-D lattice has no single underlying row.

        # C++ parity: ``Array grid(Time) const override { QL_FAIL("not
        # implemented"); }`` (lattice2d.hpp:52).
        """
        del t
        qassert.fail("not implemented")

    def underlying(self, i: int, index: int) -> float:
        """Always fails — see the module docstring.

        # C++ parity: no such member on ``TreeLattice2D``; PQuantLib's
        # ``Tree`` declares it abstract, so the 2-D lattice answers the
        # same way ``grid`` does.
        """
        del i, index
        qassert.fail("not implemented")


__all__ = ["TreeLattice2D"]
