"""Exception hierarchy.

# C++ parity: ql/errors.hpp (v1.42.1) — class QuantLib::Error.
"""

from __future__ import annotations


class LibraryException(RuntimeError):  # noqa: N818  # the name of the class in JQuantLib
    """Base class for all PQuantLib exceptions.

    ``where`` can say where in the source it was raised. Construction prints
    and logs nothing.
    """

    def __init__(self, message: str, *, where: str | None = None) -> None:
        super().__init__(message)
        self.where: str | None = where
