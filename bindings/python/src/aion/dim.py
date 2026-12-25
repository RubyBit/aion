# SPDX-License-Identifier: Apache-2.0
"""Lengths of axes that can differ from run to run."""
from __future__ import annotations

from typing import TYPE_CHECKING, Union

from ._ffi.authoring import DimValue, builder_dim_op, builder_dim_text
from .enums import AionDimOp

if TYPE_CHECKING:
    from .builder import Builder


class Dim:
    """The length of a free axis, as `TensorRef.dims` reports it: `T`, `(T + 1) // 2`.

    Arithmetic gives the length of an axis that follows from it, for `reshape` and
    `slice` to take:

        batch, height, width, channels = x.dims
        x.reshape((batch, height * width, channels))

    It is not a number, since each run gives it one. `size` is the one it has while the
    graph is authored. A `Dim` compares equal to its own text.
    """

    __slots__ = ("_b", "_value")

    def __init__(self, builder: "Builder", value: DimValue):
        self._b = builder
        self._value = value

    @property
    def size(self) -> int:
        return self._value.size

    def __add__(self, other: Union[int, Dim]) -> Union[int, Dim]:
        return self._op(AionDimOp.AION_DIM_ADD, self, other)

    def __sub__(self, other: Union[int, Dim]) -> Union[int, Dim]:
        return self._op(AionDimOp.AION_DIM_SUB, self, other)

    def __mul__(self, other: Union[int, Dim]) -> Union[int, Dim]:
        return self._op(AionDimOp.AION_DIM_MUL, self, other)

    def __floordiv__(self, other: Union[int, Dim]) -> Union[int, Dim]:
        return self._op(AionDimOp.AION_DIM_FLOOR_DIV, self, other)

    def __radd__(self, other: int) -> Union[int, Dim]:
        return self._op(AionDimOp.AION_DIM_ADD, other, self)

    def __rsub__(self, other: int) -> Union[int, Dim]:
        return self._op(AionDimOp.AION_DIM_SUB, other, self)

    def __rmul__(self, other: int) -> Union[int, Dim]:
        return self._op(AionDimOp.AION_DIM_MUL, other, self)

    def __rfloordiv__(self, other: int) -> Union[int, Dim]:
        return self._op(AionDimOp.AION_DIM_FLOOR_DIV, other, self)

    def max(self, other: Union[int, Dim]) -> Union[int, Dim]:
        """The larger of the two."""
        return self._op(AionDimOp.AION_DIM_MAX, self, other)

    def _op(self, op: AionDimOp, lhs: Union[int, Dim], rhs: Union[int, Dim]) -> Union[int, Dim]:
        if not isinstance(lhs, (int, Dim)) or not isinstance(rhs, (int, Dim)):
            return NotImplemented
        b = self._b
        return b._dim(builder_dim_op(b.ptr, op, b._dim_value(lhs), b._dim_value(rhs)))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, (str, Dim)):
            return NotImplemented
        return str(self) == str(other)

    def __hash__(self) -> int:
        return hash(str(self))

    def __str__(self) -> str:
        return builder_dim_text(self._b.ptr, self._value)

    __repr__ = __str__


# A length in `reshape` and `slice`: fixed, a name given to `input(dynamic=...)`, or one
# that follows from `TensorRef.dims`.
DimLike = Union[int, str, Dim]
