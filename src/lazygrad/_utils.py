"""Shared type aliases and small helpers."""
from __future__ import annotations

from typing import Sequence, Tuple, Union

Shape = Tuple[int, ...]
Axis = Union[int, Tuple[int, ...], None]

def prod(shape: Sequence[int]) -> int:
    """Return the product of the entries of ``shape`` (1 for an empty shape)."""
    result = 1
    for dim in shape:
        result *= dim
    return result
  
def argsort(values: Sequence[int]) -> list[int]:
    """Return the indices that would sort ``values``.

    For a permutation, this is the inverse permutation.
    """
    return sorted(range(len(values)), key=values.__getitem__)
