"""Op enums: the small primitive set every Function is built from."""
from __future__ import annotations

from enum import Enum, auto

class UnaryOps(Enum):
    """Element-wise ops on one buffer."""
    NEG = auto()
    RELU = auto()
    LOG = auto()
    EXP = auto()
    SQRT = auto()
    SIGMOID = auto()

class BinaryOps(Enum):
    """Element-wise ops on two buffers."""
    ADD = auto()
    SUB = auto()
    MUL = auto()
    DIV = auto()
    CMPLT = auto()
    MAX = auto()

class ReduceOps(Enum):
    """Ops that collapse one or more axes."""
    SUM = auto()
    MAX = auto()

class MovementOps(Enum):
    """Ops that change layout without changing values."""
    RESHAPE = auto()
    EXPAND = auto()
    PERMUTE = auto()
