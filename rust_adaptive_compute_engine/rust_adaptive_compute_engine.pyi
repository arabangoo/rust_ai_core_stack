"""Runs one computation on the CPU, the GPU, or both, whichever is fastest here."""

import os
from typing import Any, Literal, Optional, Sequence as _Sequence, Union

import numpy as np
from numpy.typing import NDArray

__version__: str

_Path = Union[str, "os.PathLike[str]"]
_Array = NDArray[np.float32]
# A number is the share of the rows that the GPU gets, from 0.0 to 1.0.
_Policy = Union[Literal["auto", "cpu", "gpu"], float]

class EngineError(RuntimeError):
    """Base class of the errors below. Wrong shapes and names raise ValueError instead."""

class UnsupportedError(EngineError):
    """The device, backend, or option is not available."""

class DeviceLostError(EngineError):
    """The GPU stopped working. Later calls on it fail too."""

class OutOfMemoryError(EngineError):
    """A memory budget or device limit was exceeded."""

class Weight:
    """Coefficients of a matrix product."""

    def __init__(
        self,
        format: Literal["f32", "q4_k", "q6_k"],
        inputs: int,
        outputs: int,
        data: Union[bytes, bytearray, NDArray[np.uint8]],
    ) -> None:
        """Raw bytes in the layout of GGUF files. The data is copied."""
    @staticmethod
    def from_f32(values: _Array) -> Weight:
        """`values` has the shape (outputs, inputs), like `torch.nn.Linear.weight`."""
    @property
    def format(self) -> str: ...
    @property
    def inputs(self) -> int: ...
    @property
    def outputs(self) -> int: ...
    @property
    def nbytes(self) -> int: ...
    def dequantize(self) -> _Array:
        """The coefficients as an array of shape (outputs, inputs)."""

class Value:
    """One intermediate result. Only the ProgramBuilder that made it accepts it."""

class ProgramBuilder:
    """Records operations on one row."""

    def __init__(self, input_width: int) -> None: ...
    def input(self) -> Value: ...
    def constant(self, values: Union[_Array, _Sequence[float]]) -> Value:
        """A vector shared by all rows."""
    def matmul(self, x: Value, weight: Weight) -> Value: ...
    def rms_norm(self, x: Value, eps: float, groups: int = 1) -> Value:
        """`x / sqrt(mean(x**2) + eps)`, separately for each of `groups` equal parts."""
    def attention(
        self,
        q: Value,
        k: Value,
        v: Value,
        *,
        heads: int,
        kv_heads: Optional[int] = None,
        rotary_base: Optional[float] = None,
    ) -> Value:
        """Causal attention to this row and the earlier rows of a Sequence."""
    def unary(
        self,
        op: Literal[
            "silu", "gelu_tanh", "relu", "sigmoid", "tanh", "exp", "abs", "square", "scale", "offset"
        ],
        x: Value,
        c: Optional[float] = None,
    ) -> Value:
        """Only "scale" (x * c) and "offset" (x + c) take the constant."""
    def binary(self, op: Literal["add", "sub", "mul", "min", "max"], a: Value, b: Value) -> Value: ...
    def finish(self, output: Value) -> Program: ...

class Program:
    """A finished description, ready for Engine.compile."""

    @staticmethod
    def matmul(weight: Weight) -> Program: ...
    @staticmethod
    def gated_ffn(gate: Weight, up: Weight, down: Weight) -> Program:
        """`down(silu(gate(x)) * up(x))`"""
    @property
    def input_width(self) -> int: ...
    @property
    def output_width(self) -> int: ...
    @property
    def weight_bytes(self) -> int: ...

class ProbeReport:
    """The result of testing one GPU backend."""

    @property
    def backend(self) -> str: ...
    @property
    def adapter(self) -> str: ...
    @property
    def integer(self) -> bool:
        """Whether "fast" precision uses 8-bit integers on the GPU too."""
    @property
    def failure(self) -> Optional[str]:
        """Why the backend is not used, or None."""

class Engine:
    """Devices, thread pools, and measurements. Create one and share it."""

    def __init__(
        self,
        *,
        precision: Literal["fast", "exact"] = "fast",
        threads: Optional[int] = None,
        cpu_only: bool = False,
        backends: Optional[_Sequence[Literal["dx12", "vulkan", "metal"]]] = None,
        gpu_memory_budget: Optional[int] = None,
        gpu_timeout: float = 60.0,
        cache: bool = True,
        cache_dir: Optional[_Path] = None,
        probe_program: Optional[_Path] = None,
    ) -> None:
        """The first engine on a machine tests the GPU in a child process for a few seconds.

        With `cache=False` nothing is stored and the test runs every time.
        """
    @property
    def gpu_name(self) -> Optional[str]: ...
    @property
    def probe_reports(self) -> list[ProbeReport]: ...
    def compile(self, program: Program) -> Kernel: ...

class Report:
    """What happened in one call. Times are in seconds."""

    @property
    def rows(self) -> int: ...
    @property
    def gpu_rows(self) -> int: ...
    @property
    def elapsed(self) -> float: ...
    @property
    def cpu_time(self) -> Optional[float]:
        """None if the call recovered from a GPU failure."""
    @property
    def gpu_time(self) -> Optional[float]:
        """None if the call recovered from a GPU failure."""
    @property
    def recovered(self) -> Optional[str]:
        """Why the GPU failed, if the CPU had to recompute its rows. The output is correct."""

class Sequence:
    """Keys and values of the rows that attention has seen. Made by Kernel.sequence."""

    def __len__(self) -> int: ...
    @property
    def nbytes(self) -> int: ...
    def truncate(self, len: int) -> None:
        """Keep only the first `len` rows."""
    def copy(self) -> Sequence:
        """An independent branch that shares the stored values until one side changes."""
    def __copy__(self) -> Sequence: ...

class Kernel:
    """A compiled program. Can be called from several threads."""

    def run(
        self, x: _Array, *, policy: Optional[_Policy] = None, out: Optional[_Array] = None
    ) -> tuple[_Array, Report]:
        """Compute every row of `x`, which has the shape (rows, input_width).

        Returns the output, of shape (rows, output_width), and a report. With `out`,
        the result is written there and `out` is returned.
        """
    def sequence(self) -> Sequence:
        """An empty sequence for `extend`."""
    def extend(
        self,
        sequence: Sequence,
        x: _Array,
        *,
        policy: Optional[_Policy] = None,
        out: Optional[_Array] = None,
    ) -> tuple[_Array, Report]:
        """Compute the rows that follow `sequence` and add them to it.

        Programs with attention run only this way, and only on one device per call.
        """
    def planned_gpu_rows(self, rows: int) -> int:
        """How many of `rows` rows the "auto" policy would give the GPU now."""
    @property
    def gpu_error(self) -> Optional[str]:
        """Why this kernel cannot use the GPU, or None."""
    @property
    def input_width(self) -> int: ...
    @property
    def output_width(self) -> int: ...

def _probe_child() -> Any: ...
