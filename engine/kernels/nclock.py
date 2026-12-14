"""Read the monotonic clock directly from Numba without acquiring the GIL.

The driver passes a duration because Python may use a different clock epoch.
"""

from __future__ import annotations

import ctypes
import ctypes.util
from time import CLOCK_MONOTONIC

from llvmlite import binding, ir
from numba import njit, types
from numba.core import cgutils
from numba.extending import intrinsic


def _bind() -> None:
    path = ctypes.util.find_library("c")
    libc = ctypes.CDLL(path) if path else ctypes.CDLL(None)
    addr = ctypes.cast(libc.clock_gettime, ctypes.c_void_p).value
    binding.add_symbol("clock_gettime", addr)


_bind()


@intrinsic
def _clock_gettime_ns(typingctx):  # pragma: no cover - JIT internals
    sig = types.int64()

    def codegen(context, builder, sig, args):
        i64 = ir.IntType(64)
        i32 = ir.IntType(32)
        ts = builder.alloca(i64, size=2, name="ts")
        fnty = ir.FunctionType(i32, [i32, ir.PointerType(ir.IntType(8))])
        fn = cgutils.get_or_insert_function(builder.module, fnty, "clock_gettime")
        builder.call(
            fn,
            [
                ir.Constant(i32, CLOCK_MONOTONIC),
                builder.bitcast(ts, ir.PointerType(ir.IntType(8))),
            ],
        )
        sec = builder.load(builder.gep(ts, [ir.Constant(i32, 0)]))
        nsec = builder.load(builder.gep(ts, [ir.Constant(i32, 1)]))
        return builder.add(builder.mul(sec, ir.Constant(i64, 1_000_000_000)), nsec)

    return sig, codegen


@njit(cache=False)
def clock_ns() -> int:
    return _clock_gettime_ns()
