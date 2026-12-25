"""The arithmetic of the chip, one function per hardware operator.

Everything here is integer-only and mirrors a SystemVerilog block bit for bit. If a
line in this file changes, the matching file in `rtl/` has to change with it.
"""

from dataclasses import dataclass
from functools import cache

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]

# Formats fixed in hardware.
SCORE_FRACTION = 8  # attention scores are in units of log2, with 8 fraction bits
GELU_FRACTION = 11  # the first MLP matrix writes Q4.11
GELU_LIMIT = 4 << GELU_FRACTION  # beyond |x| = 4 GELU is x or 0
COS_FRACTION = 14
PHASE_BITS = 24
SINE_BITS = 10  # address bits of the quarter-wave table
RECIPROCAL_BITS = 8
MAX_SHIFT = 48


def saturate(value: IntArray, bits: int) -> IntArray:
    limit = 1 << (bits - 1)
    out: IntArray = np.clip(value, -limit, limit - 1)
    return out


def round_shift(value: IntArray, shift: IntArray | int) -> IntArray:
    """Arithmetic right shift that rounds half up; a shift of 0 returns the value."""
    s = np.asarray(shift, dtype=np.int64)
    half = np.where(s > 0, np.int64(1) << np.maximum(s - 1, 0), 0)
    out: IntArray = (value + half) >> s
    return out


def requantise(acc: IntArray, mult: IntArray | int, shift: IntArray | int, bits: int) -> IntArray:
    """`rtl/requant.sv`: multiply by an unsigned 16-bit factor, round, shift, saturate."""
    return saturate(round_shift(acc * np.asarray(mult, dtype=np.int64), shift), bits)


def fixed_multiplier(value: float) -> tuple[int, int]:
    """Express a positive real as `mult * 2**-shift` with a full 16-bit `mult`."""
    if value == 0.0:
        return 0, 0
    if value < 0.0:
        raise ValueError("requantisation factors must not be negative")
    exponent = int(np.floor(np.log2(value)))
    shift = 15 - exponent
    mult = round(value * 2.0**shift)
    if mult == 1 << 16:
        mult, shift = 1 << 15, shift - 1
    if not 0 <= shift <= MAX_SHIFT:
        raise ValueError(f"factor {value} needs a shift of {shift}, outside 0..{MAX_SHIFT}")
    return mult, shift


@dataclass(frozen=True)
class Tables:
    """Contents of the read-only memories in `rtl/luts/`."""

    exp2: IntArray
    reciprocal: IntArray
    rsqrt: IntArray
    gelu: IntArray
    sine: IntArray


@cache
def tables(activation_bits: int) -> Tables:
    full = ((1 << (activation_bits - 1)) - 1) << (16 - activation_bits)
    fraction = np.arange(1 << SCORE_FRACTION) / (1 << SCORE_FRACTION)
    exp2 = np.rint(full * 2.0**-fraction).astype(np.int64)

    middle = 1.0 + (np.arange(1 << RECIPROCAL_BITS) + 0.5) / (1 << RECIPROCAL_BITS)
    reciprocal = np.minimum(np.rint(65536 / middle), 65535).astype(np.int64)

    # Addressed by a mantissa in [1, 4) with 7 fraction bits, so 0..127 never occur.
    mantissa = (np.arange(512) + 0.5) / 128
    rsqrt = np.minimum(np.rint(32768 / np.sqrt(np.maximum(mantissa, 1.0))), 32767)

    from math import erfc, pi, sqrt

    u = (np.arange(512) + 0.5) / 128
    correction = [x * 0.5 * erfc(x / sqrt(2)) for x in u.tolist()]
    gelu = np.rint(np.array(correction) * (1 << GELU_FRACTION)).astype(np.int64)

    angle = (np.arange(1 << SINE_BITS) + 0.5) * (pi / 2) / (1 << SINE_BITS)
    sine = np.rint(np.sin(angle) * (1 << COS_FRACTION)).astype(np.int64)
    return Tables(exp2, reciprocal, rsqrt.astype(np.int64), gelu, sine)


def floor_log2(value: IntArray) -> IntArray:
    """Position of the leading one of positive integers below 2**52."""
    _, exponent = np.frexp(value.astype(np.float64))
    return exponent.astype(np.int64) - 1


def reciprocal(total: IntArray) -> tuple[IntArray, IntArray]:
    """`1 / total` as `(mult, exponent)`, meaning `mult * 2**-(16 + exponent)`."""
    k = floor_log2(total)
    aligned = (total << RECIPROCAL_BITS) >> k
    return tables(12).reciprocal[aligned - (1 << RECIPROCAL_BITS)], k


def inverse_sqrt(total: IntArray) -> tuple[IntArray, IntArray]:
    """`total ** -0.5` as `(r, e)`, meaning `r * 2**-(15 + e)`."""
    e = floor_log2(total) >> 1
    return tables(12).rsqrt[(total << 7) >> (2 * e)], e


def exp2_negative(z: IntArray, activation_bits: int) -> IntArray:
    """`2 ** -z` for `z >= 0` in score units, scaled so that `z = 0` gives full scale."""
    mantissa = tables(activation_bits).exp2[z & ((1 << SCORE_FRACTION) - 1)]
    shift = (z >> SCORE_FRACTION) + (16 - activation_bits)
    return np.where(shift > 16, 0, round_shift(mantissa, np.minimum(shift, 17)))


def gelu(y: IntArray, out_shift: int, activation_bits: int) -> IntArray:
    """GELU as `max(y, 0) - d(|y|)`: only the small even correction needs a table."""
    magnitude = np.abs(y)
    index = np.minimum(magnitude, GELU_LIMIT - 1) >> (GELU_FRACTION - 7)
    correction = np.where(magnitude < GELU_LIMIT, tables(activation_bits).gelu[index], 0)
    return saturate(round_shift(np.maximum(y, 0) - correction, out_shift), activation_bits)


def rope_frequencies(head_dim: int, base: float) -> IntArray:
    """Rotation per position of each channel pair, in units of 2**-24 turns."""
    turns = base ** -(np.arange(0, head_dim, 2) / head_dim) / (2 * np.pi)
    return np.rint(turns * (1 << PHASE_BITS)).astype(np.int64)


def sine_cosine(phase: IntArray) -> tuple[IntArray, IntArray]:
    """Sine and cosine of a 24-bit phase from one quarter-wave table."""
    top = (phase & ((1 << PHASE_BITS) - 1)) >> (PHASE_BITS - SINE_BITS - 2)
    table = tables(12).sine
    mask = (1 << SINE_BITS) - 1

    def wave(address: IntArray) -> IntArray:
        quadrant = (address >> SINE_BITS) & 3
        index = np.where(quadrant & 1, ~address & mask, address & mask)
        out: IntArray = np.where(quadrant & 2, -table[index], table[index])
        return out

    return wave(top), wave(top + (1 << SINE_BITS))


def rotate(x: IntArray, positions: IntArray, frequencies: IntArray, bits: int) -> IntArray:
    """`rtl/rope_unit.sv`: rotate channel pairs of 16-bit inputs, keep the top `bits` bits.

    `x` is `[..., T, head_dim]` and `positions` is `[T]`.
    """
    sine, cosine = sine_cosine(np.outer(positions, frequencies))
    even, odd = x[..., 0::2], x[..., 1::2]
    shift = COS_FRACTION + 16 - bits
    out = np.empty_like(x)
    out[..., 0::2] = saturate(round_shift(even * cosine - odd * sine, shift), bits)
    out[..., 1::2] = saturate(round_shift(even * sine + odd * cosine, shift), bits)
    return out
