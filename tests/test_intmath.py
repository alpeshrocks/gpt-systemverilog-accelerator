"""The integer operators against exact arithmetic and against the real functions."""

import math
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from gptchip import intmath
from gptchip.floatmodel import gelu as float_gelu
from gptchip.luts import table_files
from gptchip.shapes import NumberFormat
from gptchip.simulate import ROOT


@given(
    st.integers(-(2**31), 2**31 - 1), st.integers(0, 65535), st.integers(0, 48), st.integers(8, 16)
)
def test_requantise_is_round_half_up_then_clip(acc: int, mult: int, shift: int, bits: int) -> None:
    exact = Fraction(acc * mult, 1 << shift) + Fraction(1, 2)
    limit = 1 << (bits - 1)
    want = max(-limit, min(limit - 1, math.floor(exact) if shift else acc * mult))
    assert int(intmath.requantise(np.array(acc), mult, shift, bits)) == want


@given(st.floats(1e-9, 1e4))
def test_fixed_multiplier_keeps_sixteen_bits(value: float) -> None:
    mult, shift = intmath.fixed_multiplier(value)
    assert 1 << 15 <= mult < 1 << 16
    assert mult * 2.0**-shift == pytest.approx(value, rel=2**-16)


def test_fixed_multiplier_edges() -> None:
    assert intmath.fixed_multiplier(0.0) == (0, 0)
    assert intmath.fixed_multiplier(1.0) == (1 << 15, 15)
    with pytest.raises(ValueError, match="negative"):
        intmath.fixed_multiplier(-1.0)
    with pytest.raises(ValueError, match="outside"):
        intmath.fixed_multiplier(1e30)


def test_reciprocal_and_inverse_sqrt_errors_are_small() -> None:
    totals = np.unique(np.logspace(0, 19 * math.log10(2), 5000).astype(np.int64))
    mult, exponent = intmath.reciprocal(totals)
    assert np.max(np.abs(mult * 2.0 ** -(16 + exponent) * totals - 1)) < 0.0021
    totals = np.unique(np.logspace(0, 38 * math.log10(2), 5000).astype(np.int64))
    r, e = intmath.inverse_sqrt(totals)
    assert np.max(np.abs(r * 2.0 ** -(15 + e) * np.sqrt(totals) - 1)) < 0.0021


def test_gelu_error_is_below_one_output_step() -> None:
    y = np.arange(-(2**15), 2**15)
    got = intmath.gelu(y, 3, 12) * 2.0**-8
    want = np.minimum(float_gelu(y / 2048), 2047 / 256)
    assert np.max(np.abs(got - want)) < 1.1 / 256


def test_exponential_matches_and_vanishes() -> None:
    z = np.arange(0, 20 * 256)
    got = intmath.exp2_negative(z, 12) / 2047
    assert np.max(np.abs(got - 2.0 ** (-z / 256))) < 0.0005
    assert intmath.exp2_negative(np.array([131071]), 12)[0] == 0
    assert intmath.exp2_negative(np.array([0]), 12)[0] == 2047


def test_rotation_preserves_length_and_angle(rng: np.random.Generator) -> None:
    frequencies = intmath.rope_frequencies(32, 10_000.0)
    x = rng.integers(-20_000, 20_000, (256, 32))
    y = intmath.rotate(x, np.arange(256), frequencies, 12) * 16.0
    angles = np.outer(np.arange(256), 10_000.0 ** -(np.arange(0, 32, 2) / 32))
    even = x[:, 0::2] * np.cos(angles) - x[:, 1::2] * np.sin(angles)
    odd = x[:, 0::2] * np.sin(angles) + x[:, 1::2] * np.cos(angles)
    inside = (np.abs(even) < 32_000) & (np.abs(odd) < 32_000)
    # 8 units of rounding to 12 bits plus the angle error of the table on 28,000 units.
    assert np.max(np.abs(y[:, 0::2] - even)[inside]) < 8 + 28_300 * 0.0009
    assert np.max(np.abs(y[:, 1::2] - odd)[inside]) < 8 + 28_300 * 0.0009


def test_table_files_in_the_repository_are_current() -> None:
    for name, content in table_files(NumberFormat()).items():
        assert (ROOT / "rtl" / "luts" / name).read_text() == content, name


def test_activation_bits_are_checked() -> None:
    with pytest.raises(ValueError, match="activation_bits"):
        NumberFormat(7)
