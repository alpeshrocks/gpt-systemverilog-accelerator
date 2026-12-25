"""The reference: the sibling's GPT forward pass in floating point, written with NumPy.

It exists for two reasons. It measures what integer arithmetic costs, and its
`observe` hook feeds the calibration that picks the integer scales.
"""

import math
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from gptchip.checkpoint import FloatArray
from gptchip.shapes import ModelShape

IntArray = NDArray[np.int64]
Observer = Callable[[str, FloatArray], None]

_ERF_GRID = np.linspace(-6.0, 6.0, 1 << 16)
_ERF_VALUES = np.array([math.erf(x) for x in _ERF_GRID])


def gelu(x: FloatArray) -> FloatArray:
    """Exact GELU; erf comes from a dense interpolated table (error below 1e-8)."""
    out: FloatArray = 0.5 * x * (1.0 + np.interp(x / math.sqrt(2.0), _ERF_GRID, _ERF_VALUES))
    return out


def rope_tables(shape: ModelShape, steps: int) -> tuple[FloatArray, FloatArray]:
    exponents = np.arange(0, shape.head_dim, 2) / shape.head_dim
    angles = np.outer(np.arange(steps), shape.rope_base**-exponents)
    return np.cos(angles), np.sin(angles)


def _rotate(x: FloatArray, cos: FloatArray, sin: FloatArray) -> FloatArray:
    out = np.empty_like(x)
    even, odd = x[..., 0::2], x[..., 1::2]
    out[..., 0::2] = even * cos - odd * sin
    out[..., 1::2] = even * sin + odd * cos
    return out


def _rms_norm(x: FloatArray, gain: FloatArray, eps: float) -> FloatArray:
    out: FloatArray = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * gain
    return out


def forward(
    shape: ModelShape,
    weights: dict[str, FloatArray],
    ids: IntArray,
    observe: Observer | None = None,
) -> FloatArray:
    """Logits `[B, T, vocab]` for token ids `[B, T]`."""
    see = observe or (lambda _name, _value: None)
    batch, steps = ids.shape
    if steps > shape.block:
        raise ValueError(f"{steps} tokens do not fit a context of {shape.block}")
    cos, sin = rope_tables(shape, steps)
    hidden_future = np.triu(np.ones((steps, steps), dtype=bool), 1)
    x = weights["tok_emb.weight"][ids]
    see("residual", x)
    for layer in range(shape.layers):
        p = f"blocks.{layer}."
        n = _rms_norm(x, weights[p + "norm1.weight"], shape.norm_eps)
        see(p + "norm1", n)
        qkv = (n @ weights[p + "attn.qkv.weight"].T).reshape(
            batch, steps, 3, shape.heads, shape.head_dim
        )
        q, k, v = (qkv[:, :, i].transpose(0, 2, 1, 3) for i in range(3))
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        see(p + "q", q)
        see(p + "k", k)
        see(p + "v", v)
        scores = q @ k.transpose(0, 1, 3, 2) / math.sqrt(shape.head_dim)
        see(p + "scores", scores)
        scores = np.where(hidden_future, -np.inf, scores)
        shifted = np.exp(scores - scores.max(axis=-1, keepdims=True))
        attended = (shifted / shifted.sum(axis=-1, keepdims=True)) @ v
        joined = attended.transpose(0, 2, 1, 3).reshape(batch, steps, shape.width)
        x = x + joined @ weights[p + "attn.proj.weight"].T
        see("residual", x)
        n = _rms_norm(x, weights[p + "norm2.weight"], shape.norm_eps)
        see(p + "norm2", n)
        h = n @ weights[p + "mlp.fc.weight"].T
        see(p + "fc", h)
        x = x + gelu(h) @ weights[p + "mlp.proj.weight"].T
        see("residual", x)
    n = _rms_norm(x, weights["norm_f.weight"], shape.norm_eps)
    see("norm_f", n)
    logits: FloatArray = n @ weights["tok_emb.weight"].T
    see("logits", logits)
    return logits
