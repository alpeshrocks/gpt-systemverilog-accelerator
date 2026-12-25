"""The golden model: what the chip must output, for every logit, to the last bit.

The chip handles one token at a time and this model handles whole sequences at
once, but each step is the same integer operation in the same order, so the two
agree exactly. Products of integers run through float64 matrix multiplication,
which is exact here because no sum comes near 2**53.
"""

from collections.abc import Callable, Iterator, Sequence

import numpy as np

from gptchip.intmath import (
    IntArray,
    exp2_negative,
    gelu,
    inverse_sqrt,
    reciprocal,
    requantise,
    rope_frequencies,
    rotate,
    saturate,
)
from gptchip.quantize import Gain, Layer, Matrix, QuantModel

Trace = Callable[[str, IntArray], None]


def _dot(a: IntArray, b: IntArray) -> IntArray:
    out: IntArray = np.rint(a.astype(np.float64) @ b.astype(np.float64)).astype(np.int64)
    return out


def multiply(matrix: Matrix, x: IntArray, bits: int) -> IntArray:
    return requantise(_dot(x, matrix.weight.T), matrix.mult, matrix.shift, bits)


def normalise(gain: Gain, x: IntArray, epsilon: int, bits: int) -> IntArray:
    """RMSNorm: one inverse square root per token, one factor per channel."""
    r, e = inverse_sqrt((x * x).sum(axis=-1, keepdims=True) + epsilon)
    return requantise(x * r, gain.mult, gain.shift + e, bits)


def _attend(model: QuantModel, layer: Layer, x: IntArray, trace: Trace) -> IntArray:
    shape, bits = model.shape, model.fmt.activation_bits
    batch, steps, _ = x.shape
    positions = np.arange(steps)
    frequencies = rope_frequencies(shape.head_dim, shape.rope_base)

    def heads(y: IntArray) -> IntArray:
        return y.reshape(batch, steps, shape.heads, shape.head_dim).transpose(0, 2, 1, 3)

    n = normalise(layer.norm1, x, model.epsilon, bits)
    trace("norm1", n)
    q = rotate(heads(multiply(layer.query, n, 16)), positions, frequencies, bits)
    k = rotate(heads(multiply(layer.key, n, 16)), positions, frequencies, 8)
    v = heads(multiply(layer.value, n, 8))
    trace("q", q)
    trace("k", k)
    trace("v", v)
    scores = requantise(_dot(q, k.transpose(0, 1, 3, 2)), layer.score_mult, layer.score_shift, 16)
    trace("scores", scores)
    future = np.triu(np.ones((steps, steps), dtype=bool), 1)
    visible = np.where(future, np.iinfo(np.int64).min, scores)
    distance = np.where(future, 0, visible.max(axis=-1, keepdims=True) - scores)
    weights = np.where(future, 0, exp2_negative(distance, bits))
    trace("weights", weights)
    # Dividing after the sum saves one pass over the keys: the reciprocal of the
    # total becomes the factor of the requantiser.
    mult, exponent = reciprocal(weights.sum(axis=-1, keepdims=True))
    attended = requantise(_dot(weights, v), mult, 16 + exponent - (bits - 8), bits)
    joined: IntArray = attended.transpose(0, 2, 1, 3).reshape(batch, steps, shape.width)
    trace("attended", joined)
    return joined


def forward(model: QuantModel, ids: IntArray, trace: Trace | None = None) -> IntArray:
    """Integer logits `[B, T, vocab]` for token ids `[B, T]`; multiply by `logit_scale`."""
    see = trace or (lambda _name, _value: None)
    bits = model.fmt.activation_bits
    if ids.shape[1] > model.shape.block:
        raise ValueError("the sequence is longer than the key-value memory")
    e = model.embedding
    x = requantise(
        e.weight[ids], e.mult[ids][..., None], e.shift[ids][..., None] + model.embedding_shift, 16
    )
    see("embedding", x)
    for layer in model.layers:
        x = saturate(x + multiply(layer.project, _attend(model, layer, x, see), 16), 16)
        see("residual", x)
        n = normalise(layer.norm2, x, model.epsilon, bits)
        see("norm2", n)
        h = gelu(multiply(layer.expand, n, 16), layer.gelu_shift, bits)
        see("hidden", h)
        x = saturate(x + multiply(layer.contract, h, 16), 16)
        see("residual", x)
    n = normalise(model.norm_f, x, model.epsilon, bits)
    see("norm_f", n)
    return multiply(e, n, 16)


def generate(model: QuantModel, prompt: Sequence[int], count: int) -> Iterator[int]:
    """Greedy continuation; ties go to the lowest token id, as in the hardware."""
    ids = list(prompt)
    for _ in range(min(count, model.shape.block - len(ids) + 1)):
        logits = forward(model, np.array([ids], dtype=np.int64))[0, -1]
        token = int(np.argmax(logits))
        yield token
        ids.append(token)
