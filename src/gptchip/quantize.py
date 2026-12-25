"""Turn a float checkpoint into the integers the chip stores.

Weights are symmetric 8-bit with one scale per output row. Activation scales are
static: the largest magnitude seen on calibration text maps to full range. Every
scale ends up inside a 16-bit multiplier and a shift, so the chip never sees a
floating-point number.
"""

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from gptchip.checkpoint import FloatArray
from gptchip.floatmodel import forward
from gptchip.intmath import (
    GELU_FRACTION,
    SCORE_FRACTION,
    IntArray,
    fixed_multiplier,
)
from gptchip.shapes import ModelShape, NumberFormat


@dataclass(frozen=True)
class Matrix:
    """An 8-bit matrix `[rows, cols]` with a requantisation factor per output row."""

    weight: IntArray
    mult: IntArray
    shift: IntArray


@dataclass(frozen=True)
class Gain:
    """Per-channel normalisation gains, already multiplied by `sqrt(width)`."""

    mult: IntArray
    shift: IntArray


@dataclass(frozen=True)
class Layer:
    norm1: Gain
    query: Matrix
    key: Matrix
    value: Matrix
    score_mult: int
    score_shift: int
    project: Matrix
    norm2: Gain
    expand: Matrix
    gelu_shift: int
    contract: Matrix


@dataclass(frozen=True)
class QuantModel:
    shape: ModelShape
    fmt: NumberFormat
    embedding: Matrix
    embedding_shift: int
    epsilon: int
    layers: list[Layer]
    norm_f: Gain
    logit_scale: float
    calibration: dict[str, float] = field(default_factory=dict)

    def weight_bytes(self) -> int:
        """Bytes of 8-bit weights plus three bytes per requantisation factor."""
        total = 0
        for matrix in [self.embedding, *(m for y in self.layers for m in matrices_of(y))]:
            total += matrix.weight.size + 3 * matrix.mult.size
        gains = [self.norm_f, *(g for y in self.layers for g in (y.norm1, y.norm2))]
        return total + sum(3 * g.mult.size for g in gains)


def matrices_of(layer: Layer) -> list[Matrix]:
    return [v for f in fields(layer) if isinstance(v := getattr(layer, f.name), Matrix)]


def calibrate(
    shape: ModelShape, weights: dict[str, FloatArray], ids: IntArray, batch: int = 8
) -> dict[str, float]:
    """Largest magnitude of every activation over `ids` (`[B, block]`)."""
    ranges: dict[str, float] = {}

    def observe(name: str, value: FloatArray) -> None:
        ranges[name] = max(ranges.get(name, 0.0), float(np.abs(value).max()))

    for start in range(0, len(ids), batch):
        forward(shape, weights, ids[start : start + batch], observe)
    return ranges


def _factors(values: FloatArray) -> tuple[IntArray, IntArray]:
    pairs = [fixed_multiplier(float(v)) for v in values]
    return (
        np.array([m for m, _ in pairs], dtype=np.int64),
        np.array([s for _, s in pairs], dtype=np.int64),
    )


def _matrix(weight: FloatArray, scale_in: float, scale_out: float) -> Matrix:
    row_scale = np.abs(weight).max(axis=1) / 127
    safe = np.where(row_scale > 0, row_scale, 1.0)
    codes = np.rint(weight / safe[:, None]).astype(np.int64)
    mult, shift = _factors(row_scale * scale_in / scale_out)
    return Matrix(codes, mult, shift)


def _gain(gain: FloatArray, width: int, scale_out: float) -> Gain:
    # inverse_sqrt() returns r * 2**-15 with the exponent applied at run time.
    return Gain(*_factors(gain * np.sqrt(width) * 2.0**-15 / scale_out))


def quantize(
    shape: ModelShape,
    weights: dict[str, FloatArray],
    ranges: dict[str, float],
    fmt: NumberFormat | None = None,
    residual_headroom: float = 1.25,
) -> QuantModel:
    """Build the integer model from float weights and calibrated activation ranges."""
    fmt = fmt or NumberFormat()
    bits = fmt.activation_bits
    full = (1 << (bits - 1)) - 1
    fraction = int(np.floor(np.log2(32767 / (ranges["residual"] * residual_headroom))))
    residual = 2.0**-fraction
    layers = []
    for index in range(shape.layers):
        p = f"blocks.{index}."
        qkv = weights[p + "attn.qkv.weight"]
        d = shape.width
        s_n1 = ranges[p + "norm1"] / full
        s_q, s_k = ranges[p + "q"] / full, ranges[p + "k"] / 127
        s_v = ranges[p + "v"] / 127
        s_attended = s_v / 2 ** (bits - 8)
        s_n2 = ranges[p + "norm2"] / full
        gelu_shift = max(0, int(np.ceil(np.log2(ranges[p + "fc"] * 2**GELU_FRACTION / full))))
        s_hidden = 2.0 ** (gelu_shift - GELU_FRACTION)
        score = s_q * s_k / np.sqrt(shape.head_dim) * np.log2(np.e) * 2**SCORE_FRACTION
        score_mult, score_shift = fixed_multiplier(float(score))
        layers.append(
            Layer(
                norm1=_gain(weights[p + "norm1.weight"], d, s_n1),
                query=_matrix(qkv[:d], s_n1, s_q / 2 ** (16 - bits)),
                key=_matrix(qkv[d : 2 * d], s_n1, s_k / 2**8),
                value=_matrix(qkv[2 * d :], s_n1, s_v),
                score_mult=score_mult,
                score_shift=score_shift,
                project=_matrix(weights[p + "attn.proj.weight"], s_attended, residual),
                norm2=_gain(weights[p + "norm2.weight"], d, s_n2),
                expand=_matrix(weights[p + "mlp.fc.weight"], s_n2, 2.0**-GELU_FRACTION),
                gelu_shift=gelu_shift,
                contract=_matrix(weights[p + "mlp.proj.weight"], s_hidden, residual),
            )
        )
    # The tied matrix is stored once, so one factor per token serves both the logits
    # and the embedding. That works because the two uses differ by a power of two.
    s_nf = ranges["norm_f"] / full
    wanted = ranges["logits"] * 1.25 / 32767
    embedding_shift = int(np.floor(np.log2(s_nf * residual / wanted)))
    logit_scale = s_nf * residual * 2.0**-embedding_shift
    embedding = _matrix(weights["tok_emb.weight"], s_nf, logit_scale)
    if int(embedding.shift[embedding.mult > 0].min()) + embedding_shift < 0:
        raise ValueError("the embedding needs a left shift, which the chip does not have")
    return QuantModel(
        shape=shape,
        fmt=fmt,
        embedding=embedding,
        embedding_shift=embedding_shift,
        epsilon=max(1, round(shape.norm_eps * shape.width / residual**2)),
        layers=layers,
        norm_f=_gain(weights["norm_f.weight"], shape.width, s_nf),
        logit_scale=logit_scale,
        calibration=dict(ranges),
    )


_MATRICES = ("query", "key", "value", "project", "expand", "contract")
_SCALARS = ("score_mult", "score_shift", "gelu_shift")


def save_model(model: QuantModel, path: Path) -> None:
    """Store the integers in one compressed NumPy file."""
    data: dict[str, Any] = {
        "shape": np.array(repr(model.shape.to_dict())),
        "activation_bits": np.array(model.fmt.activation_bits),
        "embedding_shift": np.array(model.embedding_shift),
        "epsilon": np.array(model.epsilon),
        "logit_scale": np.array(model.logit_scale),
    }

    def put_matrix(name: str, m: Matrix) -> None:
        data[name + ".weight"] = m.weight.astype(np.int8)
        data[name + ".mult"] = m.mult.astype(np.uint16)
        data[name + ".shift"] = m.shift.astype(np.uint8)

    def put_gain(name: str, g: Gain) -> None:
        data[name + ".mult"] = g.mult.astype(np.uint16)
        data[name + ".shift"] = g.shift.astype(np.uint8)

    put_matrix("embedding", model.embedding)
    put_gain("norm_f", model.norm_f)
    for i, layer in enumerate(model.layers):
        for name in _MATRICES:
            put_matrix(f"{i}.{name}", getattr(layer, name))
        put_gain(f"{i}.norm1", layer.norm1)
        put_gain(f"{i}.norm2", layer.norm2)
        for name in _SCALARS:
            data[f"{i}.{name}"] = np.array(getattr(layer, name))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)


def load_model(path: Path) -> QuantModel:
    from ast import literal_eval

    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}

    def ints(name: str) -> IntArray:
        out: IntArray = data[name].astype(np.int64)
        return out

    def matrix(name: str) -> Matrix:
        return Matrix(ints(name + ".weight"), ints(name + ".mult"), ints(name + ".shift"))

    def gain(name: str) -> Gain:
        return Gain(ints(name + ".mult"), ints(name + ".shift"))

    shape = ModelShape(**literal_eval(str(data["shape"])))
    layers = [
        Layer(
            norm1=gain(f"{i}.norm1"),
            norm2=gain(f"{i}.norm2"),
            query=matrix(f"{i}.query"),
            key=matrix(f"{i}.key"),
            value=matrix(f"{i}.value"),
            project=matrix(f"{i}.project"),
            expand=matrix(f"{i}.expand"),
            contract=matrix(f"{i}.contract"),
            score_mult=int(data[f"{i}.score_mult"]),
            score_shift=int(data[f"{i}.score_shift"]),
            gelu_shift=int(data[f"{i}.gelu_shift"]),
        )
        for i in range(shape.layers)
    ]
    return QuantModel(
        shape=shape,
        fmt=NumberFormat(int(data["activation_bits"])),
        embedding=matrix("embedding"),
        embedding_shift=int(data["embedding_shift"]),
        epsilon=int(data["epsilon"]),
        layers=layers,
        norm_f=gain("norm_f"),
        logit_scale=float(data["logit_scale"]),
    )
