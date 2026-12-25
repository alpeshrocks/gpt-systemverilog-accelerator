"""What integer arithmetic costs: the float model against the golden model on new text."""

from typing import Any

import numpy as np

from gptchip import floatmodel, golden
from gptchip.checkpoint import FloatArray
from gptchip.intmath import IntArray
from gptchip.quantize import QuantModel, quantize
from gptchip.shapes import ModelShape, NumberFormat


def cross_entropy(logits: FloatArray, targets: IntArray) -> FloatArray:
    """Loss in nats per position."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    log_total = np.log(np.exp(shifted).sum(axis=-1))
    picked = np.take_along_axis(shifted, targets[..., None], axis=-1)[..., 0]
    out: FloatArray = log_total - picked
    return out


def interval(per_window: FloatArray, seed: int = 0, draws: int = 10_000) -> list[float]:
    """95% bootstrap interval of the mean; windows are resampled, not single tokens."""
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(per_window), (draws, len(per_window)))
    low, high = np.percentile(per_window[picks].mean(axis=1), [2.5, 97.5])
    return [float(low), float(high)]


def _weights_only(shape: ModelShape, weights: dict[str, FloatArray]) -> dict[str, FloatArray]:
    """Float model whose matrices were rounded to 8 bits, to separate the two losses."""
    out = dict(weights)
    for name, value in weights.items():
        if value.ndim == 2:
            scale = np.maximum(np.abs(value).max(axis=1, keepdims=True), 1e-30) / 127
            out[name] = np.rint(value / scale) * scale
    return out


def compare(
    shape: ModelShape,
    weights: dict[str, FloatArray],
    ranges: dict[str, float],
    inputs: IntArray,
    targets: IntArray,
    activation_bits: list[int],
    batch: int = 8,
) -> dict[str, Any]:
    """Loss and next-token agreement of every number format, with per-window raw values."""
    models: dict[str, QuantModel] = {
        f"{bits}-bit activations": quantize(shape, weights, ranges, NumberFormat(bits))
        for bits in activation_bits
    }
    rounded = _weights_only(shape, weights)
    losses: dict[str, list[FloatArray]] = {}
    agreement: dict[str, list[FloatArray]] = {}
    for start in range(0, len(inputs), batch):
        x, y = inputs[start : start + batch], targets[start : start + batch]
        reference = floatmodel.forward(shape, weights, x)
        choice = reference.argmax(axis=-1)

        def record(
            name: str, logits: FloatArray, y: IntArray = y, choice: IntArray = choice
        ) -> None:
            losses.setdefault(name, []).append(cross_entropy(logits, y).mean(axis=1))
            same = (logits.argmax(axis=-1) == choice).mean(axis=1)
            agreement.setdefault(name, []).append(same)

        record("float", reference)
        record("8-bit weights, float activations", floatmodel.forward(shape, rounded, x))
        for name, model in models.items():
            record(name, golden.forward(model, x).astype(np.float64) * model.logit_scale)
    base = np.concatenate(losses["float"])
    rows = []
    for name, parts in losses.items():
        loss, same = np.concatenate(parts), np.concatenate(agreement[name])
        rows.append(
            {
                "variant": name,
                "loss": float(loss.mean()),
                "loss_increase": float((loss - base).mean()),
                "loss_increase_95": interval(loss - base),
                "agreement": float(same.mean()),
                "agreement_95": interval(same),
                "loss_per_window": [round(float(v), 6) for v in loss],
                "agreement_per_window": [round(float(v), 6) for v in same],
            }
        )
    return {"windows": len(inputs), "positions": int(inputs.size), "rows": rows}
