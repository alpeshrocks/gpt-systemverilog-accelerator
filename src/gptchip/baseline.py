"""The baseline that could embarrass the chip: the same model on the laptop's CPU."""

import math
import os
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gptchip.checkpoint import FloatArray
from gptchip.floatmodel import rope_tables
from gptchip.shapes import ModelShape

Float32 = NDArray[np.float32]

# NumPy uses Apple's Accelerate on macOS and OpenBLAS elsewhere; each has its own switch.
THREAD_CAPS = ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS")


class CpuDecoder:
    """Float32 GPT with a key-value cache, one token per call."""

    def __init__(self, shape: ModelShape, weights: dict[str, FloatArray]) -> None:
        self.shape = shape
        self.w: dict[str, Float32] = {k: v.astype(np.float32) for k, v in weights.items()}
        cos, sin = rope_tables(shape, shape.block)
        self.cos, self.sin = cos.astype(np.float32), sin.astype(np.float32)
        size = (shape.layers, shape.heads, shape.block, shape.head_dim)
        self.keys = np.zeros(size, dtype=np.float32)
        self.values = np.zeros(size, dtype=np.float32)
        self.position = 0

    def _norm(self, x: Float32, name: str) -> Float32:
        scale = 1.0 / math.sqrt(float(x @ x) / len(x) + self.shape.norm_eps)
        out: Float32 = x * np.float32(scale) * self.w[name]
        return out

    def _rotate(self, x: Float32) -> Float32:
        cos, sin = self.cos[self.position], self.sin[self.position]
        out = np.empty_like(x)
        out[:, 0::2] = x[:, 0::2] * cos - x[:, 1::2] * sin
        out[:, 1::2] = x[:, 0::2] * sin + x[:, 1::2] * cos
        return out

    def step(self, token: int) -> Float32:
        shape, w, t = self.shape, self.w, self.position
        x = w["tok_emb.weight"][token]
        for i in range(shape.layers):
            p = f"blocks.{i}."
            qkv = w[p + "attn.qkv.weight"] @ self._norm(x, p + "norm1.weight")
            q, k, v = qkv.reshape(3, shape.heads, shape.head_dim)
            q = self._rotate(q)
            self.keys[i, :, t], self.values[i, :, t] = self._rotate(k), v
            scores = np.einsum("hc,htc->ht", q, self.keys[i, :, : t + 1])
            scores = scores / np.float32(math.sqrt(shape.head_dim))
            e = np.exp(scores - scores.max(axis=1, keepdims=True))
            attention = e / e.sum(axis=1, keepdims=True)
            joined = np.einsum("ht,htc->hc", attention, self.values[i, :, : t + 1]).reshape(-1)
            x = x + w[p + "attn.proj.weight"] @ joined
            h = w[p + "mlp.fc.weight"] @ self._norm(x, p + "norm2.weight")
            # The tanh form of GELU keeps NumPy fast; speed is all this class is for.
            c = np.float32(math.sqrt(2 / math.pi))
            h = 0.5 * h * (1 + np.tanh(c * (h + np.float32(0.044715) * h**3)))
            x = x + w[p + "mlp.proj.weight"] @ h
        self.position += 1
        out: Float32 = w["tok_emb.weight"] @ self._norm(x, "norm_f.weight")
        return out


def time_decoder(
    shape: ModelShape, weights: dict[str, FloatArray], rounds: int = 5
) -> dict[str, Any]:
    """Tokens per second over a full context, median of several rounds."""
    speeds = []
    for _ in range(rounds):
        decoder = CpuDecoder(shape, weights)
        token = 1
        begin = time.perf_counter()
        for _ in range(shape.block):
            token = int(np.argmax(decoder.step(token)))
        speeds.append(shape.block / (time.perf_counter() - begin))
    return {
        "tokens_per_second": float(np.median(speeds)),
        "all_rounds": [round(s, 1) for s in speeds],
        "load_average": os.getloadavg()[0],
        "blas": np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"],
        "thread_caps": {name: os.environ.get(name) for name in THREAD_CAPS},
        "note": "NumPy float32 with a key-value cache; the machine was shared with other jobs",
    }
