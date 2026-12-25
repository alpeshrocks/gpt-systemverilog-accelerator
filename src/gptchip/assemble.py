"""Lay the integers out in weight memory and write the program that uses them.

A matrix becomes tiles of N rows. Beat `c` of a tile holds column `c` of those N rows,
because the array multiplies N rows by one shared input per cycle. Three more beats per
tile hold the requantisation factors: multiplier low bytes, high bytes, shifts.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from gptchip.intmath import IntArray
from gptchip.luts import ROPE_BASE
from gptchip.quantize import Gain, Matrix, QuantModel
from gptchip.shapes import ModelShape

SCALE_BEATS = 3
INSTRUCTION_BYTES = 20
MAX_TERMS = 1024  # the bound proved in formal/mac_lane.sby

OPS = {"end": 0, "embed": 1, "norm": 2, "matmul": 3, "score": 4, "wsum": 5, "gate": 6}
POST = {"none": 0, "add": 1, "gelu": 2, "rope": 3}
DESTINATION = {"vbuf": 0, "key": 1, "value": 2, "logit": 3}
SATURATE = {"8": 0, "act": 1, "16": 2}

# Field widths in the order of gc_pkg::instr_t, most significant first.
FIELDS: tuple[tuple[str, int], ...] = (
    ("spare", 6),
    ("op", 4),
    ("post", 2),
    ("dst_sel", 2),
    ("sat", 2),
    ("src", 12),
    ("dst", 12),
    ("rows", 13),
    ("cols", 11),
    ("waddr", 20),
    ("wlen", 20),
    ("kvbase", 18),
    ("head", 10),
    ("mult", 16),
    ("shift", 6),
    ("shift2", 6),
)


@dataclass(frozen=True)
class HardwareConfig:
    """Parameters of one build of the core."""

    lanes: int = 16
    context: int = 64
    kv_depth: int = 512
    vbuf_depth: int = 512
    xbuf_depth: int = 64
    program_depth: int = 64
    weight_depth: int = 16384

    @classmethod
    def for_model(cls, shape: ModelShape, lanes: int) -> "HardwareConfig":
        if lanes & (lanes - 1) or lanes < 4:
            raise ValueError("lanes must be a power of two, at least 4")
        if shape.width % lanes or shape.head_dim != 32:
            raise ValueError("width must be a multiple of lanes, and heads must have 32 channels")
        if shape.rope_base != ROPE_BASE:
            raise ValueError(f"the rotary table in rtl/luts is built for base {ROPE_BASE:g}")
        if shape.block < lanes:
            raise ValueError("the context must be at least as long as the array is wide")
        if max(shape.hidden, shape.block) > MAX_TERMS:
            raise ValueError(f"sums longer than {MAX_TERMS} terms are not covered by the proof")
        beats = sum(m.size for m in _matrix_tiles(shape, lanes)) + 3 * (
            (2 * shape.layers + 1) * shape.width // lanes
        )
        return cls(
            lanes=lanes,
            context=_power_of_two(shape.block),
            kv_depth=_power_of_two(shape.layers * shape.width * shape.block // lanes),
            vbuf_depth=_power_of_two(5 * shape.width),
            xbuf_depth=_power_of_two(shape.width),
            program_depth=_power_of_two(5 + shape.layers * (8 + 2 * shape.heads)),
            weight_depth=_power_of_two(beats),
        )

    def parameters(self) -> dict[str, int]:
        return {
            "N": self.lanes,
            "CTX": self.context,
            "KV_DEPTH": self.kv_depth,
            "VBUF_DEPTH": self.vbuf_depth,
            "XBUF_DEPTH": self.xbuf_depth,
            "PROG_DEPTH": self.program_depth,
        }


@dataclass(frozen=True)
class _Extent:
    rows: int
    cols: int
    lanes: int

    @property
    def size(self) -> int:
        return -(-self.rows // self.lanes) * (self.cols + SCALE_BEATS)


def _matrix_tiles(shape: ModelShape, lanes: int) -> list[_Extent]:
    d, h = shape.width, shape.hidden
    layer = [_Extent(d, d, lanes)] * 4 + [_Extent(h, d, lanes), _Extent(d, h, lanes)]
    return [_Extent(shape.vocab, d, lanes), *layer * shape.layers]


def _power_of_two(value: int) -> int:
    return 1 << (value - 1).bit_length()


@dataclass(frozen=True)
class Image:
    """Everything the host loads into the chip and its memory."""

    config: HardwareConfig
    weights: NDArray[np.uint8]  # [beats, lanes]
    program: list[int]
    labels: list[str]
    epsilon: int
    vocab: int

    def program_bytes(self) -> bytes:
        return b"".join(word.to_bytes(INSTRUCTION_BYTES, "little") for word in self.program)


def encode(**values: int) -> int:
    """Pack named fields into one instruction word."""
    word = 0
    for name, width in FIELDS:
        value = values.pop(name, 0)
        low = -(1 << (width - 1)) if name == "shift2" else 0
        if not low <= value < 1 << width:
            raise ValueError(f"{name}={value} does not fit {width} bits")
        word = (word << width) | (value & ((1 << width) - 1))
    if values:
        raise ValueError(f"unknown fields: {sorted(values)}")
    return word


@dataclass
class _Builder:
    lanes: int
    beats: list[NDArray[np.uint8]] = field(default_factory=list)
    size: int = 0
    program: list[int] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)

    def _store(self, tiles: IntArray) -> tuple[int, int]:
        flat = (tiles.reshape(-1, self.lanes) & 0xFF).astype(np.uint8)
        start, self.size = self.size, self.size + len(flat)
        self.beats.append(flat)
        return start, len(flat)

    def _split(self, values: IntArray) -> IntArray:
        padding = -len(values) % self.lanes
        padded = np.pad(values, [(0, padding)] + [(0, 0)] * (values.ndim - 1))
        return padded.reshape(-1, self.lanes, *values.shape[1:])

    def _scales(self, mult: IntArray, shift: IntArray) -> IntArray:
        m, s = self._split(mult), self._split(shift)
        return np.stack([m & 0xFF, m >> 8, s], axis=1)

    def matrix(self, matrix: Matrix) -> tuple[int, int]:
        columns = self._split(matrix.weight).transpose(0, 2, 1)
        scales = self._scales(matrix.mult, matrix.shift)
        return self._store(np.concatenate([columns, scales], axis=1))

    def gain(self, gain: Gain) -> tuple[int, int]:
        return self._store(self._scales(gain.mult, gain.shift))

    def emit(self, label: str, **fields: int) -> None:
        self.labels.append(label)
        self.program.append(encode(**fields))


def assemble(model: QuantModel, lanes: int) -> Image:
    """Compile a quantised model for a core with `lanes` multiplier lanes."""
    shape = model.shape
    config = HardwareConfig.for_model(shape, lanes)
    d, hidden, hd = shape.width, shape.hidden, shape.head_dim
    build = _Builder(lanes)
    act, wide, byte = SATURATE["act"], SATURATE["16"], SATURATE["8"]

    def matmul(label: str, matrix: Matrix, post: str, to: str, sat: int, **more: int) -> None:
        rows, cols = matrix.weight.shape
        waddr, wlen = build.matrix(matrix)
        build.emit(
            label,
            op=OPS["matmul"],
            post=POST[post],
            dst_sel=DESTINATION[to],
            sat=sat,
            rows=rows,
            cols=cols,
            waddr=waddr,
            wlen=wlen,
            **more,
        )

    def norm(gain: Gain) -> None:
        waddr, wlen = build.gain(gain)
        build.emit("norm", op=OPS["norm"], rows=d, dst=0, sat=act, waddr=waddr, wlen=wlen)

    # The tied matrix comes first in memory; the output instruction reuses it.
    table, table_beats = build.matrix(model.embedding)
    build.emit(
        "embed",
        op=OPS["embed"],
        rows=d,
        cols=d,
        sat=wide,
        waddr=table,
        shift2=model.embedding_shift,
    )
    query, attended, expanded = d, 2 * d, d
    for index, layer in enumerate(model.layers):
        base = index * d * config.context // lanes
        norm(layer.norm1)
        matmul("qkv", layer.query, "rope", "vbuf", wide, dst=query)
        matmul("qkv", layer.key, "rope", "key", wide, kvbase=base)
        matmul("qkv", layer.value, "none", "value", byte, kvbase=base)
        for head in range(shape.heads):
            build.emit(
                "score",
                op=OPS["score"],
                src=query + head * hd,
                cols=hd,
                kvbase=base,
                head=head * hd,
                sat=wide,
                mult=layer.score_mult,
                shift=layer.score_shift,
            )
            build.emit(
                "weighted sum",
                op=OPS["wsum"],
                dst=attended,
                cols=hd,
                kvbase=base,
                head=head * hd,
                sat=act,
                shift2=model.fmt.activation_bits - 8,
            )
        matmul("attention out", layer.project, "add", "vbuf", wide, src=attended)
        norm(layer.norm2)
        matmul("mlp in", layer.expand, "gelu", "vbuf", wide, dst=expanded, shift2=layer.gelu_shift)
        matmul("mlp out", layer.contract, "add", "vbuf", wide, src=expanded)
    build.emit("gate", op=OPS["gate"])
    norm(model.norm_f)
    build.emit(
        "logits",
        op=OPS["matmul"],
        dst_sel=DESTINATION["logit"],
        sat=wide,
        rows=shape.vocab,
        cols=d,
        waddr=table,
        wlen=table_beats,
    )
    build.emit("end", op=OPS["end"])
    if hidden + expanded > config.vbuf_depth or len(build.program) > config.program_depth:
        raise ValueError("the model does not fit the configured core")
    weights = np.concatenate(build.beats)
    return Image(config, weights, build.program, build.labels, model.epsilon, shape.vocab)


def merge_labels(labels: Sequence[str], values: dict[int, IntArray]) -> dict[str, IntArray]:
    """Add up per-instruction counters that carry the same label."""
    out: dict[str, IntArray] = {}
    for pc, value in values.items():
        out[labels[pc]] = out.get(labels[pc], np.zeros_like(value)) + value
    return out
