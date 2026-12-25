import numpy as np
import pytest

from gptchip.assemble import FIELDS, HardwareConfig, assemble, encode
from gptchip.quantize import matrices_of
from gptchip.shapes import ModelShape
from gptchip.simulate import ROOT


def decode(word: int) -> dict[str, int]:
    out = {}
    for name, width in reversed(FIELDS):
        out[name] = word & ((1 << width) - 1)
        word >>= width
    return out


def test_fields_match_the_hardware_struct() -> None:
    """The order and widths must be those of gc_pkg::instr_t, or every field is garbage."""
    import re

    text = (ROOT / "rtl" / "gc_pkg.sv").read_text().split("typedef struct packed {")[1]
    widths = {"op_e": 4, "post_e": 2, "dst_e": 2, "sat_e": 2}
    found = []
    for kind, high, name in re.findall(
        r"^\s*(\w+)(?: signed)?\s*(?:\[(\d+):0\])?\s+(\w+);", text, re.M
    ):
        found.append((name, int(high) + 1 if high else widths[kind]))
    assert tuple(found) == FIELDS
    assert sum(w for _, w in FIELDS) == 160


def test_encode_round_trip_and_limits() -> None:
    word = encode(op=3, rows=4096, cols=768, waddr=123456, shift2=-9)
    fields = decode(word)
    assert (fields["op"], fields["rows"], fields["cols"]) == (3, 4096, 768)
    assert fields["shift2"] == 64 - 9
    with pytest.raises(ValueError, match="does not fit"):
        encode(rows=8192)
    with pytest.raises(ValueError, match="unknown"):
        encode(colour=1)


@pytest.mark.parametrize("lanes", [4, 16, 64])
def test_every_weight_is_stored_once(tiny, lanes: int) -> None:
    image = assemble(tiny, lanes)
    layer = tiny.layers[1]
    matrices = [tiny.embedding, *(m for y in tiny.layers for m in matrices_of(y))]
    padded = sum(-(-m.weight.shape[0] // lanes) * (m.weight.shape[1] + 3) for m in matrices)
    assert len(image.weights) == padded + 5 * 3 * (tiny.shape.width // lanes)
    # Follow the last MLP matrix from its instruction back to its weights and scales.
    last = max(i for i, label in enumerate(image.labels) if label == "mlp out")
    fields = decode(image.program[last])
    beats = image.weights[fields["waddr"] : fields["waddr"] + fields["wlen"]]
    tiles = beats.reshape(-1, fields["cols"] + 3, lanes)
    stored = tiles[:, :-3].astype(np.int8).transpose(0, 2, 1).reshape(-1, fields["cols"])
    assert np.array_equal(stored[: fields["rows"]], layer.contract.weight)
    mult = tiles[:, -3].astype(int) + 256 * tiles[:, -2].astype(int)
    assert np.array_equal(mult.reshape(-1)[: fields["rows"]], layer.contract.mult)


def test_unsupported_shapes_are_refused() -> None:
    good = ModelShape(vocab=100, block=64, layers=1, heads=2, width=64)
    assert HardwareConfig.for_model(good, 16).kv_depth == 256
    with pytest.raises(ValueError, match="power of two"):
        HardwareConfig.for_model(good, 12)
    with pytest.raises(ValueError, match="32 channels"):
        HardwareConfig.for_model(ModelShape(100, 64, 1, 4, 64), 16)
    with pytest.raises(ValueError, match="covered by the proof"):
        HardwareConfig.for_model(ModelShape(100, 64, 1, 16, 512), 16)
    with pytest.raises(ValueError, match="rotary table"):
        HardwareConfig.for_model(ModelShape(100, 64, 1, 2, 64, rope_base=500.0), 16)
    with pytest.raises(ValueError, match="context"):
        HardwareConfig.for_model(ModelShape(100, 16, 1, 2, 64), 32)
