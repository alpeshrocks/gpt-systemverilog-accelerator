"""Break the hardware on purpose and see which tests notice.

A test that has never failed proves little. Each mutant is one plausible slip in one
SystemVerilog file. It faces three judges: the test of its block alone, on full-range
vectors; the whole chip with the real weights; and the whole chip with stress weights,
which were added after the first run showed what real weights never exercise.
"""

import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from gptchip import golden
from gptchip.assemble import assemble
from gptchip.blocks import run_check
from gptchip.intmath import IntArray
from gptchip.quantize import Matrix, QuantModel
from gptchip.simulate import ROOT, SimulationError, compile_simulator, run_chip


@dataclass(frozen=True)
class Mutant:
    name: str
    file: str
    block: str | None  # the block test that should see it, if the block has one
    old: str
    new: str


MUTANTS = (
    Mutant(
        "requantiser truncates instead of rounding",
        "round_saturate.sv",
        "requant",
        "17'(signed'(shifted[16:1])) + 17'(shifted[0])",
        "17'(signed'(shifted[16:1]))",
    ),
    Mutant("saturation ignored", "round_saturate.sv", "requant", "if (overflow)", "if (1'b0)"),
    Mutant(
        "8-bit limit off by one",
        "round_saturate.sv",
        "requant",
        "top = 17'sd127;",
        "top = 17'sd126;",
    ),
    Mutant(
        "sum not restarted after a tile",
        "mac_lane.sv",
        "mac_array",
        "first_q ? ACCW'(product) : acc",
        "1'b0 ? ACCW'(product) : acc",
    ),
    Mutant(
        "sine and cosine swapped for keys and queries",
        "rope_unit.sv",
        "rope_unit",
        "assign turn_even = second ? sine5 : cosine5;",
        "assign turn_even = second ? cosine5 : sine5;",
    ),
    Mutant(
        "rotation one position late",
        "gpt_core.sv",
        None,
        ".position(pos), .to_byte",
        ".position(pos + 1'b1), .to_byte",
    ),
    Mutant(
        "GELU correction kept past 4",
        "gelu_unit.sv",
        "gelu_unit",
        "near_zero <= magnitude < 17'd8192;",
        "near_zero <= 1'b1;",
    ),
    Mutant(
        "softmax maximum compared unsigned",
        "softmax_unit.sv",
        "softmax_unit",
        "score_valid && score > max",
        "score_valid && unsigned'(score) > unsigned'(max)",
    ),
    Mutant(
        "softmax weight not rounded",
        "softmax_unit.sv",
        "softmax_unit",
        "17'd1 << (shift - 5'd1)",
        "17'd0 << (shift - 5'd1)",
    ),
    Mutant(
        "epsilon left out of the norm",
        "rms_unit.sv",
        "rms_unit",
        "total <= SUMW'(epsilon);",
        "total <= SUMW'(epsilon & 32'd0);",
    ),
    Mutant(
        "residual sum wraps instead of saturating",
        "gpt_core.sv",
        None,
        "if (add_sum > 17'sd32767) fin_data <= 16'sh7fff;",
        "if (1'b0) fin_data <= 16'sh7fff;",
    ),
    Mutant(
        "next key read too early",
        "gpt_core.sv",
        None,
        "assign mac_a = is_wsum ? value_q : is_score ? key_q : word_q;",
        "assign mac_a = is_wsum ? value_q : is_score ? {key_q[N*8-9:0], key_q[N*8-1-:8]} : word_q;",
    ),
    Mutant(
        "last partial tile drains one lane short",
        "gpt_core.sv",
        None,
        "else if (is_score && last_tile) lane_last <= LN'(pos);",
        "else if (is_score && last_tile) lane_last <= LN'(pos) - LN'(pos != 0);",
    ),
    Mutant(
        "ties go to the higher token",
        "gpt_core.sv",
        None,
        "fin_data > best",
        "fin_data >= best",
    ),
)


def stress_model(model: QuantModel) -> QuantModel:
    """The same weights with outputs scaled up until every limit is hit.

    Real activations stay inside the calibrated ranges, so saturation, the far side of
    GELU and ties between logits hardly ever happen. Here they happen all the time.
    """

    def louder(matrix: Matrix, bits: int) -> Matrix:
        return replace(matrix, shift=np.maximum(matrix.shift - bits, 0))

    layers = [
        replace(
            layer,
            query=louder(layer.query, 1),
            key=louder(layer.key, 1),
            value=louder(layer.value, 2),
            project=louder(layer.project, 5),
            expand=louder(layer.expand, 4),
            contract=louder(layer.contract, 6),
        )
        for layer in model.layers
    ]
    e = model.embedding
    pairs = np.arange(len(e.weight)) & ~1  # every odd token copies its even neighbour
    twins = Matrix(e.weight[pairs], e.mult[pairs], e.shift[pairs])
    return replace(model, layers=layers, embedding=twins)


def try_mutant(model: QuantModel, mutant: Mutant, tokens: list[int], lanes: int) -> dict[str, Any]:
    """Build the chip with one fault and report which tests caught it."""
    with TemporaryDirectory(prefix="gptchip-") as scratch:
        rtl = Path(scratch) / "rtl"
        shutil.copytree(ROOT / "rtl", rtl)
        source = (rtl / mutant.file).read_text()
        if source.count(mutant.old) != 1:
            raise ValueError(f"mutant {mutant.name!r} no longer matches {mutant.file}")
        (rtl / mutant.file).write_text(source.replace(mutant.old, mutant.new))
        problems = run_check(mutant.block, rtl) if mutant.block else []
        binary = Path(scratch) / "chip"
        config = assemble(model, lanes).config
        compile_simulator(config, rtl, binary, warnings_are_errors=False)
        real = compare_whole_chip(model, tokens, lanes, binary)
        stress = compare_whole_chip(stress_model(model), tokens, lanes, binary)
    return {
        "mutant": mutant.name,
        "file": mutant.file,
        "block_test": (bool(problems) if mutant.block else None),
        "block_detail": f"{len(problems)} vectors wrong" if problems else "",
        "whole_chip": bool(real),
        "whole_chip_detail": real,
        "stress": bool(stress),
        "stress_detail": stress,
    }


def compare_whole_chip(
    model: QuantModel, tokens: list[int], lanes: int, binary: Path | None = None
) -> str:
    """Empty if every logit and the next token agree, else what went wrong."""
    expected: IntArray = golden.forward(model, np.array([tokens], dtype=np.int64))[0]
    try:
        result = run_chip(assemble(model, lanes), tokens, 1, binary=binary)
    except SimulationError as error:
        return str(error).strip().splitlines()[-1]
    different = int(np.count_nonzero(result.logits != expected))
    if different:
        return f"{different} of {expected.size} logits differ"
    if result.generated != [int(expected[-1].argmax())]:
        return "all logits agree, next token differs"
    return ""
