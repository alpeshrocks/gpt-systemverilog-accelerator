"""The SystemVerilog against the golden model, block by block and as a whole."""

import dataclasses

import numpy as np
import pytest

from gptchip import golden
from gptchip.assemble import assemble
from gptchip.blocks import CHECKS, four_state_run, golden_logits, run_check
from gptchip.mutate import compare_whole_chip, stress_model
from gptchip.quantize import Matrix, QuantModel
from gptchip.simulate import ROOT, MemoryTiming, build_simulator, run_chip
from gptchip.synth import prove


@pytest.mark.toolchain("icarus")
@pytest.mark.parametrize("block", sorted(CHECKS))
def test_block_matches_the_integer_functions(block: str) -> None:
    assert run_check(block, ROOT / "rtl") == []


@pytest.mark.toolchain("icarus")
def test_no_unknown_bits_reach_a_logit(tiny: QuantModel) -> None:
    tokens = [17, 300, 5]
    assert np.array_equal(four_state_run(tiny, tokens), golden_logits(tiny, tokens))


@pytest.mark.toolchain("verilator")
@pytest.mark.parametrize("lanes", [8, 16])
def test_every_logit_is_bit_exact(tiny: QuantModel, lanes: int, rng: np.random.Generator) -> None:
    tokens = rng.integers(0, tiny.shape.vocab, tiny.shape.block).tolist()
    run = run_chip(assemble(tiny, lanes), tokens)
    assert run.logits.shape == (tiny.shape.block, tiny.shape.vocab)
    assert np.array_equal(run.logits, golden_logits(tiny, tokens))


@pytest.mark.toolchain("verilator")
@pytest.mark.parametrize(
    "timing",
    [
        MemoryTiming.ideal(),
        MemoryTiming(latency=200, gap=2, refresh_interval=97, refresh_length=13),
        MemoryTiming(latency=3, gap=0, refresh_interval=7, refresh_length=3),
    ],
)
@pytest.mark.parametrize("prefetch", [True, False])
def test_memory_timing_changes_cycles_but_no_bits(
    tiny: QuantModel, timing: MemoryTiming, prefetch: bool
) -> None:
    tokens = [9, 41, 77, 200, 495, 0]
    run = run_chip(assemble(tiny, 16), tokens, timing=timing, prefetch=prefetch)
    assert np.array_equal(run.logits, golden_logits(tiny, tokens))


@pytest.mark.toolchain("verilator")
def test_generation_and_partial_logits(tiny: QuantModel, tokenizer) -> None:
    prompt = tokenizer.encode("The little robot")
    image = assemble(tiny, 16)
    run = run_chip(image, prompt, 12, all_logits=False)
    assert run.generated == list(golden.generate(tiny, prompt, 12))
    # Without logits a prompt token stops at the gate and is cheaper.
    assert len(run.logits) == 12
    assert run.tokens[0].cycles < run.tokens[-1].cycles - 1500


@pytest.mark.toolchain("verilator")
def test_ties_go_to_the_lowest_token(tiny: QuantModel) -> None:
    """Three identical embedding rows give three equal logits; the first must win."""
    e = tiny.embedding
    best = int(golden_logits(tiny, [20])[0].argmax())
    rows = [min(best, 100), 101, 102]
    weight, mult, shift = e.weight.copy(), e.mult.copy(), e.shift.copy()
    weight[rows], mult[rows], shift[rows] = weight[best], mult[best], shift[best]
    model = dataclasses.replace(tiny, embedding=Matrix(weight, mult, shift))
    expected = golden_logits(model, [20])[0]
    assert np.count_nonzero(expected == expected.max()) >= 3
    run = run_chip(assemble(model, 16), [20], 1)
    assert run.generated == [int(np.flatnonzero(expected == expected.max())[0])]


@pytest.mark.toolchain("verilator")
def test_exact_when_every_limit_is_hit(tiny: QuantModel, rng: np.random.Generator) -> None:
    model = stress_model(tiny)
    tokens = rng.integers(0, tiny.shape.vocab, 40).tolist()
    seen: dict[str, np.ndarray] = {}
    golden.forward(model, np.array([tokens]), lambda k, v: seen.update({k: v}))
    assert np.abs(seen["residual"]).max() >= 32767
    assert np.abs(seen["v"]).max() == 128
    assert seen["hidden"].max() == 2047
    assert compare_whole_chip(model, tokens, 16) == ""


@pytest.mark.toolchain("verilator")
def test_cycles_depend_on_position_not_on_data(tiny: QuantModel) -> None:
    image = assemble(tiny, 16)
    timing = MemoryTiming.ideal()
    one = run_chip(image, [1, 2, 3, 4], timing=timing)
    two = run_chip(image, [400, 0, 77, 495], timing=timing)
    late = run_chip(image, [3], timing=timing, start_position=3)
    # Only the embedding address is computed serially from the token id.
    body = [[t.cycles - int(t.by_label["embed"][0]) for t in r.tokens] for r in (one, two)]
    assert body[0] == body[1]
    assert late.tokens[0].cycles - int(late.tokens[0].by_label["embed"][0]) == body[0][3]


@pytest.mark.toolchain("verilator")
def test_a_single_wrong_weight_bit_is_noticed(tiny: QuantModel) -> None:
    image = assemble(tiny, 16)
    weights = image.weights.copy()
    weights[len(weights) // 2, 3] ^= 1
    run = run_chip(dataclasses.replace(image, weights=weights), [9, 41, 77])
    assert not np.array_equal(run.logits, golden_logits(tiny, [9, 41, 77]))


@pytest.mark.toolchain("verilator")
def test_limits(tiny: QuantModel) -> None:
    image = assemble(tiny, 16)
    with pytest.raises(ValueError, match="must fit"):
        run_chip(image, [1] * 60, 10)
    with pytest.raises(ValueError, match="must fit"):
        run_chip(image, [])
    assert build_simulator(image.config).exists()


@pytest.mark.toolchain("sby", "yosys")
def test_formal_proofs() -> None:
    rows = prove()
    assert len(rows) == 6
    assert all(row["verdict"] == row["expected"] for row in rows)
