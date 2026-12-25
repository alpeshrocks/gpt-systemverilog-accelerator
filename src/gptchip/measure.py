"""Bit-exactness and cycle counts, both taken from the Verilator model."""

from typing import Any

import numpy as np

from gptchip import golden
from gptchip.assemble import assemble
from gptchip.intmath import IntArray
from gptchip.quantize import QuantModel
from gptchip.shapes import ModelShape
from gptchip.simulate import MemoryTiming, TokenStats, run_chip


def check_exact(
    model: QuantModel,
    sequences: IntArray,
    lanes: int,
    timing: MemoryTiming | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Run whole sequences on the chip and compare every logit with the golden model."""
    image = assemble(model, lanes)
    expected = golden.forward(model, sequences)
    different, largest, cycles = 0, 0, 0
    for row, want in zip(sequences, expected, strict=True):
        result = run_chip(image, row.tolist(), timing=timing, seed=seed)
        gap = np.abs(result.logits - want)
        different += int(np.count_nonzero(gap))
        largest = max(largest, int(gap.max()))
        cycles += sum(t.cycles for t in result.tokens)
    return {
        "lanes": lanes,
        "sequences": len(sequences),
        "tokens": int(sequences.size),
        "logits_compared": int(expected.size),
        "logits_different": different,
        "largest_difference": largest,
        "simulated_cycles": cycles,
        "random_power_up_seed": seed,
    }


def _describe(stats: TokenStats, shape: ModelShape, lanes: int) -> dict[str, Any]:
    useful = shape.macs_per_token(stats.position + 1)
    steps = {name: int(v[0]) for name, v in stats.by_label.items()}
    steps["control"] = stats.cycles - sum(steps.values())
    return {
        "position": stats.position,
        "cycles": stats.cycles,
        "useful_macs": useful,
        "utilisation": useful / (lanes * stats.cycles),
        "array_busy": sum(int(v[1]) for v in stats.by_label.values()) / stats.cycles,
        "waiting_for_memory": sum(int(v[2]) for v in stats.by_label.values()),
        "waiting_for_drain": sum(int(v[3]) for v in stats.by_label.values()),
        "steps": steps,
    }


def count_cycles(
    model: QuantModel,
    lanes: int,
    positions: list[int],
    timing: MemoryTiming,
    prefetch: bool = True,
) -> list[dict[str, Any]]:
    """Cycles of one token at each position. Counts depend on position, never on data."""
    image = assemble(model, lanes)
    out = []
    for position in positions:
        run = run_chip(image, [1], timing=timing, prefetch=prefetch, start_position=position)
        out.append(_describe(run.tokens[0], model.shape, lanes))
    return out


BYTES_PER_CYCLE = 16


def memories(lanes: int) -> dict[str, MemoryTiming]:
    """Three weight memories: perfect, one word per cycle, and a fixed 16 bytes per cycle."""
    gap = max(lanes // BYTES_PER_CYCLE, 1) - 1
    return {
        "ideal": MemoryTiming.ideal(),
        "DRAM-like, N bytes per cycle": MemoryTiming(),
        "DRAM-like, 16 bytes per cycle": MemoryTiming(gap=gap),
    }


def sweep_width(model: QuantModel, widths: list[int], positions: list[int]) -> list[dict[str, Any]]:
    rows = []
    for lanes in widths:
        for name, timing in memories(lanes).items():
            for row in count_cycles(model, lanes, positions, timing):
                rows.append({"lanes": lanes, "memory": name, **row})
    return rows


def sweep_latency(
    model: QuantModel, lanes: int, latencies: list[int], position: int
) -> list[dict[str, Any]]:
    """How much of the memory latency the prefetcher hides."""
    rows = []
    for latency in latencies:
        timing = MemoryTiming(latency=latency, refresh_interval=0, refresh_length=0)
        for prefetch in (True, False):
            row = count_cycles(model, lanes, [position], timing, prefetch)[0]
            rows.append(
                {"lanes": lanes, "latency": latency, "prefetch": prefetch, "cycles": row["cycles"]}
            )
    return rows
