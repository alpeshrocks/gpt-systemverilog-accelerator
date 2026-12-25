"""Turn the raw JSON files in `results/` into the tables people read."""

import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

Json = dict[str, Any]


def table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def percent(value: float, digits: int = 1) -> str:
    return f"{100 * value:.{digits}f}%"


BOTH = ("large", "tiny")


def quality(data: Json, names: Sequence[str] = BOTH) -> str:
    parts = []
    for name in names:
        part = data[name]
        rows = []
        for row in part["rows"]:
            low, high = row["loss_increase_95"]
            first, last = row["agreement_95"]
            increase, same = f"{row['loss_increase']:+.4f}", percent(row["agreement"], 2)
            if part["windows"] >= 10:
                increase += f" ({low:+.4f} to {high:+.4f})"
                same += f" ({100 * first:.2f} to {100 * last:.2f})"
            if row["variant"] == "float":
                increase = same = "-"
            rows.append([row["variant"], f"{row['loss']:.4f}", increase, same])
        note = "" if part["windows"] >= 10 else " Too few windows for intervals."
        parts.append(
            f"**{part['parameters']:,} parameters**, {part['positions']:,} tokens in "
            f"{part['windows']} windows; {part['text']}.{note}\n\n"
            + table(["Numbers", "Loss", "Loss increase (95%)", "Same next token (95%)"], rows)
        )
    return "\n\n".join(parts)


def exactness(small: Json, large: Json) -> str:
    rows = []
    for part in (small, large):
        by_lanes: dict[int, Json] = {}
        for run in part["runs"]:
            total = by_lanes.setdefault(
                run["lanes"], {"tokens": 0, "compared": 0, "different": 0, "cycles": 0, "runs": 0}
            )
            total["tokens"] += run["tokens"]
            total["compared"] += run["logits_compared"]
            total["different"] += run["logits_different"]
            total["cycles"] += run["simulated_cycles"]
            total["runs"] += 1
        for lanes, total in by_lanes.items():
            rows.append(
                [
                    f"{part['parameters']:,}",
                    lanes,
                    f"{total['tokens']:,}",
                    f"{total['compared']:,}",
                    total["different"],
                    f"{total['cycles']:,}",
                ]
            )
    return table(
        ["Parameters", "Lanes", "Tokens", "Logits compared", "Different", "Simulated cycles"], rows
    )


def widths(data: Json, names: Sequence[str] = BOTH) -> str:
    parts = []
    for name in names:
        part = data[name]
        middle = sorted({r["position"] for r in part["width"]})[1]
        chosen = [r for r in part["width"] if r["position"] == middle]
        memories = list(dict.fromkeys(r["memory"] for r in chosen))
        rows = []
        for lanes in sorted({r["lanes"] for r in chosen}):
            cells: list[object] = [lanes]
            for memory in memories:
                row = next(r for r in chosen if (r["lanes"], r["memory"]) == (lanes, memory))
                cells.append(f"{row['cycles']:,} ({percent(row['utilisation'], 0)})")
            rows.append(cells)
        parts.append(
            f"**{part['parameters']:,} parameters**, token {middle + 1} of the context: "
            "cycles, and the share of multiplier slots that did useful work.\n\n"
            + table(["Lanes", *memories], rows)
        )
    return "\n\n".join(parts)


STEPS = (
    "qkv",
    "score",
    "weighted sum",
    "attention out",
    "mlp in",
    "mlp out",
    "logits",
    "norm",
    "embed",
    "control",
)


def split(data: Json) -> str:
    columns = []
    for name, lanes in (("large", 16), ("large", 64), ("tiny", 16)):
        runs = [
            r
            for r in data[name]["width"]
            if r["lanes"] == lanes and r["memory"] == "DRAM-like, N bytes per cycle"
        ]
        columns.append((name, lanes, max(runs, key=lambda r: r["position"])))
    header = ["Step", *(f"{n}, {w} lanes" for n, w, _ in columns)]
    rows = [
        [s, *(f"{r['steps'][s]:,} ({percent(r['steps'][s] / r['cycles'])})" for *_, r in columns)]
        for s in STEPS
    ]
    rows.append(["**total**", *(f"**{r['cycles']:,}**" for *_, r in columns)])
    return table(header, rows)


def latency(data: Json) -> str:
    rows = []
    for value in sorted({r["latency"] for r in data["large"]["latency"]}):
        row: list[object] = [value]
        for name in BOTH:
            ahead, waits = (
                next(
                    r["cycles"]
                    for r in data[name]["latency"]
                    if (r["latency"], r["prefetch"]) == (value, flag)
                )
                for flag in (True, False)
            )
            row += [f"{ahead:,}", f"{waits:,} ({percent(waits / ahead - 1):s} more)"]
        rows.append(row)
    header = ["Latency", "Large, prefetch", "Large, without", "Tiny, prefetch", "Tiny, without"]
    return table(header, rows)


def resources(data: Json) -> str:
    rows = []
    groups = [("tiny", data["tiny_model_core"]), ("tiny", data["activation_bits"])]
    for name, group in [*groups, ("large", data["large_model_core"])]:
        for r in group:
            rows.append(
                [
                    f"{name}, {r['lanes']} lanes, {r['activation_bits']}-bit activations",
                    f"{r['luts']:,}",
                    f"{r['registers']:,}",
                    r["dsp48"],
                    r["ramb18"],
                ]
            )
    note = "The 16-bit row keeps 32-bit sums, which would be too narrow for a real 16-bit core."
    return table(["Core", "LUTs", "Registers", "DSP48E1", "RAMB18"], rows) + f"\n\n{note}"


def placement(data: Json) -> str:
    used, free = data["used"], data["available"]
    rows = [[k.replace("_", " "), used[k], free[k]] for k in used]
    return (
        table([f"{data['device']}, {data['lanes']} lanes", "Used", "Available"], rows)
        + f"\n\nnextpnr clock estimate over {len(data['runs'])} seeds: "
        f"{data['mhz_lowest']:.1f} to {data['mhz_highest']:.1f} MHz, "
        f"median {data['mhz_median']:.1f} MHz."
    )


def crosscheck(data: Json) -> str:
    rows = [
        [r["what"], r["lanes"], r["tokens"], f"{r['logits']:,}", r["problem"] or "none"]
        for r in data["runs"]
    ]
    return table(["What ran", "Lanes", "Tokens", "Logits compared", "Differences"], rows)


def formal(data: Json) -> str:
    rows = [[t["claim"], t["verdict"], t["expected"], t["method"]] for t in data["tasks"]]
    return table(["Claim", "Verdict", "Expected", "Method"], rows)


def mutants(data: Json) -> str:
    def word(value: bool | None) -> str:
        return "no block test" if value is None else "caught" if value else "**missed**"

    keys = ("block_test", "whole_chip", "stress")
    rows = [[m["mutant"], *(word(m[key]) for key in keys)] for m in data["mutants"]]
    header = ["Fault put in on purpose", "Block test", "Chip, real weights", "Chip, stress weights"]
    return table(header, rows)


def laptop(data: Json, repeat: Json) -> str:
    """What was measured on real hardware: the CPU, twice, under different load."""
    rows = []
    for name in BOTH:
        for run, source in (("used below", data), ("repeat on a busy machine", repeat)):
            speed = source[name]["tokens_per_second"]
            load = source[name]["load_average"]
            rows.append([name, run, f"{speed:,.0f}", f"{load:.1f}"])
    return table(["Model", "Run", "Tokens per second, measured", "Load average"], rows)


def middle_cycles(cycles: Json, name: str, lanes: int) -> int:
    """Simulated cycles of a token in the middle of the context, DRAM-like memory."""
    runs = [
        int(r["cycles"])
        for r in cycles[name]["width"]
        if r["lanes"] == lanes and r["memory"] == "DRAM-like, N bytes per cycle"
    ]
    return sorted(runs)[1]


def speed(data: Json, cycles: Json, placed: Json) -> str:
    """Arithmetic on simulated cycles; nothing in this table was timed on a chip."""
    rows = []
    for name, lanes in (("tiny", 4), ("tiny", 16), ("large", 16), ("large", 64)):
        count = middle_cycles(cycles, name, lanes)
        cpu = data[name]["tokens_per_second"]
        at_clock = "no clock estimate"
        if (name, lanes) == ("tiny", placed["lanes"]):
            chip = placed["mhz_median"] * 1e6 / count
            at_clock = f"{chip:,.0f} tokens/s, {cpu / chip:.0f} times slower than the laptop"
        clock = f"{cpu * count / 1e6:,.0f} MHz"
        rows.append([f"{name}, {lanes} lanes", f"{count:,}", clock, at_clock])
    clock = f"At nextpnr's {placed['mhz_median']:.1f} MHz"
    return table(["Core", "Cycles per token, simulated", "Clock to match laptop", clock], rows)


def sections(folder: Path) -> dict[str, str]:
    """Every table by name; the README embeds some of them."""

    def load(name: str) -> Json:
        out: Json = json.loads((folder / f"{name}.json").read_text())
        return out

    build: dict[str, Callable[[], str]] = {
        "exactness": lambda: exactness(load("exact_tiny"), load("exact_large")),
        "quality": lambda: quality(load("quality")),
        "widths": lambda: widths(load("cycles")),
        "split": lambda: split(load("cycles")),
        "latency": lambda: latency(load("cycles")),
        "laptop": lambda: laptop(load("cpu_baseline"), load("cpu_baseline_repeat")),
        "speed": lambda: speed(load("cpu_baseline"), load("cycles"), load("place_and_route")),
        "resources": lambda: resources(load("resources")),
        "placement": lambda: placement(load("place_and_route")),
        "crosscheck": lambda: crosscheck(load("crosscheck")),
        "formal": lambda: formal(load("formal")),
        "mutants": lambda: mutants(load("mutants")),
        "quality_large": lambda: quality(load("quality"), ["large"]),
        "widths_large": lambda: widths(load("cycles"), ["large"]),
    }
    return {name: make() for name, make in build.items()}


TITLES = {
    "exactness": "Simulated: chip against golden model, every logit",
    "crosscheck": "Simulated: the same model after synthesis, and in a second simulator",
    "mutants": "Simulated: do the tests notice faults?",
    "formal": "Proved: SymbiYosys",
    "quality": "Computed in Python: what integer arithmetic costs against the float model",
    "widths": "Simulated: cycles per token by array width and memory",
    "split": "Simulated: where the cycles go (last token of a full context, DRAM-like memory)",
    "latency": "Simulated: what the prefetcher hides (16 lanes, half-full context, no refresh)",
    "laptop": "Measured on real hardware: the same model on the laptop CPU",
    "speed": "Calculated, never timed on a chip: speed against the laptop",
    "resources": "Estimated by Yosys: Xilinx 7-series cells, weight memory not included",
    "placement": "Estimated by nextpnr: a small FPGA, tiny model, no physical device used",
}

INTRO = """# Results

Generated by `gptchip report` from the JSON files in this folder.

**Nothing here ran on a physical FPGA or chip.** Each heading says where its numbers come from.
Only the laptop CPU table is a speed measurement of real hardware. Cycle counts come from a
simulator, and sizes and clock figures are estimates by synthesis tools. There is no power figure,
because nothing here estimated one.
"""


def render(folder: Path) -> str:
    text = INTRO
    bodies = sections(folder)
    for name, title in TITLES.items():
        text += f"\n## {title}\n\n{bodies[name]}\n"
    return text


def fill(readme: str, bodies: dict[str, str]) -> str:
    """Replace the tables between `<!-- results:name -->` and `<!-- end -->` in a README."""

    def body(match: re.Match[str]) -> str:
        return f"{match.group(1)}\n{bodies[match.group(2)]}\n{match.group(3)}"

    return re.sub(r"(<!-- results:(\w+) -->).*?(<!-- end -->)", body, readme, flags=re.S)
