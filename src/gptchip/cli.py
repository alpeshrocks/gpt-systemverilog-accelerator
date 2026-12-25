"""Command line: export weights, talk to the simulated chip, and produce every result."""

import argparse
import json
import os
import platform
import sys
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from gptchip import golden, measure, report
from gptchip.assemble import HardwareConfig, assemble
from gptchip.baseline import time_decoder
from gptchip.blocks import four_state_run, golden_logits
from gptchip.chart import memory_limit
from gptchip.checkpoint import FloatArray, read_checkpoint
from gptchip.evaluate import compare
from gptchip.intmath import IntArray
from gptchip.luts import write_tables
from gptchip.mutate import MUTANTS, compare_whole_chip, stress_model, try_mutant
from gptchip.quantize import QuantModel, calibrate, load_model, quantize, save_model
from gptchip.shapes import ModelShape, NumberFormat
from gptchip.simulate import ROOT, MemoryTiming, build_simulator, run_chip
from gptchip.synth import build_netlist_simulator, ice40, prove, series7
from gptchip.textdata import read_stories, token_stream, windows
from gptchip.tokenizer import BPETokenizer

RESULTS = ROOT / "results"
SIBLING = ROOT.parent / "gpt-from-scratch-toolcalling"
TINY = ROOT / "weights" / "tiny.npz"
LARGE = ROOT / "build" / "gpt3m4.npz"

# TinyStories validation stories: the first 60 were used while choosing bit widths and
# scales, the rest only for the reported numbers.
DEVELOPMENT_STORIES = 60


def _save(name: str, value: dict[str, Any]) -> None:
    RESULTS.mkdir(exist_ok=True)
    conditions = {"machine": platform.machine(), "load_average": round(os.getloadavg()[0], 1)}
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps({"conditions": conditions, **value}, indent=1) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")


class Source:
    """One of the two models with its checkpoint, tokenizer and text."""

    def __init__(self, name: str) -> None:
        self.name = name
        runs = SIBLING / "runs"
        if name == "tiny":
            self.checkpoint = runs / "tiny" / "model.pt"
            self.tokenizer = BPETokenizer.load(ROOT / "weights" / "tiny_tokenizer.json")
            stories = read_stories(ROOT / "data" / "tiny_corpus.txt")
            # The sibling trained on all but the last two stories.
            self.calibration, self.held_out = stories[:-2], stories[-2:]
        else:
            self.checkpoint = runs / "pretrain" / "model.pt"
            self.tokenizer = BPETokenizer.load(runs / "tokenizer.json")
            cache = SIBLING / "data" / "cache"
            self.calibration = read_stories(cache / "train.txt")[:200]
            self.held_out = read_stories(cache / "val.txt")[DEVELOPMENT_STORIES:]

    def load(self) -> tuple[ModelShape, dict[str, FloatArray], dict[str, float]]:
        shape, weights = read_checkpoint(self.checkpoint)
        ids, _ = windows(token_stream(self.tokenizer, self.calibration), shape.block, 32)
        return shape, weights, calibrate(shape, weights, ids)

    def test_windows(self, block: int, limit: int | None) -> tuple[IntArray, IntArray]:
        return windows(token_stream(self.tokenizer, self.held_out), block, limit)


def _model(name: str) -> QuantModel:
    path = TINY if name == "tiny" else LARGE
    if not path.exists():
        sys.exit(f"{path} is missing; run `make export-large` next to the sibling repository")
    return load_model(path)


def export(args: argparse.Namespace) -> None:
    source = Source(args.model)
    shape, weights, ranges = source.load()
    model = quantize(shape, weights, ranges, NumberFormat())
    path = TINY if args.model == "tiny" else LARGE
    save_model(model, path)
    print(f"{model.shape.parameters():,} parameters, {model.weight_bytes():,} bytes -> {path}")


def tables(_: argparse.Namespace) -> None:
    write_tables(ROOT / "rtl" / "luts", NumberFormat())


def demo(args: argparse.Namespace) -> None:
    model = _model(args.model)
    tokenizer = Source(args.model).tokenizer
    image = assemble(model, args.lanes)
    prompt = tokenizer.encode(args.prompt)
    print(f"Model   {model.shape.parameters():,} parameters, 8-bit weights, 12-bit activations")
    print(f"Chip    {args.lanes} multiplier lanes, {len(image.program)} instructions per token")
    print("Building the Verilator model of the chip (seconds; reused next time) ...", flush=True)
    build_simulator(image.config)
    run = run_chip(image, prompt, args.tokens)
    software = list(golden.generate(model, prompt, args.tokens))
    expected = golden.forward(model, np.array([[*prompt, *software[:-1]]], dtype=np.int64))[0]
    print(f"\nPrompt  {args.prompt!r}\n")
    print(f"Simulated chip   {tokenizer.decode([*prompt, *run.generated])}")
    print(f"Golden model     {tokenizer.decode([*prompt, *software])}\n")
    different = int(np.count_nonzero(run.logits != expected))
    cycles = [t.cycles for t in run.tokens]
    print(f"Logits compared  {expected.size:,}, different: {different}")
    print(f"Cycles per token {min(cycles):,} to {max(cycles):,}")
    if different or run.generated != software:
        sys.exit("the chip and the golden model disagree")


def quality(args: argparse.Namespace) -> None:
    out = {}
    for name, limit in (("tiny", None), ("large", args.windows)):
        source = Source(name)
        shape, weights, ranges = source.load()
        inputs, targets = source.test_windows(shape.block, limit)
        out[name] = {
            "parameters": shape.parameters(),
            "text": "last two stories of the sibling's own corpus"
            if name == "tiny"
            else f"TinyStories validation slice, stories {DEVELOPMENT_STORIES} onwards",
            **compare(shape, weights, ranges, inputs, targets, [8, 10, 12, 14, 16]),
        }
    _save("quality", out)


def exact(args: argparse.Namespace) -> None:
    model = _model(args.model)
    ids, _ = Source(args.model).test_windows(model.shape.block, args.windows)
    rows = []
    for lanes in args.lanes:
        seeds = [None, 1, 2] if args.model == "tiny" else [None]
        rows += [measure.check_exact(model, ids, lanes, seed=seed) for seed in seeds]
        print(rows[-1], flush=True)
    _save(f"exact_{args.model}", {"parameters": model.shape.parameters(), "runs": rows})


def cycles(args: argparse.Namespace) -> None:
    out: dict[str, Any] = {"assumed_memory": asdict(MemoryTiming())}
    for name, widths in (("tiny", [4, 8, 16, 32, 64]), ("large", [8, 16, 32, 64])):
        model = _model(name)
        block = model.shape.block
        out[name] = {
            "parameters": model.shape.parameters(),
            "width": measure.sweep_width(model, widths, [0, block // 2 - 1, block - 1]),
            "latency": measure.sweep_latency(model, 16, [1, 20, 40, 80, 160, 320], block // 2 - 1),
        }
    _save("cycles", out)


def cpu(args: argparse.Namespace) -> None:
    out = {}
    for name in ("tiny", "large"):
        shape, weights = read_checkpoint(Source(name).checkpoint)
        out[name] = time_decoder(shape, weights)
    _save("cpu_baseline_repeat" if args.repeat else "cpu_baseline", out)


def resources(_: argparse.Namespace) -> None:
    tiny, large = _model("tiny").shape, _model("large").shape
    rows = [series7(HardwareConfig.for_model(tiny, lanes)) for lanes in (4, 8, 16, 32, 64)]
    widths = [series7(HardwareConfig.for_model(tiny, 16), bits) for bits in (8, 16)]
    big = [series7(HardwareConfig.for_model(large, lanes)) for lanes in (16, 64)]
    _save(
        "resources", {"tiny_model_core": rows, "activation_bits": widths, "large_model_core": big}
    )


def place(args: argparse.Namespace) -> None:
    config = HardwareConfig.for_model(_model("tiny").shape, 4)
    _save("place_and_route", ice40(config, range(1, args.seeds + 1)))


def crosscheck(_: argparse.Namespace) -> None:
    model = _model("tiny")
    tokens = Source("tiny").test_windows(model.shape.block, 1)[0][0].tolist()
    rows = []
    with TemporaryDirectory(prefix="gptchip-") as scratch:
        binary = Path(scratch) / "chip"
        cells = build_netlist_simulator(HardwareConfig.for_model(model.shape, 4), binary)
        for name, weights in (("real weights", model), ("stress weights", stress_model(model))):
            problem = compare_whole_chip(weights, tokens, 4, binary)
            compared = len(tokens) * model.shape.vocab
            what = f"netlist of iCE40 cells in Verilator, {name}"
            rows.append(
                {"what": what, "lanes": 4, "tokens": len(tokens), "logits": compared}
                | {"problem": problem}
            )
    logits = four_state_run(model, tokens)
    different = int(np.count_nonzero(logits != golden_logits(model, tokens)))
    rows.append(
        {"what": "source in Icarus Verilog with unknown bits, real weights", "lanes": 16}
        | {"tokens": len(tokens), "logits": int(logits.size)}
        | {"problem": f"{different} logits differ" if different else ""}
    )
    _save("crosscheck", {"cells": cells, "runs": rows})


def formal(_: argparse.Namespace) -> None:
    _save("formal", {"tasks": prove()})


def mutants(_: argparse.Namespace) -> None:
    model = _model("tiny")
    tokens = Source("tiny").test_windows(model.shape.block, 1)[0][0][:40].tolist()
    for healthy in (model, stress_model(model)):
        if compare_whole_chip(healthy, tokens, 16):
            sys.exit("the unmodified design already fails")
    rows = []
    for mutant in MUTANTS:
        rows.append(try_mutant(model, mutant, tokens, 16))
        print(rows[-1], flush=True)
    _save("mutants", {"tokens": len(tokens), "mutants": rows})


def write_report(_: argparse.Namespace) -> None:
    (RESULTS / "RESULTS.md").write_text(report.render(RESULTS))
    data = json.loads((RESULTS / "cycles.json").read_text())
    (ROOT / "docs" / "memory-limit.svg").write_text(memory_limit(data))
    readme = ROOT / "README.md"
    readme.write_text(report.fill(readme.read_text(), report.sections(RESULTS)))
    print("wrote results/RESULTS.md and the tables in README.md")


def main() -> None:
    parser = argparse.ArgumentParser(prog="gptchip", description=__doc__)
    commands = parser.add_subparsers(required=True)

    def add(name: str, run: Callable[[argparse.Namespace], None]) -> argparse.ArgumentParser:
        sub = commands.add_parser(name)
        sub.set_defaults(run=run)
        return sub

    def pick_model(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--model", choices=["tiny", "large"], default="tiny")

    pick_model(add("export", export))
    add("tables", tables)
    sub = add("demo", demo)
    pick_model(sub)
    sub.add_argument("--lanes", type=int, default=16)
    sub.add_argument("--prompt", default="The little robot")
    sub.add_argument("--tokens", type=int, default=40)
    add("quality", quality).add_argument("--windows", type=int, default=128)
    sub = add("exact", exact)
    pick_model(sub)
    sub.add_argument("--lanes", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    sub.add_argument("--windows", type=int, default=None)
    add("cycles", cycles)
    add("cpu", cpu).add_argument("--repeat", action="store_true")
    add("resources", resources)
    add("place", place).add_argument("--seeds", type=int, default=5)
    add("crosscheck", crosscheck)
    add("formal", formal)
    add("mutants", mutants)
    add("report", write_report)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
