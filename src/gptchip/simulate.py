"""Build the Verilator model of the chip and run tokens through it."""

import shutil
import subprocess
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from fcntl import LOCK_EX, flock
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from gptchip.assemble import HardwareConfig, Image, merge_labels
from gptchip.intmath import IntArray

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
RTL = (
    "gc_pkg",
    "rom_sync",
    "ram_1r1w",
    "kv_mem",
    "mac_lane",
    "mac_array",
    "round_saturate",
    "requant",
)
RTL_FILES = tuple(
    f"rtl/{name}.sv"
    for name in (
        *RTL,
        "gelu_unit",
        "rope_unit",
        "softmax_unit",
        "rms_unit",
        "stream_fifo",
        "weight_fetch",
        "sequencer",
        "feeder",
        "gpt_core",
    )
)
SIM_FILES = ("sim/wmem_model.sv", "sim/chip_sim.sv", "sim/main.cpp")


class SimulationError(RuntimeError):
    """The simulator could not be built or stopped with an error."""


@dataclass(frozen=True)
class MemoryTiming:
    """Behaviour of the simulated weight memory, in core cycles.

    The defaults are an assumption, not a measurement of a board: they resemble DRAM
    behind a controller with a 100 MHz user clock (about 40 cycles to the first word,
    and a pause of 30 cycles every 780 for refresh).
    """

    latency: int = 40
    gap: int = 0
    refresh_interval: int = 780
    refresh_length: int = 30

    @classmethod
    def ideal(cls) -> "MemoryTiming":
        return cls(latency=1, gap=0, refresh_interval=0, refresh_length=0)


@dataclass(frozen=True)
class TokenStats:
    """Cycles of one token; `by_label` maps a step to
    `[cycles, array busy, memory stall, drain stall]`."""

    position: int
    token: int
    cycles: int
    by_label: dict[str, IntArray]


@dataclass(frozen=True)
class RunResult:
    generated: list[int]
    logits: IntArray  # one row per token whose logits were requested
    tokens: list[TokenStats] = field(default_factory=list)


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        flock(handle, LOCK_EX)
        yield


def _run(command: Sequence[str], directory: Path = ROOT) -> str:
    done = subprocess.run(command, cwd=directory, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise SimulationError(f"{command[0]} failed:\n{done.stdout[-3000:]}{done.stderr[-3000:]}")
    return done.stdout


def build_simulator(config: HardwareConfig, randomise: bool = False) -> Path:
    """Compile the core for one configuration; an up-to-date binary is reused.

    `randomise` starts every register and memory with random bits, to catch results that
    depend on power-up state.
    """
    if shutil.which("verilator") is None:
        raise SimulationError("Verilator is not installed")
    parameters = {**config.parameters(), "WMEM_DEPTH": config.weight_depth}
    name = "sim_" + "_".join(str(v) for v in parameters.values()) + ("_random" if randomise else "")
    directory = BUILD / name
    binary = directory / "chip"
    sources = [ROOT / f for f in (*RTL_FILES, *SIM_FILES)]
    with _locked(BUILD / f"{name}.lock"):
        if binary.exists() and all(binary.stat().st_mtime > s.stat().st_mtime for s in sources):
            return binary
        directory.mkdir(parents=True, exist_ok=True)
        compile_simulator(config, ROOT / "rtl", binary, randomise)
    return binary


def compile_simulator(
    config: HardwareConfig,
    rtl: Path,
    binary: Path,
    randomise: bool = False,
    warnings_are_errors: bool = True,
) -> None:
    """Run Verilator on the sources in `rtl` and leave the program at `binary`.

    Verilator's makefile refuses any path with a space, and this repository may well sit in
    one, so the build runs in a scratch directory and only the binary comes back.
    """
    parameters = {**config.parameters(), "WMEM_DEPTH": config.weight_depth}
    with TemporaryDirectory(prefix="gptchip-") as scratch:
        (Path(scratch) / "rtl").symlink_to(rtl)
        (Path(scratch) / "sim").symlink_to(ROOT / "sim")
        command = [
            "verilator",
            *("--cc", "--exe", "--build", "-j", "2", "-O3", "-Wall", "--no-timing"),
            *("--x-initial", "unique" if randomise else "fast"),
            *("--x-assign", "unique" if randomise else "fast"),
            *("-CFLAGS", f"-O2 -std=c++17 -DLANES={config.lanes}"),
            *("--top-module", "chip_sim", "--Mdir", "obj", "-o", "chip"),
            *(f"-G{key}={value}" for key, value in parameters.items()),
            *([] if warnings_are_errors else ["-Wno-fatal"]),
            "sim/lint.vlt",
            *RTL_FILES,
            *(f"../{f}" if f.endswith(".cpp") else f for f in SIM_FILES),
        ]
        _run(command, Path(scratch))
        shutil.copy2(Path(scratch) / "obj" / "chip", binary)


def run_chip(
    image: Image,
    prompt: Sequence[int],
    generate: int = 0,
    timing: MemoryTiming | None = None,
    prefetch: bool = True,
    all_logits: bool = True,
    seed: int | None = None,
    start_position: int = 0,
    binary: Path | None = None,
) -> RunResult:
    """Feed `prompt`, then let the chip continue greedily for `generate` tokens.

    `start_position` is for timing only: the logits are then meaningless, because the
    earlier keys and values were never written.
    """
    timing = timing or MemoryTiming()
    if not prompt or start_position + len(prompt) + generate > image.config.context + 1:
        raise ValueError("the prompt and the new tokens must fit the key-value memory")
    binary = binary or build_simulator(image.config, randomise=seed is not None)
    with TemporaryDirectory() as scratch:
        folder = Path(scratch)
        (folder / "weights.bin").write_bytes(image.weights.tobytes())
        (folder / "program.bin").write_bytes(image.program_bytes())
        options = {
            "--weights": folder / "weights.bin",
            "--program": folder / "program.bin",
            "--logits": folder / "logits.bin",
            "--stats": folder / "stats.txt",
            "--epsilon": image.epsilon,
            "--prompt": ",".join(str(t) for t in prompt),
            "--generate": generate,
            "--latency": timing.latency,
            "--gap": timing.gap,
            "--refresh-interval": timing.refresh_interval,
            "--refresh-length": timing.refresh_length,
            "--prefetch": int(prefetch),
            "--all-logits": int(all_logits),
            "--start-position": start_position,
        }
        command = [str(binary), *(str(part) for pair in options.items() for part in pair)]
        if seed is not None:
            command += ["+verilator+rand+reset+2", f"+verilator+seed+{seed}"]
        output = _run(command)
        raw = np.fromfile(folder / "logits.bin", dtype="<i2").astype(np.int64)
        stats = (folder / "stats.txt").read_text().splitlines()
    return RunResult(
        generated=[int(line) for line in output.split()],
        logits=raw.reshape(-1, image.vocab),
        tokens=[_parse_stats(line, image) for line in stats],
    )


def _parse_stats(line: str, image: Image) -> TokenStats:
    position, token, cycles, *steps = line.split()
    counters: dict[int, IntArray] = {}
    for step in steps:
        pc, *values = (int(v) for v in step.split(":"))
        counters[pc] = np.array(values, dtype=np.int64)
    return TokenStats(int(position), int(token), int(cycles), merge_labels(image.labels, counters))
