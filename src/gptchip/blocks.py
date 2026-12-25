"""Block tests: each unit runs alone in Icarus Verilog against the integer functions.

Icarus is a second, independent simulator with four-state logic, so these tests also
notice registers that are read before they were ever written. Every check returns a list
of problems; an empty list means the block is right on all its vectors.
"""

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from gptchip import golden
from gptchip.assemble import assemble
from gptchip.intmath import (
    IntArray,
    exp2_negative,
    gelu,
    inverse_sqrt,
    reciprocal,
    requantise,
    rope_frequencies,
    rotate,
)
from gptchip.quantize import QuantModel
from gptchip.simulate import ROOT, RTL_FILES, SimulationError

BITS = 12
SEED = 20261224


def _icarus(bench: str, rtl: Path, folder: Path, arguments: list[str]) -> str:
    if shutil.which("iverilog") is None:
        raise SimulationError("Icarus Verilog is not installed")
    program = folder / "bench.vvp"
    sources = [str(rtl / Path(name).name) for name in RTL_FILES]
    models = [str(ROOT / "sim" / name) for name in ("wmem_model.sv", "chip_sim.sv")]
    build = ["iverilog", "-g2012", "-o", str(program), "-s", bench]
    build += [*sources, *models, str(ROOT / f"sim/tb/{bench}.sv")]
    for command in (build, ["vvp", "-n", str(program), *arguments]):
        done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
        if done.returncode != 0 or "FATAL" in done.stdout + done.stderr:
            raise SimulationError(f"{bench}: {(done.stdout + done.stderr)[-2000:]}")
    return done.stdout


def _vectors(bench: str, rtl: Path, stimulus: str) -> list[list[int]]:
    with TemporaryDirectory(prefix="gptchip-") as scratch:
        folder = Path(scratch)
        (folder / "in.txt").write_text(stimulus)
        _icarus(bench, rtl, folder, [f"+in={folder}/in.txt", f"+out={folder}/out.txt"])
        text = (folder / "out.txt").read_text()
    if "x" in text or "z" in text:
        raise SimulationError(f"{bench} produced unknown bits")
    return [[int(v) for v in line.split()] for line in text.splitlines()]


def _lines(rows: list[list[int]]) -> str:
    return "\n".join(" ".join(str(v) for v in row) for row in rows) + "\n"


def _differences(block: str, got: list[list[int]], want: list[list[int]]) -> list[str]:
    if len(got) != len(want):
        return [f"{block}: {len(got)} results for {len(want)} vectors"]
    pairs = enumerate(zip(got, want, strict=True))
    wrong = [f"{block} vector {i}: {g[:4]} instead of {w[:4]}" for i, (g, w) in pairs if g != w]
    return wrong


def check_requant(rtl: Path) -> list[str]:
    rng = np.random.default_rng(SEED)
    count = 4000
    acc = rng.integers(-(2**31), 2**31, count) >> rng.integers(0, 31, count)
    mult = rng.integers(1 << 15, 1 << 16, count)
    # Shifts near the size of the product give results inside the output range.
    size = np.log2(np.abs(acc * mult) + 1).astype(int)
    shift = np.clip(size - rng.integers(4, 18, count), 0, 48)
    sat = rng.integers(0, 3, count)
    corners = [[a, m, s, w] for a in (-(2**31), -1, 0, 1, 2**31 - 1) for m in (0, 32768, 65535)
               for s in (0, 1, 15, 31, 48) for w in (0, 1, 2)]  # fmt: skip
    rows = corners + np.stack([acc, mult, shift, sat], axis=1).tolist()
    width = {0: 8, 1: BITS, 2: 16}
    want = [[int(requantise(np.array(a), m, s, width[w]))] for a, m, s, w in rows]
    return _differences("requant", _vectors("tb_requant", rtl, _lines(rows)), want)


def check_gelu(rtl: Path) -> list[str]:
    values = np.arange(-(2**15), 2**15, 7)
    corners = np.array([-(2**15), -8193, -8192, -8191, -1, 0, 1, 8191, 8192, 8193, 2**15 - 1])
    rows, want = [], []
    for shift in (0, 1, 3, 5):
        x = np.concatenate([corners, values])
        rows += [[int(v), shift] for v in x]
        want += [[int(v)] for v in gelu(x, shift, BITS)]
    return _differences("gelu", _vectors("tb_gelu", rtl, _lines(rows)), want)


def check_rope(rtl: Path) -> list[str]:
    rng = np.random.default_rng(SEED)
    frequencies = rope_frequencies(32, 10_000.0)
    rows, want = [], []
    for position in [0, 1, 2, 63, 64, 127, 200, 255]:
        for to_byte in (0, 1):
            for scale in (2**15, 2**12):
                x = rng.integers(-scale, scale, 32)
                rows.append([position, to_byte, *x.tolist()])
                y = rotate(x[None], np.array([position]), frequencies, 8 if to_byte else BITS)
                want += [[int(v)] for v in y[0]]
    return _differences("rope", _vectors("tb_rope", rtl, _lines(rows)), want)


def check_softmax(rtl: Path) -> list[str]:
    rng = np.random.default_rng(SEED)
    cases = [rng.integers(-spread, spread, n) for n in (1, 2, 3, 17, 64, 255, 256)
             for spread in (3, 300, 3000, 32768)]  # fmt: skip
    cases += [np.full(256, 5), np.array([-32768, 32767]), np.array([-32768])]
    want = []
    for scores in cases:
        weights = exp2_negative(scores.max() - scores, BITS)
        mult, exponent = reciprocal(weights.sum(keepdims=True))
        want.append([*weights.tolist(), int(mult[0]), int(exponent[0])])
    rows = [[len(s), *s.tolist()] for s in cases]
    return _differences("softmax", _vectors("tb_softmax", rtl, _lines(rows)), want)


def check_rms(rtl: Path) -> list[str]:
    rng = np.random.default_rng(SEED)
    rows, want = [], []
    for length in (1, 64, 192):
        for scale in (0, 1, 50, 5000, 32768):
            for epsilon in (1, 50, 68719):
                x = rng.integers(-scale, scale + (scale < 2**15), length)
                rows.append([epsilon, length, *x.tolist()])
                r, e = inverse_sqrt(np.array([(x * x).sum() + epsilon]))
                want.append([int(e[0]), *(x * r[0]).tolist()])
    return _differences("rms", _vectors("tb_rms", rtl, _lines(rows)), want)


def check_mac_array(rtl: Path) -> list[str]:
    rng = np.random.default_rng(SEED)
    rows, want = [], []
    for terms in [1, 2, 3, 8, 64, 768, 1024, 1, 5]:
        a = rng.integers(-128, 128, (terms, 8))
        b = rng.integers(-2048, 2048, terms)
        if terms == 1024:
            a[:], b[:] = -128, -2048  # the largest sum the program can produce
        rows.append([terms])
        rows += [[int(b[t]), *a[t].tolist()] for t in range(terms)]
        want.append((a * b[:, None]).sum(axis=0).tolist())
    return _differences("mac array", _vectors("tb_mac_array", rtl, _lines(rows)), want)


def _self_checking(bench: str) -> Callable[[Path], list[str]]:
    def check(rtl: Path) -> list[str]:
        with TemporaryDirectory(prefix="gptchip-") as scratch:
            output = _icarus(bench, rtl, Path(scratch), [])
        return [] if "PASS" in output else [f"{bench} did not finish: {output[-300:]}"]

    return check


CHECKS: dict[str, Callable[[Path], list[str]]] = {
    "requant": check_requant,
    "gelu_unit": check_gelu,
    "rope_unit": check_rope,
    "softmax_unit": check_softmax,
    "rms_unit": check_rms,
    "mac_array": check_mac_array,
    "kv_mem": _self_checking("tb_kv_mem"),
    "stream_fifo": _self_checking("tb_stream_fifo"),
    "sequencer": _self_checking("tb_sequencer"),
    "wmem_model": _self_checking("tb_wmem_model"),
}


def run_check(name: str, rtl: Path) -> list[str]:
    """Problems found by one block test; a crash or a hang counts as a problem."""
    try:
        return CHECKS[name](rtl)
    except SimulationError as error:
        return [str(error).strip().splitlines()[-1]]


def four_state_run(model: QuantModel, tokens: list[int]) -> IntArray:
    """Run whole tokens through the full chip in Icarus and return the logits."""
    image = assemble(model, 16)
    with TemporaryDirectory(prefix="gptchip-") as scratch:
        folder = Path(scratch)
        weights = "\n".join(row[::-1].tobytes().hex() for row in image.weights)
        (folder / "weights.hex").write_text(weights + "\n")
        words = [f"{word:040x}" for word in image.program]
        words += ["0" * 40] * (32 - len(words))
        (folder / "program.hex").write_text("\n".join(words) + "\n")
        header = [len(image.weights), image.epsilon]
        (folder / "tokens.txt").write_text(_lines([header, tokens]))
        _icarus("tb_chip", ROOT / "rtl", folder, [f"+folder={folder}"])
        logits = np.loadtxt(folder / "logits.txt", dtype=np.int64)
    return logits.reshape(len(tokens), model.shape.vocab)


def golden_logits(model: QuantModel, tokens: list[int]) -> IntArray:
    out: IntArray = golden.forward(model, np.array([tokens], dtype=np.int64))[0]
    return out
