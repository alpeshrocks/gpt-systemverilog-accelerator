"""Resource estimates from Yosys, place and route from nextpnr, proofs from SymbiYosys."""

import json
import re
import shutil
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from gptchip.assemble import HardwareConfig
from gptchip.simulate import ROOT, RTL_FILES, SimulationError

READ = f"read_verilog -sv -defer {' '.join(RTL_FILES)}"


def _tool(command: Sequence[str], directory: Path = ROOT) -> str:
    done = subprocess.run(command, cwd=directory, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise SimulationError(f"{command[0]} failed: {(done.stdout + done.stderr)[-1500:]}")
    return done.stdout + done.stderr


def _version(tool: str, flag: str = "-V") -> str:
    done = subprocess.run([tool, flag], capture_output=True, text=True, check=False)
    return (done.stdout + done.stderr).strip().splitlines()[0]


def _count(path: Path, top: str) -> dict[str, int]:
    modules = json.loads(path.read_text())["modules"]
    name = next(m for m in modules if m.lstrip("\\").split("\\")[0] in (top, f"$paramod${top}"))
    cells: dict[str, int] = modules[name]["num_cells_by_type"]
    return cells


def series7(config: HardwareConfig, activation_bits: int = 12) -> dict[str, Any]:
    """Map the core, without its weight memory, to Xilinx 7-series cells."""
    begin = time.time()
    settings = " ".join(f"-set {k} {v}" for k, v in config.parameters().items())
    with TemporaryDirectory(prefix="gptchip-") as scratch:
        report = Path(scratch) / "stat.json"
        _tool(
            [
                "yosys",
                "-q",
                "-p",
                f"{READ}; chparam {settings} -set AW {activation_bits} gpt_core; "
                "synth_xilinx -family xc7 -top gpt_core -flatten -noiopad; "
                f"tee -q -o {report} stat -json",
            ]
        )
        cells = _count(report, "gpt_core")
    memory_luts = {"RAM32M": 4, "RAM64M": 4, "SRL16E": 1, "SRLC32E": 1, "RAM64X1D": 2}
    logic = sum(v for k, v in cells.items() if re.fullmatch(r"LUT\d", k))
    return {
        "lanes": config.lanes,
        "context": config.context,
        "kv_depth": config.kv_depth,
        "activation_bits": activation_bits,
        "luts": logic + sum(cells.get(k, 0) * n for k, n in memory_luts.items()),
        "registers": sum(v for k, v in cells.items() if re.fullmatch(r"FD[RSCP]E", k)),
        "dsp48": cells.get("DSP48E1", 0),
        "ramb18": cells.get("RAMB18E1", 0) + 2 * cells.get("RAMB36E1", 0),
        "carry4": cells.get("CARRY4", 0),
        "seconds": round(time.time() - begin),
        "yosys": _version("yosys"),
    }


def _ice40_script(config: HardwareConfig, top: str, sources: str = "") -> str:
    """Yosys commands that map `top` to iCE40 UP5K cells.

    The device has eight hard multipliers. One array lane and the small phase multiplier
    are therefore built from logic (Yosys `booth`) and the other products use the hard
    ones. The two key-value memories go to the four large on-chip RAMs.
    """
    settings = " ".join(f"-set {k} {v}" for k, v in config.parameters().items())
    return (
        f"{READ} {sources}; chparam {settings} {top}; hierarchy -top {top}; proc; flatten; "
        "select -set small t:$mul c:*g_lane?0?* %i r:A_WIDTH=24 %u; booth @small; "
        'setattr -set ram_style "huge" m:*u_keys.mem m:*u_values.mem; '
        f"synth_ice40 -device u -dsp -spram -top {top}"
    )


def ice40(config: HardwareConfig, seeds: Sequence[int]) -> dict[str, Any]:
    """Place and route the whole core on an iCE40 UP5K with several random seeds."""
    runs = []
    utilisation: dict[str, Any] = {}
    with TemporaryDirectory(prefix="gptchip-") as scratch:
        netlist = Path(scratch) / "chip.json"
        script = _ice40_script(config, "pins", "synth/pins.sv")
        _tool(["yosys", "-q", "-p", f"{script} -json {netlist}"])
        for seed in seeds:
            report = Path(scratch) / f"report{seed}.json"
            _tool(
                [
                    *("nextpnr-ice40", "--up5k", "--package", "sg48", "--json", str(netlist)),
                    *("--pcf-allow-unconstrained", "--freq", "12", "--seed", str(seed), "-q"),
                    *("--report", str(report)),
                ]
            )
            data = json.loads(report.read_text())
            runs.append({"seed": seed, "mhz": next(iter(data["fmax"].values()))["achieved"]})
            utilisation = data["utilization"]
    speeds = sorted(r["mhz"] for r in runs)
    kinds = {
        "ICESTORM_LC": "logic_cells",
        "ICESTORM_DSP": "multipliers",
        "ICESTORM_RAM": "block_rams",
        "ICESTORM_SPRAM": "large_rams",
    }
    return {
        "device": "iCE40 UP5K, sg48",
        "lanes": config.lanes,
        "context": config.context,
        "used": {v: utilisation[k]["used"] for k, v in kinds.items()},
        "available": {v: utilisation[k]["available"] for k, v in kinds.items()},
        "mhz_lowest": speeds[0],
        "mhz_median": speeds[len(speeds) // 2],
        "mhz_highest": speeds[-1],
        "runs": runs,
        "nextpnr": _version("nextpnr-ice40", "--version"),
        "yosys": _version("yosys"),
    }


def build_netlist_simulator(config: HardwareConfig, binary: Path) -> dict[str, int]:
    """Synthesise the core to iCE40 cells and compile those cells for simulation.

    This checks the synthesis step itself: memories without collision logic, inferred
    multipliers and removed registers must still give the same logits.
    """
    share = Path(_tool(["yosys-config", "--datdir"]).strip())
    with TemporaryDirectory(prefix="gptchip-") as scratch:
        folder = Path(scratch)
        netlist, report = folder / "netlist.v", folder / "stat.json"
        script = _ice40_script(config, "gpt_core")
        _tool(
            [
                *("yosys", "-q", "-p"),
                f"{script}; tee -q -o {report} stat -json; rename -top gpt_core; "
                f"write_verilog -noattr -simple-lhs {netlist}",
            ]
        )
        cells = _count(report, "gpt_core")
        shutil.copy2(share / "ice40" / "cells_sim.v", folder / "cells_sim.v")
        for name in ("rtl", "sim"):
            (folder / name).symlink_to(ROOT / name)
        parameters = {**config.parameters(), "WMEM_DEPTH": config.weight_depth}
        command = [
            *("verilator", "--cc", "--exe", "--build", "-j", "2", "-O3", "--no-timing"),
            *("-Wno-fatal", "-Wno-lint", "-Wno-style", "-DNETLIST"),
            *("-DNO_ICE40_DEFAULT_ASSIGNMENTS", "--x-initial", "fast", "--x-assign", "fast"),
            *("-CFLAGS", f"-O1 -std=c++17 -DLANES={config.lanes}"),
            *("--top-module", "chip_sim", "--Mdir", "obj", "-o", "chip"),
            *(f"-G{key}={value}" for key, value in parameters.items()),
            *("rtl/gc_pkg.sv", "cells_sim.v", "netlist.v"),
            *("sim/wmem_model.sv", "sim/chip_sim.sv", "../sim/main.cpp"),
        ]
        _tool(command, folder)
        shutil.copy2(folder / "obj" / "chip", binary)
    return cells


PROOFS = {
    "mac_lane_fits32": "a 32-bit accumulator cannot overflow in 1024 terms",
    "mac_lane_fits30": "30 bits would be enough",
    "mac_lane_tight": "one bit less does overflow (4 terms, expected counterexample)",
    "stream_fifo_prove": "no word is lost, duplicated, changed or reordered",
    "stream_fifo_cover": "a full FIFO delivering its last word is reachable",
    "requant": "shift-then-round equals add-half-then-shift for every input",
}


def prove() -> list[dict[str, Any]]:
    """Run every SymbiYosys task and collect the verdicts."""
    rows = []
    for name in ("mac_lane", "stream_fifo", "requant"):
        begin = time.time()
        log = _tool(["sby", "-f", "--prefix", f"build/formal_{name}", f"formal/{name}.sby"])
        for task, verdict in re.findall(r"\[build/formal_(\w+)\] DONE \((\w+),", log):
            method = re.search(rf"\[build/formal_{task}\] summary: (successful proof .*)", log)
            rows.append(
                {
                    "task": task,
                    "claim": PROOFS[task],
                    "verdict": verdict,
                    "expected": "FAIL" if task.endswith("tight") else "PASS",
                    "method": method.group(1).rstrip(".") if method else "bounded search",
                }
            )
        rows[-1]["seconds_for_file"] = round(time.time() - begin, 1)
    return rows
