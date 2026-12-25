"""The documents must show what the raw result files say, and nothing unfinished."""

import json
import re

import pytest

from gptchip import report
from gptchip.chart import memory_limit
from gptchip.simulate import ROOT, RTL_FILES

RESULTS = ROOT / "results"


def test_tables_match_the_raw_results() -> None:
    assert (RESULTS / "RESULTS.md").read_text() == report.render(RESULTS)
    readme = (ROOT / "README.md").read_text()
    assert report.fill(readme, report.sections(RESULTS)) == readme
    cycles = json.loads((RESULTS / "cycles.json").read_text())
    assert (ROOT / "docs" / "memory-limit.svg").read_text() == memory_limit(cycles)


def test_stored_runs_found_no_difference() -> None:
    for name in ("exact_tiny", "exact_large"):
        runs = json.loads((RESULTS / f"{name}.json").read_text())["runs"]
        assert runs
        assert all(run["logits_different"] == 0 for run in runs)
    other = json.loads((RESULTS / "crosscheck.json").read_text())
    assert all(run["problem"] == "" for run in other["runs"])


def test_every_planted_fault_is_caught_by_some_test() -> None:
    for row in json.loads((RESULTS / "mutants.json").read_text())["mutants"]:
        assert row["block_test"] or row["whole_chip"] or row["stress"], row["mutant"]


def test_all_design_files_are_built() -> None:
    assert {f"rtl/{p.name}" for p in (ROOT / "rtl").glob("*.sv")} == set(RTL_FILES)


@pytest.mark.parametrize("name", ["README.md", "DESIGN.md"])
def test_links_and_wording(name: str) -> None:
    text = (ROOT / name).read_text()
    for target in re.findall(r"\]\((?!http)([^)#]+)\)", text):
        assert (ROOT / target).exists(), target
    assert "TO" + "DO" not in text
