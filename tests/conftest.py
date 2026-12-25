import shutil

import numpy as np
import pytest

from gptchip.quantize import QuantModel, load_model
from gptchip.simulate import ROOT
from gptchip.tokenizer import BPETokenizer


@pytest.fixture(scope="session")
def tiny() -> QuantModel:
    return load_model(ROOT / "weights" / "tiny.npz")


@pytest.fixture(scope="session")
def tokenizer() -> BPETokenizer:
    return BPETokenizer.load(ROOT / "weights" / "tiny_tokenizer.json")


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip tests whose external tool or neighbouring repository is absent."""
    tools = {
        "icarus": "iverilog",
        "verilator": "verilator",
        "yosys": "yosys",
        "sby": "sby",
    }
    sibling = ROOT.parent / "gpt-from-scratch-toolcalling" / "runs" / "tiny" / "model.pt"
    for item in items:
        marker = item.get_closest_marker("toolchain")
        if marker:
            missing = [t for t in marker.args if shutil.which(tools[t]) is None]
            if missing:
                item.add_marker(pytest.mark.skip(reason=f"{', '.join(missing)} not installed"))
        if item.get_closest_marker("sibling") and not sibling.exists():
            item.add_marker(pytest.mark.skip(reason="the sibling checkpoint is not here"))
