"""Read a PyTorch checkpoint with NumPy only.

A `.pt` file is a zip archive holding a pickle and one raw buffer per tensor. The
unpickler below resolves only the few names a tensor dictionary needs, so a file
from elsewhere cannot run code, and the package does not need PyTorch at all.
"""

import collections
import io
import pickle
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gptchip.shapes import ModelShape

FloatArray = NDArray[np.float64]

_STORAGE_TYPES = {"FloatStorage": "<f4", "LongStorage": "<i8", "IntStorage": "<i4"}


class _Reader(pickle.Unpickler):
    def __init__(self, data: bytes, load_storage: Callable[[str, str], NDArray[Any]]) -> None:
        super().__init__(io.BytesIO(data))
        self._load_storage = load_storage

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild_tensor
        if module == "torch" and name in _STORAGE_TYPES:
            return _STORAGE_TYPES[name]
        raise pickle.UnpicklingError(f"checkpoint refers to {module}.{name}, which is not allowed")

    def persistent_load(self, pid: Any) -> NDArray[Any]:
        kind, dtype, key, _location, _count = pid
        if kind != "storage":
            raise pickle.UnpicklingError(f"unknown persistent record {kind!r}")
        return self._load_storage(str(dtype), str(key))


def _rebuild_tensor(
    storage: NDArray[Any], offset: int, size: tuple[int, ...], stride: tuple[int, ...], *_: Any
) -> NDArray[Any]:
    step = storage.itemsize
    view = np.lib.stride_tricks.as_strided(
        storage[offset:], shape=size, strides=[s * step for s in stride], writeable=False
    )
    return view.copy()


def read_checkpoint(path: Path) -> tuple[ModelShape, dict[str, FloatArray]]:
    """Return the model shape and its weights as float64 arrays keyed by name."""
    with zipfile.ZipFile(path) as archive:
        pickles = [name for name in archive.namelist() if name.endswith("/data.pkl")]
        if len(pickles) != 1:
            raise ValueError(f"{path} is not a PyTorch checkpoint")
        root = pickles[0].removesuffix("data.pkl")

        def load_storage(dtype: str, key: str) -> NDArray[Any]:
            return np.frombuffer(archive.read(f"{root}data/{key}"), dtype=dtype)

        payload = _Reader(archive.read(pickles[0]), load_storage).load()
    if payload.get("model_config") is None:
        raise ValueError(f"{path} holds no model configuration")
    shape = ModelShape.from_checkpoint(payload["model_config"])
    weights = {k: np.asarray(v, dtype=np.float64) for k, v in payload["model_state"].items()}
    if not np.array_equal(weights["lm_head.weight"], weights["tok_emb.weight"]):
        raise ValueError("the output matrix is not tied to the embedding")
    del weights["lm_head.weight"]
    return shape, weights
