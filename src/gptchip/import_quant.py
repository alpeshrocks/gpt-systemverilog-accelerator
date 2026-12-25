"""Load ``quant-export/v1`` archives and compare them with naive PTQ.

The loader is standalone and uses only the standard library and NumPy. It reads
``manifest.json`` and ``weights.npz`` from a directory produced by
``llm-quantization-lab``, validates the schema, keys, tensor shapes, and value
finiteness, and compares each exported layer against symmetric integer PTQ in
the style of :mod:`gptchip.quantize`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gptchip.checkpoint import FloatArray

SCHEMA_VERSION = "quant-export/v1"
MANIFEST_NAME = "manifest.json"
WEIGHTS_NAME = "weights.npz"

_REQUIRED_MANIFEST_KEYS = (
    "schema_version",
    "method",
    "bits",
    "group_size",
    "source_model",
    "layers",
)
_REQUIRED_LAYER_KEYS = ("name", "shape", "scale_key", "weight_key", "mse")


@dataclass(frozen=True)
class ExportedLayer:
    """Validated metadata and numeric arrays for one exported linear layer."""

    name: str
    shape: tuple[int, int]
    weight: FloatArray
    scale: FloatArray
    mse: float
    smooth: FloatArray | None = None
    zero: FloatArray | None = None


@dataclass(frozen=True)
class QuantExport:
    """Validated contents of a ``quant-export/v1`` export directory."""

    schema_version: str
    method: str
    bits: int
    group_size: int | None
    source_model: str
    layers: tuple[ExportedLayer, ...]


def _is_real_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_nonempty_str(mapping: dict[str, Any], key: str, context: str) -> str:
    value = mapping[key]
    if not isinstance(value, str) or not value:
        raise ValueError(f"{context}.{key} must be a non-empty string")
    return value


def _require_positive_int(value: Any, label: str) -> int:
    if not _is_real_int(value) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return int(value)


def _parse_shape(value: Any, context: str) -> tuple[int, int]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{context}.shape must be a 2-element list [out, in]")
    out_features = _require_positive_int(value[0], f"{context}.shape[0]")
    in_features = _require_positive_int(value[1], f"{context}.shape[1]")
    return (out_features, in_features)


def _load_numeric_array(archive: dict[str, NDArray[Any]], key: str, context: str) -> FloatArray:
    if key not in archive:
        raise ValueError(f"{context} references missing weights.npz key {key!r}")
    raw = archive[key]
    if not np.issubdtype(raw.dtype, np.number) or np.issubdtype(raw.dtype, np.complexfloating):
        raise ValueError(f"{context} key {key!r} must have a real numeric dtype, got {raw.dtype}")
    array = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{context} key {key!r} contains NaN or Inf values")
    return array


def _expand_quant_param(param: FloatArray, shape: tuple[int, int], label: str) -> FloatArray:
    out_features, in_features = shape
    if param.ndim == 0 or param.shape == (1,):
        return np.broadcast_to(param.reshape(1, 1), shape)
    if param.shape == (out_features,):
        return np.broadcast_to(param[:, None], shape)
    if param.shape == (out_features, 1):
        return np.broadcast_to(param, shape)
    if param.ndim == 2 and param.shape[0] == out_features:
        cols = param.shape[1]
        if cols == in_features:
            return param
        if cols > 0 and in_features % cols == 0:
            return np.repeat(param, in_features // cols, axis=1)
    raise ValueError(f"{label} shape {param.shape} is incompatible with layer shape {shape}")


def _validate_smooth(smooth: FloatArray, in_features: int, context: str) -> None:
    if smooth.shape not in {(in_features,), (1, in_features)}:
        raise ValueError(
            f"{context}.smooth shape {smooth.shape} is incompatible with in_features={in_features}"
        )


def _optional_key(entry: dict[str, Any], key: str, context: str) -> str | None:
    if key not in entry or entry[key] is None:
        return None
    return _require_nonempty_str(entry, key, context)


def _load_layer(entry: Any, index: int, archive: dict[str, NDArray[Any]]) -> ExportedLayer:
    context = f"layers[{index}]"
    if not isinstance(entry, dict):
        raise ValueError(f"{context} must be a JSON object")
    missing = [key for key in _REQUIRED_LAYER_KEYS if key not in entry]
    if missing:
        raise ValueError(f"{context} is missing required keys: {', '.join(missing)}")

    name = _require_nonempty_str(entry, "name", context)
    shape = _parse_shape(entry["shape"], context)
    weight_key = _require_nonempty_str(entry, "weight_key", context)
    scale_key = _require_nonempty_str(entry, "scale_key", context)
    smooth_key = _optional_key(entry, "smooth_key", context)
    zero_key = _optional_key(entry, "zero_key", context)

    raw_mse = entry["mse"]
    if isinstance(raw_mse, bool) or not isinstance(raw_mse, (int, float)):
        raise ValueError(f"{context}.mse must be a finite number")
    mse = float(raw_mse)
    if not np.isfinite(mse) or mse < 0.0:
        raise ValueError(f"{context}.mse must be finite and non-negative")

    weight = _load_numeric_array(archive, weight_key, context)
    if weight.shape != shape:
        raise ValueError(f"{context} weight shape {weight.shape} does not match manifest {shape}")

    scale = _load_numeric_array(archive, scale_key, context)
    _expand_quant_param(scale, shape, f"{context} scale")

    zero: FloatArray | None = None
    if zero_key is not None:
        zero = _load_numeric_array(archive, zero_key, context)
        _expand_quant_param(zero, shape, f"{context} zero")

    smooth: FloatArray | None = None
    if smooth_key is not None:
        smooth = _load_numeric_array(archive, smooth_key, context)
        _validate_smooth(smooth, shape[1], context)

    return ExportedLayer(
        name=name,
        shape=shape,
        weight=weight,
        scale=scale,
        mse=mse,
        smooth=smooth,
        zero=zero,
    )


def load_quant_export(export_dir: Path) -> QuantExport:
    """Read and strictly validate a ``quant-export/v1`` directory."""
    if not export_dir.exists():
        raise FileNotFoundError(f"export directory does not exist: {export_dir}")
    if not export_dir.is_dir():
        raise ValueError(f"export path is not a directory: {export_dir}")

    manifest_path = export_dir / MANIFEST_NAME
    weights_path = export_dir / WEIGHTS_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing {MANIFEST_NAME} in {export_dir}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"missing {WEIGHTS_NAME} in {export_dir}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {manifest_path}: {exc}") from exc

    if not isinstance(manifest, dict):
        raise ValueError(f"{MANIFEST_NAME} must contain a JSON object")

    missing = [key for key in _REQUIRED_MANIFEST_KEYS if key not in manifest]
    if missing:
        raise ValueError(f"{MANIFEST_NAME} is missing required keys: {', '.join(missing)}")

    schema_version = manifest["schema_version"]
    if schema_version != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported schema_version {schema_version!r}; expected {SCHEMA_VERSION!r}"
        )

    method = _require_nonempty_str(manifest, "method", MANIFEST_NAME)
    bits = _require_positive_int(manifest["bits"], f"{MANIFEST_NAME}.bits")
    raw_group = manifest["group_size"]
    group_size = (
        None
        if raw_group is None
        else _require_positive_int(raw_group, f"{MANIFEST_NAME}.group_size")
    )
    source_model = _require_nonempty_str(manifest, "source_model", MANIFEST_NAME)

    raw_layers = manifest["layers"]
    if not isinstance(raw_layers, list):
        raise ValueError(f"{MANIFEST_NAME}.layers must be a list")

    with np.load(weights_path, allow_pickle=False) as loaded:
        archive = {key: loaded[key] for key in loaded.files}

    layers = tuple(_load_layer(entry, i, archive) for i, entry in enumerate(raw_layers))
    return QuantExport(
        schema_version=schema_version,
        method=method,
        bits=bits,
        group_size=group_size,
        source_model=source_model,
        layers=layers,
    )


def dequantize_layer(layer: ExportedLayer) -> FloatArray:
    """Reconstruct the floating-point weight matrix from an exported layer."""
    scale = _expand_quant_param(layer.scale, layer.shape, f"layer {layer.name!r} scale")
    if layer.zero is None:
        return np.asarray(layer.weight * scale, dtype=np.float64)
    zero = _expand_quant_param(layer.zero, layer.shape, f"layer {layer.name!r} zero")
    return np.asarray((layer.weight - zero) * scale, dtype=np.float64)


def compare_against_naive_ptq(
    layer: ExportedLayer,
    reference_fp32: NDArray[Any],
    bits: int = 8,
    *,
    per_row: bool = True,
) -> dict[str, float]:
    """Compare an exported layer's reconstructed weight to symmetric integer PTQ.

    Symmetric PTQ mirrors :func:`gptchip.quantize._matrix`: per-row (or
    per-tensor when ``per_row=False``) max-abs scaling with round-to-nearest and
    clipping to ``[-(2**(bits - 1) - 1), 2**(bits - 1) - 1]``.
    """
    if not _is_real_int(bits) or bits < 2:
        raise ValueError("bits must be an integer >= 2")

    ref = np.asarray(reference_fp32, dtype=np.float64)
    if ref.shape != layer.shape:
        raise ValueError(
            f"reference_fp32 shape {ref.shape} does not match layer shape {layer.shape}"
        )
    if not np.all(np.isfinite(ref)):
        raise ValueError("reference_fp32 contains NaN or Inf values")

    exported = dequantize_layer(layer)

    qmax = (1 << (bits - 1)) - 1
    if per_row:
        naive_scale = np.abs(ref).max(axis=1, keepdims=True) / qmax
    else:
        naive_scale = np.full((1, 1), np.abs(ref).max() / qmax, dtype=np.float64)
    safe = np.where(naive_scale > 0.0, naive_scale, 1.0)
    naive = np.clip(np.rint(ref / safe), -qmax, qmax) * naive_scale

    exported_diff = exported - ref
    naive_diff = naive - ref
    return {
        "exported_mse": float(np.mean(exported_diff * exported_diff)),
        "naive_mse": float(np.mean(naive_diff * naive_diff)),
        "exported_max_abs_err": float(np.max(np.abs(exported_diff))),
        "naive_max_abs_err": float(np.max(np.abs(naive_diff))),
    }
