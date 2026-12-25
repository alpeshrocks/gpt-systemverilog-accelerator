"""Tests for loading ``quant-export/v1`` archives and comparing against naive PTQ."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gptchip.import_quant import (
    ExportedLayer,
    QuantExport,
    compare_against_naive_ptq,
    dequantize_layer,
    load_quant_export,
)
from gptchip.quantize import _matrix


def _write_export(
    export_dir: Path,
    manifest: dict[str, Any],
    arrays: dict[str, np.ndarray],
    *,
    write_weights: bool = True,
) -> Path:
    export_dir.mkdir(parents=True, exist_ok=True)
    (export_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    if write_weights:
        np.savez_compressed(export_dir / "weights.npz", **arrays)
    return export_dir


def _base_manifest(layers: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "schema_version": "quant-export/v1",
        "method": "smoothquant",
        "bits": 8,
        "group_size": None,
        "source_model": "synthetic-tiny",
        "layers": layers
        if layers is not None
        else [
            {
                "name": "blocks.0.attn.proj",
                "shape": [4, 6],
                "weight_key": "l0.weight",
                "scale_key": "l0.scale",
                "smooth_key": "l0.smooth",
                "zero_key": "l0.zero",
                "mse": 0.001,
            }
        ],
    }


def _base_arrays() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(7)
    w = rng.integers(-10, 10, size=(4, 6), dtype=np.int8)
    scale = np.array([0.05, 0.1, 0.02, 0.08], dtype=np.float32)
    smooth = np.linspace(0.5, 1.5, 6, dtype=np.float32)
    zero = np.array([0, 1, -1, 2], dtype=np.int8)
    return {"l0.weight": w, "l0.scale": scale, "l0.smooth": smooth, "l0.zero": zero}


def test_round_trip_with_and_without_optional_keys(tmp_path: Path) -> None:
    arrays = _base_arrays()
    arrays["l1.weight"] = np.arange(12, dtype=np.int8).reshape(3, 4)
    arrays["l1.scale"] = np.array([0.25], dtype=np.float32)
    manifest = _base_manifest(
        [
            {
                "name": "blocks.0.attn.proj",
                "shape": [4, 6],
                "weight_key": "l0.weight",
                "scale_key": "l0.scale",
                "smooth_key": "l0.smooth",
                "zero_key": "l0.zero",
                "mse": 0.0015,
            },
            {
                "name": "blocks.0.mlp.proj",
                "shape": [3, 4],
                "weight_key": "l1.weight",
                "scale_key": "l1.scale",
                "mse": 0.0,
            },
        ]
    )
    export_dir = _write_export(tmp_path / "export", manifest, arrays)

    loaded = load_quant_export(export_dir)
    assert isinstance(loaded, QuantExport)
    assert loaded.schema_version == "quant-export/v1"
    assert loaded.method == "smoothquant"
    assert loaded.bits == 8
    assert loaded.group_size is None
    assert loaded.source_model == "synthetic-tiny"
    assert len(loaded.layers) == 2

    first, second = loaded.layers
    assert isinstance(first, ExportedLayer)
    assert first.name == "blocks.0.attn.proj"
    assert first.shape == (4, 6)
    assert first.mse == pytest.approx(0.0015)
    assert np.array_equal(first.weight, arrays["l0.weight"].astype(np.float64))
    assert np.allclose(first.scale, arrays["l0.scale"].astype(np.float64))
    assert first.smooth is not None
    assert np.allclose(first.smooth, arrays["l0.smooth"].astype(np.float64))
    assert first.zero is not None
    assert np.array_equal(first.zero, arrays["l0.zero"].astype(np.float64))

    assert second.smooth is None
    assert second.zero is None
    assert second.shape == (3, 4)

    with pytest.raises(FrozenInstanceError):
        loaded.bits = 4  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.mse = 1.0  # type: ignore[misc]


def test_wrong_schema_version_rejected(tmp_path: Path) -> None:
    manifest = _base_manifest()
    manifest["schema_version"] = "quant-export/v2"
    export_dir = _write_export(tmp_path / "bad_ver", manifest, _base_arrays())
    with pytest.raises(ValueError, match="schema_version"):
        load_quant_export(export_dir)


def test_missing_weights_npz_rejected(tmp_path: Path) -> None:
    export_dir = _write_export(tmp_path / "no_npz", _base_manifest(), {}, write_weights=False)
    with pytest.raises(FileNotFoundError, match=r"weights\.npz"):
        load_quant_export(export_dir)


def test_missing_manifest_rejected(tmp_path: Path) -> None:
    export_dir = tmp_path / "no_manifest"
    export_dir.mkdir()
    np.savez_compressed(export_dir / "weights.npz", **_base_arrays())
    with pytest.raises(FileNotFoundError, match=r"manifest\.json"):
        load_quant_export(export_dir)


@pytest.mark.parametrize("missing_key", ["method", "bits", "group_size", "source_model", "layers"])
def test_missing_manifest_key_rejected(tmp_path: Path, missing_key: str) -> None:
    manifest = _base_manifest()
    del manifest[missing_key]
    export_dir = _write_export(tmp_path / f"missing_{missing_key}", manifest, _base_arrays())
    with pytest.raises(ValueError, match=missing_key):
        load_quant_export(export_dir)


@pytest.mark.parametrize("missing_key", ["l0.weight", "l0.scale", "l0.smooth", "l0.zero"])
def test_missing_weights_key_rejected(tmp_path: Path, missing_key: str) -> None:
    arrays = _base_arrays()
    del arrays[missing_key]
    export_dir = _write_export(tmp_path / "missing_arr", _base_manifest(), arrays)
    with pytest.raises(ValueError, match=missing_key):
        load_quant_export(export_dir)


def test_missing_layer_manifest_key_rejected(tmp_path: Path) -> None:
    manifest = _base_manifest()
    del manifest["layers"][0]["mse"]
    export_dir = _write_export(tmp_path / "missing_mse", manifest, _base_arrays())
    with pytest.raises(ValueError, match="mse"):
        load_quant_export(export_dir)


@pytest.mark.parametrize(
    ("array_key", "bad_value", "match"),
    [
        ("l0.weight", np.zeros((3, 6), dtype=np.float32), "weight shape"),
        ("l0.scale", np.ones((5,), dtype=np.float32), "scale shape"),
        ("l0.zero", np.zeros((4, 5), dtype=np.float32), "zero shape"),
        ("l0.smooth", np.ones((4,), dtype=np.float32), "smooth shape"),
    ],
)
def test_shape_mismatch_rejected(
    tmp_path: Path, array_key: str, bad_value: np.ndarray, match: str
) -> None:
    arrays = _base_arrays()
    arrays[array_key] = bad_value
    export_dir = _write_export(tmp_path / f"shape_{array_key}", _base_manifest(), arrays)
    with pytest.raises(ValueError, match=match):
        load_quant_export(export_dir)


@pytest.mark.parametrize("bad_scalar", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("array_key", ["l0.weight", "l0.scale", "l0.smooth", "l0.zero"])
def test_nonfinite_array_values_rejected(tmp_path: Path, array_key: str, bad_scalar: float) -> None:
    arrays = _base_arrays()
    bad = arrays[array_key].astype(np.float32).copy()
    bad.flat[0] = bad_scalar
    arrays[array_key] = bad
    export_dir = _write_export(tmp_path / "nonfinite", _base_manifest(), arrays)
    with pytest.raises(ValueError, match="NaN or Inf"):
        load_quant_export(export_dir)


def test_nonfinite_mse_rejected(tmp_path: Path) -> None:
    manifest = _base_manifest()
    manifest["layers"][0]["mse"] = float("nan")
    export_dir = _write_export(tmp_path / "nan_mse", manifest, _base_arrays())
    with pytest.raises(ValueError, match="mse"):
        load_quant_export(export_dir)


def test_compare_against_naive_ptq_accuracy() -> None:
    rng = np.random.default_rng(123)
    ref = rng.normal(0.0, 0.2, size=(4, 8)).astype(np.float64)
    # Include an all-zero row to exercise zero-scale safety and a group outlier
    # so per-group scaling clearly outperforms per-row scaling.
    ref[0, 0] = 2.0
    ref[2, :] = 0.0

    # Exported layer with exact per-group (size 4) quantization.
    groups = ref.reshape(4, 2, 4)
    g_scale = np.abs(groups).max(axis=2) / 127.0
    g_safe = np.where(g_scale > 0.0, g_scale, 1.0)
    g_codes = np.rint(groups / g_safe[:, :, None]).reshape(4, 8)
    layer = ExportedLayer(
        name="proj",
        shape=(4, 8),
        weight=g_codes,
        scale=g_scale,
        mse=0.0,
    )

    result = compare_against_naive_ptq(layer, ref, bits=8)
    assert set(result.keys()) == {
        "exported_mse",
        "naive_mse",
        "exported_max_abs_err",
        "naive_max_abs_err",
    }

    exported = dequantize_layer(layer)
    exp_diff = exported - ref
    assert result["exported_mse"] == pytest.approx(float(np.mean(exp_diff**2)))
    assert result["exported_max_abs_err"] == pytest.approx(float(np.max(np.abs(exp_diff))))

    # Verify naive PTQ matches gptchip.quantize._matrix exactly.
    matrix = _matrix(ref, scale_in=1.0, scale_out=1.0)
    row_scale = np.abs(ref).max(axis=1) / 127.0
    naive_ref = matrix.weight.astype(np.float64) * row_scale[:, None]
    naive_diff = naive_ref - ref
    assert result["naive_mse"] == pytest.approx(float(np.mean(naive_diff**2)))
    assert result["naive_max_abs_err"] == pytest.approx(float(np.max(np.abs(naive_diff))))
    assert result["exported_mse"] <= result["naive_mse"]


def test_compare_against_naive_ptq_with_zero_and_per_tensor() -> None:
    ref = np.array([[0.0, 1.0, 2.0, 4.0], [-1.0, 0.5, 1.5, 3.0]], dtype=np.float64)
    # Exact reconstruction via asymmetric zero-point shift.
    layer = ExportedLayer(
        name="asym",
        shape=(2, 4),
        weight=np.array([[2.0, 4.0, 6.0, 10.0], [0.0, 3.0, 5.0, 8.0]], dtype=np.float64),
        scale=np.array(0.5, dtype=np.float64),
        zero=np.array(2.0, dtype=np.float64),
        mse=0.0,
    )

    result = compare_against_naive_ptq(layer, ref, bits=4, per_row=False)
    assert result["exported_mse"] == pytest.approx(0.0)
    assert result["exported_max_abs_err"] == pytest.approx(0.0)
    qmax = 7
    scale = np.abs(ref).max() / qmax
    naive = np.clip(np.rint(ref / scale), -qmax, qmax) * scale
    diff = naive - ref
    assert result["naive_mse"] == pytest.approx(float(np.mean(diff**2)))
    assert result["naive_max_abs_err"] == pytest.approx(float(np.max(np.abs(diff))))
