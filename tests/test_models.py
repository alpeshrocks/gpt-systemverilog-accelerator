"""Float model, checkpoint reader, quantiser and golden model."""

import pickle
import zipfile
from pathlib import Path

import numpy as np
import pytest

from gptchip import floatmodel, golden
from gptchip.baseline import CpuDecoder
from gptchip.checkpoint import FloatArray, read_checkpoint
from gptchip.quantize import calibrate, load_model, quantize, save_model
from gptchip.shapes import ModelShape, NumberFormat
from gptchip.simulate import ROOT

SMALL = ModelShape(vocab=40, block=16, layers=2, heads=2, width=64, mlp_ratio=2)


def random_weights(shape: ModelShape, rng: np.random.Generator) -> dict[str, FloatArray]:
    d, h = shape.width, shape.hidden
    weights = {"tok_emb.weight": rng.normal(0, 0.1, (shape.vocab, d))}
    for i in range(shape.layers):
        p = f"blocks.{i}."
        weights |= {
            p + "norm1.weight": rng.uniform(0.8, 1.2, d),
            p + "norm2.weight": rng.uniform(0.8, 1.2, d),
            p + "attn.qkv.weight": rng.normal(0, 0.12, (3 * d, d)),
            p + "attn.proj.weight": rng.normal(0, 0.05, (d, d)),
            p + "mlp.fc.weight": rng.normal(0, 0.1, (h, d)),
            p + "mlp.proj.weight": rng.normal(0, 0.05, (d, h)),
        }
    return weights | {"norm_f.weight": rng.uniform(0.8, 1.2, d)}


@pytest.fixture(scope="module")
def small() -> tuple[ModelShape, dict[str, FloatArray], np.ndarray]:
    rng = np.random.default_rng(5)
    return SMALL, random_weights(SMALL, rng), rng.integers(0, SMALL.vocab, (4, SMALL.block))


def test_float_model_equals_the_sibling_pytorch_model() -> None:
    """The fixture holds logits written by the sibling's own code; see scripts/."""
    reference = np.load(ROOT / "tests" / "data" / "torch_reference.npz")
    shape = ModelShape(
        **{k: int(reference[k]) for k in ("vocab", "block", "layers", "heads", "width")}
    )
    weights = {k[2:]: reference[k].astype(np.float64) for k in reference.files if k[:2] == "w/"}
    logits = floatmodel.forward(shape, weights, reference["ids"])
    assert np.max(np.abs(logits - reference["logits"])) < 2e-5


def test_cached_baseline_equals_the_float_model(small) -> None:
    shape, weights, ids = small
    decoder = CpuDecoder(shape, weights)
    stepped = np.stack([decoder.step(int(t)) for t in ids[0]])
    whole = floatmodel.forward(shape, weights, ids[:1])[0]
    # The baseline uses the tanh form of GELU, hence the wide margin.
    assert np.max(np.abs(stepped - whole)) < 0.02


def test_integer_model_tracks_the_float_model(small) -> None:
    shape, weights, ids = small
    reference = floatmodel.forward(shape, weights, ids)
    errors = []
    for bits in (8, 10, 12, 16):
        model = quantize(shape, weights, calibrate(shape, weights, ids), NumberFormat(bits))
        logits = golden.forward(model, ids) * model.logit_scale
        errors.append(np.sqrt(np.mean((logits - reference) ** 2)) / reference.std())
    assert errors[2] < 0.03  # mostly the 8-bit weights, which hurt a random model most
    assert errors[0] > errors[1] > errors[2]


def test_golden_model_is_causal(tiny) -> None:
    ids = np.arange(20)[None] + 100
    whole = golden.forward(tiny, ids)
    changed = ids.copy()
    changed[0, 12:] = 7
    assert np.array_equal(golden.forward(tiny, changed)[0, :12], whole[0, :12])
    assert np.array_equal(golden.forward(tiny, ids[:, :9])[0], whole[0, :9])


def test_model_file_round_trip(tiny, tmp_path: Path) -> None:
    save_model(tiny, tmp_path / "m.npz")
    again = load_model(tmp_path / "m.npz")
    ids = np.array([[5, 6, 7]])
    assert np.array_equal(golden.forward(again, ids), golden.forward(tiny, ids))
    assert again.shape == tiny.shape


def test_context_limit(tiny) -> None:
    with pytest.raises(ValueError, match="longer"):
        golden.forward(tiny, np.zeros((1, 65), dtype=np.int64))
    assert len(list(golden.generate(tiny, [1] * 60, 50))) == 5


def test_checkpoint_reader_refuses_code(tmp_path: Path) -> None:
    class Attack:
        def __reduce__(self):
            return (print, ("executed",))

    path = tmp_path / "bad.pt"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("x/data.pkl", pickle.dumps(Attack()))
    with pytest.raises(pickle.UnpicklingError, match="not allowed"):
        read_checkpoint(path)
    (tmp_path / "empty.pt").write_bytes(b"")
    with pytest.raises(zipfile.BadZipFile):
        read_checkpoint(tmp_path / "empty.pt")


def test_unsupported_variants_are_refused() -> None:
    config = {"vocab_size": 8, "block_size": 8, "n_layer": 1, "n_head": 1, "d_model": 32}
    config |= {"mlp_ratio": 4, "rope_base": 1e4, "norm": "layernorm", "pos": "rotary"}
    with pytest.raises(ValueError, match="RMSNorm"):
        ModelShape.from_checkpoint(config | {"tie_weights": True})


@pytest.mark.sibling
def test_stored_weights_come_from_the_sibling_checkpoint(tiny) -> None:
    from gptchip.cli import Source

    source = Source("tiny")
    shape, weights, ranges = source.load()
    fresh = quantize(shape, weights, ranges)
    ids = np.array([[1, 2, 3, 4]])
    assert np.array_equal(golden.forward(fresh, ids), golden.forward(tiny, ids))
