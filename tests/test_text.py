import numpy as np
import pytest

from gptchip.evaluate import cross_entropy, interval
from gptchip.simulate import ROOT
from gptchip.textdata import read_stories, token_stream, windows
from gptchip.tokenizer import BPETokenizer


def test_tokenizer_round_trip(tokenizer: BPETokenizer) -> None:
    for text in ("The little robot woke up.", "naïve café 42", "", "a\n\nb"):
        assert tokenizer.decode(tokenizer.encode(text)) == text
    assert tokenizer.encode("<|end|>") != [tokenizer.special_id("<|end|>")]
    with pytest.raises(ValueError, match="outside"):
        tokenizer.decode([99_999])


def test_windows_do_not_overlap(tokenizer: BPETokenizer) -> None:
    ids = token_stream(tokenizer, read_stories(ROOT / "data" / "tiny_corpus.txt"))
    x, y = windows(ids, 64)
    assert np.array_equal(x[:, 1:], y[:, :-1])
    assert np.array_equal(x.reshape(-1), ids[: x.size])
    with pytest.raises(ValueError, match="do not fill"):
        windows(ids[:10], 64)


def test_cross_entropy_and_interval(rng: np.random.Generator) -> None:
    logits = rng.normal(size=(2, 3, 7))
    targets = rng.integers(0, 7, (2, 3))
    p = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
    want = -np.log(np.take_along_axis(p, targets[..., None], -1))[..., 0]
    assert np.allclose(cross_entropy(logits, targets), want)
    low, high = interval(rng.normal(5, 1, 200))
    assert low < 5.2 < high + 0.3
    assert high - low < 0.5
