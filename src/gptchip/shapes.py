"""Shapes shared by the float model, the golden model, the assembler and the hardware."""

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModelShape:
    """Dimensions of a GPT with rotary positions, RMSNorm and tied embeddings."""

    vocab: int
    block: int
    layers: int
    heads: int
    width: int
    mlp_ratio: int = 4
    rope_base: float = 10_000.0
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.width % self.heads or self.head_dim % 2:
            raise ValueError("width must split into heads of even size")

    @property
    def head_dim(self) -> int:
        return self.width // self.heads

    @property
    def hidden(self) -> int:
        return self.mlp_ratio * self.width

    def parameters(self) -> int:
        """Unique parameters; the tied output matrix counts once."""
        per_layer = 4 * self.width**2 + 2 * self.width * self.hidden + 2 * self.width
        return self.vocab * self.width + self.layers * per_layer + self.width

    def macs_per_token(self, keys: int) -> int:
        """Multiply-accumulates one token needs when it attends to `keys` positions."""
        matmul = self.layers * (4 * self.width**2 + 2 * self.width * self.hidden)
        attention = self.layers * 2 * self.width * keys
        return matmul + attention + self.vocab * self.width

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_checkpoint(cls, config: dict[str, Any]) -> "ModelShape":
        """Translate the sibling's configuration; refuse variants the chip does not run."""
        if config["pos"] != "rotary" or config["norm"] != "rmsnorm" or not config["tie_weights"]:
            raise ValueError("the core runs rotary positions, RMSNorm and tied embeddings only")
        return cls(
            vocab=config["vocab_size"],
            block=config["block_size"],
            layers=config["n_layer"],
            heads=config["n_head"],
            width=config["d_model"],
            mlp_ratio=config["mlp_ratio"],
            rope_base=config["rope_base"],
        )


@dataclass(frozen=True)
class NumberFormat:
    """Bit widths of the datapath. Weights, keys and values are always 8 bits."""

    activation_bits: int = 12

    def __post_init__(self) -> None:
        if not 8 <= self.activation_bits <= 16:
            raise ValueError("activation_bits must lie in 8..16")
