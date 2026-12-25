"""Write the read-only tables of the core as hex files for `$readmemh`."""

from pathlib import Path

from gptchip.intmath import IntArray, rope_frequencies, tables
from gptchip.shapes import ModelShape, NumberFormat

ROPE_BASE = ModelShape(1, 1, 1, 1, 32).rope_base
HEAD_DIM = 32


def table_files(fmt: NumberFormat) -> dict[str, str]:
    """File name to file content for every table."""
    t = tables(fmt.activation_bits)

    def hexadecimal(values: IntArray, digits: int) -> str:
        return "".join(f"{int(v):0{digits}x}\n" for v in values)

    return {
        "exp2.hex": hexadecimal(t.exp2, 4),
        "reciprocal.hex": hexadecimal(t.reciprocal, 4),
        "rsqrt.hex": hexadecimal(t.rsqrt, 4),
        "gelu.hex": hexadecimal(t.gelu, 3),
        "sine.hex": hexadecimal(t.sine, 4),
        "rope_freq.hex": hexadecimal(rope_frequencies(HEAD_DIM, ROPE_BASE), 6),
    }


def write_tables(directory: Path, fmt: NumberFormat) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in table_files(fmt).items():
        (directory / name).write_text(content)
