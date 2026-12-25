"""Draw the one chart of the README as plain SVG, straight from `results/cycles.json`."""

from typing import Any

WIDTH, HEIGHT = 740, 380
LEFT, RIGHT, TOP, BOTTOM = 70, 210, 64, 330
TOP_VALUE = 500_000
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
SERIES = (
    ("DRAM-like, 16 bytes per cycle", "#f47230", "16 bytes per cycle", "however wide the array"),
    ("DRAM-like, N bytes per cycle", "#257de0", "1 byte per lane", "memory grows with the array"),
)


def _text(x: float, y: float, words: str, color: str = MUTED, extra: str = "") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" {extra}>{words}</text>'


def memory_limit(data: dict[str, Any]) -> str:
    """Cycles per token of the large model against array width, for two memories."""
    rows = data["large"]["width"]
    position = sorted({r["position"] for r in rows})[1]
    lanes = sorted({r["lanes"] for r in rows})
    step = (WIDTH - RIGHT - LEFT) / (len(lanes) - 1)

    def height(value: float) -> float:
        return BOTTOM - (BOTTOM - TOP) * value / TOP_VALUE

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        'font-family="system-ui, sans-serif" font-size="13" role="img" '
        'aria-label="Cycles per token against array width for two weight memories">',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="{SURFACE}"/>',
        _text(LEFT, 26, "More multipliers stop helping when the weights cannot keep up", INK,
              'font-size="16" font-weight="600"'),
        _text(LEFT, 46, f"Cycles per token, 3.4M model, token {position + 1} of 256, simulated"),
    ]  # fmt: skip
    for value in range(0, TOP_VALUE + 1, 100_000):
        y = height(value)
        parts.append(f'<path d="M{LEFT} {y:.1f}H{WIDTH - RIGHT}" stroke="{GRID}"/>')
        parts.append(_text(LEFT - 10, y + 4, f"{value:,}", extra='text-anchor="end"'))
    for i, count in enumerate(lanes):
        parts.append(_text(LEFT + i * step, BOTTOM + 20, str(count), extra='text-anchor="middle"'))
    middle = (LEFT + WIDTH - RIGHT) / 2
    parts.append(_text(middle, BOTTOM + 40, "Multiplier lanes", extra='text-anchor="middle"'))
    for memory, color, name, detail in SERIES:
        cycles = {
            r["lanes"]: r["cycles"]
            for r in rows
            if r["memory"] == memory and r["position"] == position
        }
        points = [(LEFT + i * step, height(cycles[n])) for i, n in enumerate(lanes)]
        line = "L".join(f"{x:.1f} {y:.1f}" for x, y in points)
        parts.append(
            f'<path d="M{line}" fill="none" stroke="{color}" stroke-width="2" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )
        parts += [
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}" stroke="{SURFACE}" '
            'stroke-width="2"/>'
            for x, y in points
        ]
        x, y = points[-1]
        parts.append(_text(x + 14, y - 4, name, INK, 'font-weight="600"'))
        parts.append(_text(x + 14, y + 13, detail, extra='font-size="12"'))
        parts.append(
            _text(x + 14, y + 29, f"{cycles[lanes[-1]]:,} at 64 lanes", extra='font-size="12"')
        )
    return "\n".join([*parts, "</svg>"]) + "\n"
