# Design notes

## The rule everything else follows

The Python file `src/gptchip/intmath.py` defines the arithmetic. The SystemVerilog copies it. Nothing in the comparison has a tolerance: one wrong bit in one logit is a failure. This makes debugging easy, because the first difference points at the fault.

## Number formats

| Value | Format | Why |
| --- | --- | --- |
| Weights | 8-bit, one scale per output row | Rows differ a lot in size. A row scale costs three bytes. |
| Keys and values | 8-bit | They fill the largest on-chip memory. |
| Activations into the array | 12-bit | See the quality table. At 16 lanes Yosys estimates the same 22 hard multipliers as for 8 bits, and 52 more LUTs. |
| Residual stream | 16-bit, one power-of-two scale | It is only added to, so a single scale is enough. |
| Sums | 32-bit | Proved safe for 1,024 terms. The proof also shows that 30 bits would do. |
| Scores | units of log2, 8 fraction bits | The softmax exponential becomes a table of 256 entries and a right shift. |
| Rotation angle | 24-bit fraction of a full turn | Overflow is a whole turn, so it is harmless. |

All scales are fixed when the weights are exported. They end up inside one 16-bit multiplier and one shift per row.

## Decisions

**One kind of array operation.** A matrix product, the attention scores and the weighted sum of values are all "N bytes times one shared number, add to N sums". So one array of N lanes does everything, and there is no adder tree. The price is that keys and values need different memory layouts. A key word holds one channel of N neighbouring positions. A value word holds N neighbouring channels of one position.

**Scales travel with the weights.** Each tile of N rows is followed by three more words that hold the N multipliers and shifts. The chip needs no second memory port for them and no table that grows with the model.

**Softmax without its own pass.** The exponential is computed while the weighted sum runs, and the sum of the exponentials is collected on the way. The division then happens once, at the end, because the reciprocal is just another requantisation factor. ITA (Islamoglu et al., 2023) also avoids separate softmax passes, but it normalises each weight before the multiplication. Dividing afterwards keeps the largest weight at full scale, so no precision is lost when many keys share the attention.

**Rotation on the way out.** Queries and keys leave the array one value per cycle. The rotary unit sits on that path and turns each pair as it passes. It delays each instruction by a few cycles and needs no pass of its own. The angle comes from multiplying the position by a constant, as in a radio oscillator, so there is no table per position.

**GELU as a small correction.** GELU equals `max(x, 0)` minus a small even bump that vanishes past 4. So the table covers only 0 to 4 and its 512 entries need nine bits each.

**One table for embedding and output.** The model ties the two matrices, so the chip stores one. The output scale is chosen to differ from the embedding scale by a power of two. Then one factor per token serves both uses.

**A prefetcher that reads the program.** The order of weight reads is fixed by the program. A second program counter walks ahead and requests bursts before they are needed. It hides the latency, but bursts are long, so in simulation it saves the 3.4M model only 0.6% at 40 cycles of latency. I would leave it out next time.

**Rounding with the bit that falls off.** Adding half before a shift needs a second shifter and a 50-bit carry chain, and nextpnr reported that as the slowest path on the iCE40. Shifting first and adding the last dropped bit gives the same number. SymbiYosys proves the two are equal for every 49-bit input and every shift.

**No read-write collisions, checked.** The buffers are declared free of same-address collisions, which lets synthesis remove the bypass logic. In simulation such a read returns unknown bits, so a broken promise would show up in the logits.

## The memory model

Weights sit outside the chip. `sim/wmem_model.sv` accepts burst requests, waits, then sends one word per cycle, with optional gaps and refresh pauses. The defaults (40 cycles to the first word, 30 cycles of silence every 780) are my assumption of what DRAM looks like to a 100 MHz design. They are not taken from a board. The width sweep also has a memory with a fixed 16 bytes per cycle, because a wide array is pointless if the weights cannot arrive.

## Alternatives I did not take

- **8-bit activations everywhere.** Smaller buffers, and the usual choice. The quality table shows the cost.
- **A systolic array.** Better clock speed at large sizes. It is harder to keep busy with one token at a time, and small models give it nothing to stream.
- **Weights on the chip.** Fast, but 3.4 MB does not fit the devices the free tools support.
- **High-level synthesis.** Less work. I wanted to see every cycle.

## With more time

1. A second requantiser. One value per cycle limits very wide arrays on short vectors.
2. RMSNorm on the array instead of one element per cycle. It is the largest serial part at 64 lanes.
3. 4-bit weights. The sibling repository measured a small loss for them, and they would halve the memory traffic, which is the real limit.
4. A board with real DRAM. Until then the memory numbers remain assumptions.
