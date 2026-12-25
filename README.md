# gpt-on-a-chip

A processor design, written in SystemVerilog, that runs the small GPT I trained from scratch in [gpt-from-scratch-toolcalling](https://github.com/alpeshrocks/gpt-from-scratch-toolcalling), checked bit for bit against an integer model in Python.

```text
Prompt           Once upon a time, there was a little girl named
Simulated chip   ... Lily. She loved to play outside in the sunshine. One day, she saw a big, scary dog.
Golden model     ... Lily. She loved to play outside in the sunshine. One day, she saw a big, scary dog.
Logits compared  286,720, different: 0
```

No physical FPGA or chip was used. Cycle counts come from a simulator, and sizes and clock speeds are estimates by free synthesis tools. The only speed measured on real hardware is the laptop's.

## What I found

In simulation, the chip and the golden model agree on every logit. The tiny model ran the same 128 held-out tokens three times at each of five array widths, twice with random bits in every register at power-up. The 3.4M model ran at two widths, on 512 tokens of held-out text. I repeated that last run and got identical results.

<!-- results:exactness -->
| Parameters | Lanes | Tokens | Logits compared | Different | Simulated cycles |
| --- | --- | --- | --- | --- | --- |
| 130,368 | 4 | 384 | 190,464 | 0 | 14,852,898 |
| 130,368 | 8 | 384 | 190,464 | 0 | 7,684,350 |
| 130,368 | 16 | 384 | 190,464 | 0 | 4,139,520 |
| 130,368 | 32 | 384 | 190,464 | 0 | 2,460,150 |
| 130,368 | 64 | 384 | 190,464 | 0 | 1,773,018 |
| 3,443,136 | 64 | 512 | 2,097,152 | 0 | 39,631,424 |
| 3,443,136 | 16 | 512 | 2,097,152 | 0 | 130,100,384 |
<!-- end -->

Going from floating point to integers costs little (computed in Python). With the 12-bit activations the chip uses, the loss of the 3.4M model rises by 0.0006, from 2.1156, and it picks the same next token as the original 98.86% of the time. Plain 8-bit activations cost about ten times more loss, and 10 bits would have done almost as well as 12. "Float" is my NumPy version of the original model.

<!-- results:quality_large -->
**3,443,136 parameters**, 32,768 tokens in 128 windows; TinyStories validation slice, stories 60 onwards.

| Numbers | Loss | Loss increase (95%) | Same next token (95%) |
| --- | --- | --- | --- |
| float | 2.1156 | - | - |
| 8-bit weights, float activations | 2.1158 | +0.0003 (+0.0000 to +0.0005) | 99.33% (99.24 to 99.42) |
| 8-bit activations | 2.1215 | +0.0059 (+0.0046 to +0.0072) | 95.52% (95.29 to 95.74) |
| 10-bit activations | 2.1163 | +0.0007 (+0.0002 to +0.0012) | 98.46% (98.32 to 98.59) |
| 12-bit activations | 2.1161 | +0.0006 (+0.0002 to +0.0009) | 98.86% (98.74 to 98.97) |
| 14-bit activations | 2.1161 | +0.0006 (+0.0002 to +0.0009) | 98.86% (98.74 to 98.99) |
| 16-bit activations | 2.1161 | +0.0006 (+0.0002 to +0.0009) | 98.91% (98.78 to 99.03) |
<!-- end -->

Memory sets the speed (simulated). With 16 bytes of weights per cycle, 64 lanes are only 3% faster than 16. Every weight is used once per token, so the chip can only go as fast as the weights arrive. These are cycle counts, not times.

![Simulated cycles per token against array width](docs/memory-limit.svg)

<!-- results:widths_large -->
**3,443,136 parameters**, token 128 of the context: cycles, and the share of multiplier slots that did useful work.

| Lanes | ideal | DRAM-like, N bytes per cycle | DRAM-like, 16 bytes per cycle |
| --- | --- | --- | --- |
| 8 | 480,957 (97%) | 498,405 (94%) | 498,405 (94%) |
| 16 | 245,021 (95%) | 253,807 (92%) | 253,807 (92%) |
| 32 | 128,829 (91%) | 133,183 (88%) | 246,266 (47%) |
| 64 | 75,131 (78%) | 77,214 (76%) | 246,412 (24%) |
<!-- end -->

The laptop is faster. This table shows what plain NumPy reached on an Apple M3. The machine was shared with other jobs, and the repeat shows how much that matters. I use the faster run, because it is the harder one to beat.

<!-- results:laptop -->
| Model | Run | Tokens per second, measured | Load average |
| --- | --- | --- | --- |
| large | used below | 2,713 | 2.5 |
| large | repeat on a busy machine | 1,481 | 13.1 |
| tiny | used below | 13,622 | 2.5 |
| tiny | repeat on a busy machine | 11,982 | 13.1 |
<!-- end -->

The next table is arithmetic: it combines simulated cycles with the laptop speed. The only clock estimate I have is for the smallest core, and at that clock the chip would be far slower than the laptop. The table also assumes that the memory delivers one byte per lane in every cycle, which I have not shown on any device.

<!-- results:speed -->
| Core | Cycles per token, simulated | Clock to match laptop | At nextpnr's 25.4 MHz |
| --- | --- | --- | --- |
| tiny, 4 lanes | 38,552 | 525 MHz | 659 tokens/s, 21 times slower than the laptop |
| tiny, 16 lanes | 10,711 | 146 MHz | no clock estimate |
| large, 16 lanes | 253,807 | 689 MHz | no clock estimate |
| large, 64 lanes | 77,214 | 209 MHz | no clock estimate |
<!-- end -->

On paper, the core fits a very small FPGA (estimated by nextpnr, no device used). With four lanes and the tiny model it places and routes on an iCE40 UP5K. The weights stay outside, and the package has far fewer pins than the weight memory needs, so this is a size and timing estimate and not a usable board design. I have no power estimate.

<!-- results:placement -->
| iCE40 UP5K, sg48, 4 lanes | Used | Available |
| --- | --- | --- |
| logic cells | 4852 | 5280 |
| multipliers | 8 | 8 |
| block rams | 26 | 30 |
| large rams | 4 | 4 |

nextpnr clock estimate over 5 seeds: 25.3 to 26.1 MHz, median 25.4 MHz.
<!-- end -->

My end-to-end test was weaker than I thought (simulated). I put 14 faults into the hardware on purpose, and runs with real weights missed 5 of them; see [below](#planted-faults).

The prefetcher was mostly wasted effort for the large model (simulated). It hides the memory latency, but weight bursts are thousands of words long, so there is little to hide. At 40 cycles of latency, switching it off costs the 3.4M model 0.6% more cycles and the tiny one 5.3%.

The cycle split per operation, Yosys size estimates for larger FPGAs and all other tables are in [results/RESULTS.md](results/RESULTS.md).

## Quick start

You need [uv](https://docs.astral.sh/uv/) and [Verilator](https://verilator.org). The other tests also use Icarus Verilog, Yosys and SymbiYosys, and skip without them.

```bash
make setup
make demo     # text from the simulated chip next to the golden model's text
make check    # lint, types, tests, block benches, proofs
```

The tiny model is stored here (136 KB of weights). The 3.4M model is not. If the sibling repository with its checkpoint sits next to this one:

```bash
make export-large
uv run gptchip demo --model large --lanes 64 --prompt "Once upon a time" --tokens 60
make results  # every measured number
```

## How it works

```mermaid
flowchart LR
    M[(Weight memory<br/>outside the chip)] --> F[FIFO]
    P[Program] --> S[Sequencer]
    P --> W[Prefetcher] --> M
    S --> A
    F --> A[N lanes<br/>8 x 12 bit multiply-add]
    K[(Keys and values)] --> A
    A --> R[Requantiser]
    R --> T[Add, GELU<br/>or rotate]
    T --> V[(Vector buffers)]
    T --> K
    V --> A
    T --> L[Logits, best token]
```

One array does all the matrix work. Each lane multiplies its own byte by one shared number and adds, which covers matrix products, attention scores and the weighted sum of values. The scales travel with the weights: after every block of rows come the factors that turn 32-bit sums back into small integers.

Softmax has no pass of its own. The exponential runs during the weighted sum, and the division happens once at the end, inside the requantiser. Rotary embedding needs no pass either, because queries and keys are rotated on their way to memory.

The model is a program. A Python assembler lays out the weights and writes about 20 instructions per layer, and both models run on the same hardware source.

[DESIGN.md](DESIGN.md) explains the number formats and the choices behind them.

## How it was tested

- The float version of the golden model matches the sibling's PyTorch code to within 0.00002 per logit on a small random model. The integer version is what the hardware must reproduce.
- Nine units and the memory model run alone in Icarus Verilog on random and extreme inputs. Icarus tracks unknown bits, so it notices values that are read before they are written.
- The whole chip runs text in Verilator with slow, bursty and refreshing memory. Timing changes the cycle count and never a bit.
- After synthesis, the iCE40 netlist from Yosys gives the same logits as the source, for 64 tokens of the tiny model.
- Bit widths were chosen on the first 60 stories of the validation slice, and the quality table uses only later stories.

### What the proofs cover

SymbiYosys proves three things, for all inputs and for any length of run:

- A 32-bit sum never overflows within 1,024 products. The proof assumes that limit. The assembler refuses models that would break it, but no hardware enforces it.
- The weight FIFO never loses, changes, repeats or reorders a word. This was checked with 16-bit words at the depth the core uses.
- My rounding shortcut equals the textbook form for every 49-bit input and every shift from 0 to 48.

They do not prove the chip as a whole. The control logic, the softmax, the rotary unit, the normalisation and the memories are only tested, and nothing is proved about freedom from deadlock, about timing, or about the netlist after synthesis.

### Planted faults

| Test | Faults caught |
| --- | --- |
| Block tests | 9 of the 9 faults that sit in a block with its own test |
| Whole chip, real weights | 9 of 14 |
| Whole chip, stress weights | 14 of 14 |

Real weights missed ignored saturation, an 8-bit limit off by one, a GELU error beyond 4, a wrapping residual sum, and ties going to the wrong token, because real activations never reach those limits. I wrote the stress weights after seeing these misses, so 14 of 14 is not an independent score. I also chose the faults myself, and none sits in the address generator, the prefetcher or the sequencer.

## Limits and failures

- There is no board. The memory timing (40 cycles latency, refresh pauses) is my assumption, and the weight memory is a simulation model.
- The laptop speed varied by almost half between two runs, depending on other load. The file of the faster run does not record its limit of 4 threads; the repeat does.
- It handles one token at a time with greedy choice only, and the context cannot slide. The chip stops when its key-value memory is full.
- It needs heads of 32 channels, RMSNorm, rotary positions and tied embeddings. That fits my models, but it is not a general accelerator.
- At 64 lanes the tiny model keeps under half of the multipliers busy. Normalisation handles one number per cycle, and one attention head fills only half the array.
- The address generator and the prefetcher have no bench of their own. Only the whole-chip runs test them.
- The tiny model was overtrained on 14 short stories, so its text is broken with or without the chip. Its held-out sample is two stories.
- Sizes for Xilinx parts are Yosys estimates. I did not run the vendor tools, and I have no clock estimate for any core wider than four lanes.
- My first version of the design did not fit the iCE40. The multipliers for normalisation now share one unit, and a serial adder replaced an address multiplier.

## Credits

- The model, tokenizer and tiny corpus come from my own [gpt-from-scratch-toolcalling](https://github.com/alpeshrocks/gpt-from-scratch-toolcalling) (MIT). `src/gptchip/tokenizer.py` is copied from it.
- [llama2.c-260k-rtl-fpga](https://github.com/wupd1122/llama2.c-260k-rtl-fpga) runs a 260K model in Verilog on a real VU9P board, which this project does not do. Its README reports 235,704 LUTs and 188 DSPs. My size estimates are far lower, but my core leaves the weights outside and has no board interface, so the numbers do not compare directly.
- [tiny-npu](https://github.com/Leonui/tiny-npu) runs GPT-2 and LLaMA-family weights on a 16 x 16 systolic array in Verilator, and also checks logits bit for bit.
- [openTPU](https://github.com/FeSens/openTPU) (Apache-2.0) is far more complete, with a compiler, larger models and measured speed on real cards. This project uses its rule that the simulator is the specification and the hardware must match it exactly.
- [TALOS-V2](https://github.com/Luthiraa/TALOS-V2) puts a 4,192 parameter GPT on a real FPGA. Alex Cheema's [benchmark](https://github.com/AlexCheema/talos-vs-macbook) of it against a laptop is why the laptop tables are here.
- ITA, [Islamoglu et al. 2023](https://arxiv.org/abs/2307.03493), for softmax without a separate pass, and I-BERT, [Kim et al. 2021](https://arxiv.org/abs/2101.01321), for integer-only transformers.
- No code was copied from these projects. The first two had no licence file when I looked, so I used their READMEs for ideas and comparison only.
- Built with Verilator, Icarus Verilog, Yosys, nextpnr and SymbiYosys. The large model was trained on TinyStories (Eldan and Li, 2023).
