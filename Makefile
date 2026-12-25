.PHONY: setup lint typecheck test check demo export export-large tables formal results

# NumPy obeys the first on macOS (Accelerate) and the second elsewhere (OpenBLAS).
export VECLIB_MAXIMUM_THREADS ?= 4
export OPENBLAS_NUM_THREADS ?= 4

setup:  ## install the Python packages
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:  ## tests whose simulator or prover is missing are skipped
	uv run pytest

check: lint typecheck test

demo:  ## text from the simulated chip next to the golden model's text
	uv run gptchip demo

export:  ## rebuild weights/tiny.npz from the sibling checkpoint
	uv run gptchip export --model tiny

export-large:  ## write build/gpt3m4.npz from the sibling's 3.4M checkpoint
	uv run gptchip export --model large

tables:  ## rewrite the read-only tables in rtl/luts
	uv run gptchip tables

formal:
	uv run gptchip formal

results: export-large  ## every number in results/
	uv run gptchip formal
	uv run gptchip exact --model tiny
	uv run gptchip exact --model large --lanes 64 16 --windows 2
	uv run gptchip quality --windows 128
	uv run gptchip cycles
	uv run gptchip cpu
	uv run gptchip cpu --repeat
	uv run gptchip mutants
	uv run gptchip resources
	uv run gptchip place --seeds 5
	uv run gptchip crosscheck
	uv run gptchip report
