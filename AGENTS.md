# GenesisGeo Repository Conventions

## Core Layout & Entry Points

- Solver & C++ DDAR: `src/newclid/api.py`, `src/newclid/proof.py`, `src/newclid/DDAR/`, `src/newclid/agent/`
- Data generation: `src/newclid/generation/pipeline.py` (`sampler.py`, `worker.py`, `writer.py`)
- Rule discovery: `src/newclid/discovery_experimental/` (extraction, algebraic certification, Tier-1 compression, `aux_rules/`)
- Training & evaluation: `scripts/train_pipeline.py`, `scripts/train_lm.sh`, `scripts/evaluation.py`, `scripts/evaluation_symbolic.py`
- Benchmarks & outputs: `benchmarks/` (standard problem sets & 2-line JGEX solutions), `runs/` (experiment artifacts), `results/` (eval outputs)

## Data Formats

- `fl_problem`: `<constructions> ? <goal>`, clauses separated by `;`, multiple predicates in one clause separated by `,` (e.g. `coll`, `perp`, `cyclic`, `eqangle`, `eqratio`).
- `llm_input_renamed`: `<problem> <point> : <predicate> <args> [id] ; ... ? <goal> </problem>`.
- `llm_output_renamed`: `<proof> <conclusion> [id] <rule> [<dep_id>] ; ... </proof>`.

## Pre-Commit CI Checks (Required Before Every Commit / Push)

GitHub Actions CI (`.github/workflows/ci.yml`) runs with `uv sync --extra dev`. Always verify locally before committing or pushing:

```bash
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/
uv run python -m pytest tests/ -x -m "not slow" --tb=short -q
```

- **Optional dependency isolation**: CI does NOT install the `discovery` extra (`sympy`, `python-flint`). Any test that directly or transitively imports `sympy` or `flint` must guard with `pytest.importorskip("sympy")` / `pytest.importorskip("flint")` so collection and execution pass under `--extra dev`.
- **C++ changes**: Rebuild and reinstall the extension after editing `src/newclid/DDAR/` before running `pytest`.
- **Clean repo**: Never commit `runs/`, `results/`, secrets, or unverified temporary scripts/problem sets. Keep commits modular by component.

## Training & Evaluation Conventions

- Orchestrate training and evaluation via `scripts/train_pipeline.py`; never modify shared datasets or `datasets/seed_cache.jsonl`.
- Do not mix `benchmarks/imo-dev.txt` (20 problems) with legacy 30-problem CSVs. Use `template=qwen3` for Qwen and `template=llama` (with matching `chat_template.jinja`) for SmolLM2.
- Verify `/v1/models` returns the expected served checkpoint before running evals; keep full CSVs, logs, and summaries; report multi-run statistics for non-deterministic sampling rather than single-best scores.

## Long-Running Tasks

- Do not poll process status in `ps` / `top` / `sleep` loops.
- Wait synchronously or via `wait PID`, and report results once the task finishes.
