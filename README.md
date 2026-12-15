<div align="center">

# GenesisGeo

**Neuro-Symbolic Geometry Theorem Proving at Olympiad Level**

[![Paper](https://img.shields.io/badge/arXiv-2509.21896-b31b1b.svg)](https://arxiv.org/abs/2509.21896) [![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE) [![Model](https://img.shields.io/badge/🤗_Model-GenesisGeo--2B-blue.svg)](https://huggingface.co/ZJUVAI/GenesisGeo-2B)

</div>

## Overview

GenesisGeo is a neuro-symbolic system that proves geometry theorems by combining a symbolic deduction engine (DDAR) with a vision-language model. It uses rendered diagrams and formal problem statements to propose auxiliary constructions, then resumes symbolic deduction to check whether they prove the goal.

**Highlights:**

- Synthetic data generation pipeline producing **1 million** multimodal geometry problems with diagrams and machine-checkable proof traces
- Enhanced DDAR engine with **~1050x** speedup over the AlphaGeometry engine
- Neuro-symbolic prover fine-tuned from **Qwen3-VL-2B**

## Results

| Variant | IMO-30 | IMO-95 | HAGeo-409 |
|---------|-------:|-------:|----------:|
| Text | 28/30 | 59/95 | 270/409 |
| Vision + Text | **29/30** | 63/95 | 278/409 |
| Rule Discovery *(Experimental)*† | **29/30** | **67/95** | **293/409** |

Paper-reported results (`Text`, `Vision + Text`) use a 32 × 512 × 4 search budget and a 60-minute time limit per problem.

† **Experimental (work in progress):** Pure-CPU symbolic deduction with automatically discovered rules under a 10-minute per-problem limit. Median solve times are **0.7s** (IMO-30), **5.6s** (IMO-95), and **2.6s** (HAGeo-409) on a single CPU core per problem.

### Symbolic Engine performance on IMO-30

The table shows mean times for the 10 problems. The final row sums the mean times
and speedups relative to AlphaGeometry.

| IMO-30 problem | AlphaGeometry DDAR | Newclid C++ (Yuclid) | GenesisGeo C++ DDAR (PGO) |
|---|---:|---:|---:|
| 2003 P4 | 32.427 s | 188.59 ms | 12.66 ms |
| 2013 P4 | 16.023 s | 87.18 ms | 6.61 ms |
| 2015 P4 | 28.299 s | 298.21 ms | 15.50 ms |
| 2010 P4 | 13.321 s | 85.17 ms | 7.46 ms |
| 2002 P2a | 16.051 s | 100.45 ms | 11.43 ms |
| 2000 P1 | 19.591 s | 170.07 ms | 17.71 ms |
| 2005 P5 | 15.975 s | 177.11 ms | 15.14 ms |
| 2012 P1 | 22.734 s | 178.32 ms | 36.78 ms |
| 2016 P1 | 47.596 s | 1,020.74 ms | 79.96 ms |
| 2022 P4 | 3.943 s | 40.85 ms | 2.69 ms |
| **Total** | **215.960 s (1.00×)** | **2.347 s (92.03×)** | **0.206 s (1,048.72×)** |

## Setup

```bash
git clone https://github.com/ZJUVAI/GenesisGeo.git
cd GenesisGeo
uv venv
source .venv/bin/activate
uv sync --extra full
```

`uv sync --extra full` builds DDAR in Release mode by default. To rebuild
with profile-guided optimization (PGO) using GCC, run:

```bash
PGO=1 uv sync --extra full --reinstall-package newclid
```

## Data Generation

Generate synthetic geometry problems with proof traces and diagrams:

```bash
python src/newclid/generation/pipeline.py \
  --n_clauses 10 \
  --n_samples 1000000 \
  --n_threads 20 \
  --aux_only 2 \
  --img 3 \
  --seed_cache
```

### General Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--n_clauses` | `15` | Max number of construction clauses per problem |
| `--n_samples` | `10000` | Total number of problems to generate |
| `--n_threads` | `10` | Number of parallel Ray workers |
| `--timeout` | `3600` | Per-task timeout in seconds |
| `--max_level` | `500` | Maximum DDAR search depth |
| `--base_seed` | `42` | Base random seed for generation |
| `--log_level` | `info` | Logging level (`debug`, `info`, `warning`, `error`) |
| `--construction_config` | `None` | Path to JSON config for construction sets and sampler steps |
| `--seed_cache` | `off` | Enable seed cache to skip seeds without real auxiliary points |

### Auxiliary Point Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--add_auxiliary` / `--no-add_auxiliary` | `enabled` | Whether to add auxiliary points during generation |
| `--max_auxiliary_points` | `2` | Maximum auxiliary points per problem |
| `--aux_only` | `0` | Data filter: `0` = all, `1` = include non-aux at 0.1 prob, `2` = aux-only |

### Output Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--dir` | `./datasets` | Output directory |
| `--img` | `0` | Image mode: `0` = none, `1` = annotated only, `2` = unannotated only, `3` = both |
| `--direct_png` / `--no-direct_png` | `enabled` | Save PNG directly or keep the legacy `svg -> png` pipeline |
| `--img_pixels` | `512` | Output image width in pixels |
| `--prune` / `--no-prune` | `enabled` | Prune clauses to keep only the deepest clause chain |
| `--remove_coords` | `off` | Remove coordinate information from output |
| `--clear` | `off` | Clear old dataset files before generation |

## Training

### Text SFT

```bash
bash scripts/train_lm.sh
```

### VLM SFT

```bash
bash scripts/train_vlm.sh
```

> **Note:** Update dataset paths, checkpoint directories, output paths, and `CUDA_VISIBLE_DEVICES` in the scripts before running.

## Evaluation

Start a vLLM OpenAI-compatible server for the checkpoint first:

```bash
python scripts/launch_vllm_server.py \
  --model_name /path/to/checkpoint \
  --host 127.0.0.1 \
  --port 8000 \
  --gpu_ids 0,1,2,3
```

### Qwen3-VL (Text)

```bash
python scripts/evaluation.py \
  --agent qwen3_vl_text \
  --problems_path benchmarks/dev_imo.txt \
  --vllm_base_url http://127.0.0.1:8000 \
  --decoding_size 32 \
  --beam_size 512 \
  --search_depth 4 \
  --ray_num_cpus 40 \
  --timeout 3600
```

The `qwen3_text` agent supports `--think true` to start with `<think>` and extract the generated `<aux>` block instead of forcing the next point name. The Qwen3-VL agents start directly from `<aux>` for Qwen3-VL-Instruct checkpoints.

### Qwen3-VL (Vision + Text)

```bash
python scripts/evaluation.py \
  --agent qwen3_vl \
  --problems_path benchmarks/imo_95.txt \
  --vllm_base_url http://127.0.0.1:8000 \
  --decoding_size 32 \
  --beam_size 512 \
  --search_depth 4 \
  --ray_num_cpus 40 \
  --timeout 3600
```

### Benchmarks

| File | Description |
|------|-------------|
| `benchmarks/imo_30.txt` | IMO-30 (30 problems) |
| `benchmarks/imo_95.txt` | IMO-95 (95 problems) |
| `benchmarks/hageo_409.txt` | HAGeo-409 (409 problems) |
| `benchmarks/jgex_231.txt` | JGEX-AG-231 (231 problems) |
| `benchmarks/dev_imo.txt` | Small IMO development subset |
| `benchmarks/dev_jgex.txt` | Small JGEX development subset |
| `benchmarks/examples.txt` | Mixed example and debugging problems |
| `benchmarks/larger_imo_eval.txt` | Extended IMO-style evaluation set |
| `benchmarks/testing_minimal_rules.txt` | Minimal regression checks for individual rules |

### Rule discovery

```bash
# Discover and compress rules from generated proofs.
python -m newclid.discovery_experimental --input generated.jsonl --output results/discovered

# Sort the benchmark by descending construction point count.
python scripts/sort_benchmark.py benchmarks/imo_30.txt results/imo_30_sorted.txt

# Compare DDAR with and without the discovered rules.
python scripts/evaluation_symbolic.py --suite results/imo_30_sorted.txt 30 \
  --additions results/discovered/rules_discovered.txt --output results/symbolic_eval
```

## Project Structure

```
GenesisGeo/
├── src/newclid/                    # Main source code
│   ├── __main__.py                 # CLI entry point
│   ├── api.py                      # GeometricSolver interface
│   ├── proof.py                    # Proof state management
│   ├── agent/                      # Reasoning agents
│   │   ├── ddarn.py                # DDAR symbolic engine
│   │   ├── base.py                 # Shared neural-guided search logic
│   │   └── vllm.py                 # vLLM text and vision-language agents
│   ├── evaluation/                 # vLLM evaluation runtime and trace helpers
│   │   ├── search_runtime.py       # Search DSL, DDAR tasks, beam utilities
│   │   └── search_trace.py         # Evaluation trace recording
│   ├── generation/                 # Data generation pipeline
│   │   ├── pipeline.py             # ProblemPipeline orchestrator
│   │   ├── sampler.py              # Geometry construction sampling
│   │   ├── worker.py               # Per-problem processing
│   │   ├── writer.py               # Data writing & image rendering
│   │   ├── filter.py               # Goal filtering
│   │   ├── point_naming.py         # Point naming management
│   │   ├── constructions.py        # Construction type constants
│   │   ├── statistics.py           # Generation statistics
│   │   └── auxiliary/              # Auxiliary point discovery
│   ├── DDAR/                       # C++ symbolic engine
│   ├── dependencies/               # Dependency graph management
│   ├── formulations/               # Problem representations
│   ├── numerical/                  # Numerical geometry
│   ├── algebraic_reasoning/        # Algebraic reasoning
│   ├── predicates/                 # Geometry predicates
│   └── proof_scout/                # Theorem discovery and rule reduction
├── scripts/                        # Training, evaluation, and data utilities
│   ├── train_lm.sh                 # Text SFT training
│   ├── train_vlm.sh                # VLM SFT training
│   ├── launch_vllm_server.py       # Managed vLLM gateway launcher
│   └── evaluation.py               # vLLM evaluation CLI
├── tests/                          # Test suite
├── benchmarks/                     # Benchmark problem sets
└── docs/                           # Documentation
```

## Acknowledgements

- [AlphaGeometry](https://github.com/google-deepmind/alphageometry) — the original neuro-symbolic geometry prover
- [Newclid](https://arxiv.org/abs/2411.11938) — the DDAR symbolic engine
- [Qwen](https://github.com/QwenLM) — base language models
- [ms-swift](https://github.com/modelscope/ms-swift) — training framework

## Citation

```bibtex
@article{zhu2025genesisgeo,
  title={GenesisGeo: Technical Report},
  author={Zhu, Minfeng and Wang, Zi and Ji, Sizhe and Du, Zhengtong and Tai, Shengqiang and Ke, Junming and Deng, Xiao and Yin, Zanlang and Huang, Xiuqi and Wang, Heyu and Chen, Wei},
  journal={arXiv preprint arXiv:2509.21896},
  year={2025}
}
```
