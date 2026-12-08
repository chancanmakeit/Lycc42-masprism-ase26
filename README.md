# MASPrism: Lightweight Failure Attribution for Multi-Agent Systems Using Prefill-Stage Signals

> This repository is an ASE 2026 artifact package for MASPrism. It contains runnable code, scripts, paper figures, result tables, and sanitized raw output evidence. It does not redistribute raw benchmark data, model weights, or historical experiment outputs.

## Abstract

Failure attribution in LLM-based multi-agent systems aims to identify the steps that contribute to a failed execution. This task remains difficult because a single execution can contain many agent actions and tool calls, failure evidence can appear many steps after the original mistake, and existing methods often rely on costly agent workflows, replay, or training on synthetic failure logs. To address these challenges, we propose MASPrism, a lightweight framework that performs failure attribution using prefill-stage signals from a small language model (SLM).

MASPrism first extracts token-level negative log-likelihood and attention weights during a prefill pass to identify symptom-like steps and earlier candidate sources, without decoding. It then reconstructs a focused diagnostic prompt and performs a second prefill pass to rank failure-source candidates. Using Qwen3-0.6B as the SLM, MASPrism achieves the best performance on three of the four evaluated subsets on Who&When and TRAIL, improving Top-1 accuracy on Who&When-HC by 33.41% over the best baseline. On TRAIL, MASPrism outperforms strong proprietary LLMs, including Gemini-2.5-Pro, with up to 89.50% relative improvement. MASPrism processes each trace in 2.66 seconds on average, achieving a 6.69x speedup over the single-pass prompting baseline, without generating output tokens. These results suggest that using prefill-stage signals from an SLM is a practical and low-cost way to support failure attribution in long multi-agent execution logs.

## Overview

![MASPrism overview](figures/overview.png)

MASPrism addresses failure attribution in long multi-agent traces, where each trace consists of a sequence of agent steps. Given such a trace, the pipeline aggregates LLM-internal signals from the prefill pass output, namely NLL and attention weights, at the step level. It uses these signals to screen and rank the earlier steps that likely caused the failure and link them to the symptom steps where the errors manifest. MASPrism performs this process without the decode phase, relying entirely on two prefill passes of the same SLM.

**Filtering** narrows the search space for diagnosis by identifying symptom steps and candidate failure sources. It reconstructs the trace into a compact prompt by retaining only a fixed-length prefix of each step, which removes redundant details while preserving high-level behavior. From the prefill pass output of this prompt, the framework aggregates NLL at the step level to identify symptom steps and uses attention weights to select the earlier steps that likely caused the failure.

**Diagnosis** performs the final attribution by focusing on the regions identified during filtering. It first rebuilds the trace into a new prompt where the symptom and candidate steps are restored to their full content, while all other steps are reduced to brief prefixes. Because these key steps now retain their full content, the NLL and attention signals recomputed from a second prefill pass carry richer information than those from filtering. For each symptom, diagnosis scores every earlier step by combining the attention the symptom places on it with the NLL contrast between the two steps. It then aggregates and ranks these scores across all symptoms to produce a final ordered list of candidate failure sources, linking each candidate to its associated symptoms.

## Features

- **Generation-free diagnosis**: uses prefill-time NLL and attention signals, with zero output tokens in the core pipeline.
- **Two-stage long-trace handling**: combines step-level truncation with selective prompt restoration to avoid processing the full raw trace at diagnosis time.
- **Diverse benchmark coverage**: evaluates single-root-cause attribution on Who&When and multi-location error-span recovery on TRAIL.

## Artifact Scope

Included:

- Core diagnosis engine: `masprism.py`
- Trace compressor: `masprism_compressor.py`
- TRAIL runner: `runners/trail_runner.py`
- TRAIL metric wrapper: `runners/calculate_scores.py`
- Data availability statement: `DATA_AVAILABILITY.md`
- Dataset layout documentation: `data/README.md`
- Split-scope documentation: `data/splits/README.md`
- Paper-table-level result files: `results/paper_tables/`
- Sanitized raw result evidence: `results/raw_outputs_sanitized/`
- Baseline availability notes: `baselines/README.md`
- License: `LICENSE`

Not included:

- Raw Who&When or TRAIL benchmark files
- Model weights
- Historical experiment outputs, sweep logs, private server scripts, or machine-local paths

## Repository Layout

```text
.
+-- DATA_AVAILABILITY.md
+-- baselines/
+-- data/
+|   +-- README.md
+|   +-- splits/
+|       +-- README.md
+-- figures/
|   +-- overview.png
|   +-- rq2_attention_main_hc_ag.png
+-- results/
+|   +-- paper_tables/
+|   +-- raw_outputs_sanitized/
+-- runners/
+-- scripts/
+-- masprism.py
+-- masprism_compressor.py
+-- requirements.txt
```

## External Resources

The artifact does not redistribute datasets or model weights. Download them from the official sources below.

### Models

| Model | Provider | URL |
| --- | --- | --- |
| Qwen3-0.6B | Hugging Face | https://huggingface.co/Qwen/Qwen3-0.6B |
| Qwen3-1.7B | Hugging Face | https://huggingface.co/Qwen/Qwen3-1.7B |
| Llama-3.2-1B | ModelScope | https://modelscope.cn/models/LLM-Research/Llama-3.2-1B |
| Llama-3.2-3B | ModelScope | https://modelscope.cn/models/LLM-Research/Llama-3.2-3B |

### Datasets

| Dataset | Source |
| --- | --- |
| Who&When | https://github.com/ag2ai/Agents_Failure_Attribution/tree/main |
| TRAIL | https://github.com/patronus-ai/trail-benchmark |

## Datasets

MASPrism is evaluated on two complementary benchmarks.

| Benchmark | Task | Metric used in the paper | Data contract |
| --- | --- | --- | --- |
| Who&When HC | Root-cause step identification on longer hand-crafted traces | Top-1 accuracy only | Set `WHO_WHEN_DIR` to a local copy from the official source |
| Who&When AG | Root-cause step identification on algorithm-generated traces | Top-1 accuracy only | Set `WHO_WHEN_DIR` to a local copy from the official source |
| TRAIL GAIA | Multi-location error span localization | Location Accuracy | Set `TRAIL_ROOT` to a local TRAIL benchmark checkout |
| TRAIL SWE-bench | Multi-location error span localization | Location Accuracy | Set `TRAIL_ROOT` to a local TRAIL benchmark checkout |

The artifact intentionally does not redistribute raw benchmark data.

## Getting Started

### Requirements

- Python 3.9 or later
- PyTorch-compatible environment for local model inference
- Dependencies listed in `requirements.txt`
- A Hugging Face model id for Qwen or a local model directory passed through `MODEL_PATH`; Llama checkpoints should be downloaded from ModelScope and supplied as local directories.

Paper experiments were run with the following hardware/software environment:

| Component | Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5090 |
| Driver | 580.76.05 |
| CUDA Toolkit | 12.8 |
| PyTorch | 2.7.0+cu128 |
| PyTorch CUDA | 12.8 |

Install dependencies in a clean environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Quick Start: TRAIL

```bash
MODEL_PATH=Qwen/Qwen3-0.6B \
TRAIL_ROOT=/path/to/trail-benchmark-main \
./scripts/run_trail_main.sh
```

Default output:

```text
results/runs/trail_qwen06.json
```

### Quick Start: Who&When

```bash
MODEL_PATH=Qwen/Qwen3-0.6B \
WHO_WHEN_DIR=/path/to/WhoAndWhen \
./scripts/run_who_when_main.sh Hand-Crafted

MODEL_PATH=Qwen/Qwen3-0.6B \
WHO_WHEN_DIR=/path/to/WhoAndWhen \
./scripts/run_who_when_main.sh Algorithm-Generated
```

## Usage

### TRAIL Entrypoint

```bash
MODEL_PATH=<model-id-or-local-path> \
TRAIL_ROOT=<trail-root-containing-benchmarking> \
OUTPUT=<optional-output-json> \
./scripts/run_trail_main.sh
```

The wrapper runs the artifact TRAIL mainline and writes a JSON report at the path given by `OUTPUT`.

### Who&When Entrypoint

```bash
MODEL_PATH=<model-id-or-local-path> \
WHO_WHEN_DIR=<who-when-local-root> \
LIMIT=<optional-sample-limit> \
./scripts/run_who_when_main.sh Hand-Crafted
```

The subset argument must be `Hand-Crafted`, `Algorithm-Generated`, or `both`.

## Experiments Reproduction

The paper evaluates four research questions:

- **RQ1**: How effective is MASPrism in end-to-end trace diagnosis?
- **RQ2**: How valid is attention from symptom steps as a diagnostic signal for tracing failures to upstream source steps?
- **RQ3**: What are the individual contributions of the filtering and diagnosis stages to the overall performance of MASPrism?
- **RQ4**: How efficient is MASPrism, and how robust is its performance across different language models?

Recommended reproduction order:

1. Prepare Who&When and TRAIL according to the dataset contracts above.
2. Run the public entrypoints for Who&When and TRAIL.
3. Verify that Who&When Top-1 accuracy and TRAIL Location Accuracy are produced by the corresponding evaluation paths.
4. Compare generated metrics against the paper tables below.

## Experimental Results

The tables in this section transcribe the current paper evaluation section.

### RQ1: Effectiveness in End-to-End Diagnosis

Who&When reports Top-1 root-cause identification accuracy. TRAIL reports official Location Accuracy.

| Method | Model | HC Top-1 (%) | AG Top-1 (%) |
| --- | --- | ---: | ---: |
| **MASPrism** | Qwen3-0.6B | **27.59** | 36.51 |
| All-at-Once | GPT-4o | 3.51 | 13.53 |
| Step-by-Step | GPT-4o | 8.77 | 15.31 |
| Binary Search | GPT-4o | 6.90 | 16.59 |
| A2P | GLM-5.1 | 20.68 | **43.65** |
| AgenTracer | Qwen3-8B+RL | 20.68 | 37.30 |

| Method | Model | GAIA LocAcc | SWE-bench LocAcc |
| --- | --- | ---: | ---: |
| **MASPrism** | Qwen3-0.6B | **0.591** | **0.451** |
| TRAIL Prompted LLM Judge | OpenAI o3 | 0.535 | CLE |
| TRAIL Prompted LLM Judge | Claude-3.7-Sonnet | 0.204 | CLE |
| TRAIL Prompted LLM Judge | Gemini-2.5-Pro | 0.546 | 0.238 |

### RQ2: Signal Validity of Attention from Symptom Steps

![RQ2 attention analysis](figures/rq2_attention_main_hc_ag.png)

| Split | Comparison | n | Mean Delta (10^-3) | Median Delta (10^-3) | Win Rate | p-value |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| HC | GT source > GT neighbor | 191 | 5.24 | 1.92 | 0.686 | 1.90e-9 |
| HC | GT source > Random earlier | 189 | 5.15 | 1.81 | 0.640 | 9.82e-9 |
| AG | GT source > GT neighbor | 141 | 7.32 | 5.74 | 0.603 | 3.31e-5 |
| AG | GT source > Random earlier | 86 | 3.74 | 1.99 | 0.558 | 4.98e-2 |

### RQ3: Ablation of the Two-Stage Pipeline

| Variant | HC Top-1 (%) | AG Top-1 (%) | GAIA LocAcc | SWE LocAcc |
| --- | ---: | ---: | ---: | ---: |
| **MASPrism** | **27.59** | **36.51** | **0.591** | **0.451** |
| w/o Diagnosis | 5.17 | 33.33 | 0.511 | 0.381 |
| w/o Prompt Restoration | 5.17 | 35.71 | 0.575 | 0.397 |
| w/o Filtering | 6.90 | 33.33 | 0.222 | 0.384 |

### RQ4: Execution Efficiency and Performance Robustness across Language Models

Execution efficiency on Who&When-HC:

| Method | Model | Latency (s) | Input Tokens | Output Tokens |
| --- | --- | ---: | ---: | ---: |
| MASPrism | Qwen-0.6B | 2.66 | 7066 | 0 |
| A2P | GLM-5.1 | 17.82 | 17748 | 620 |

Model robustness across model families and scales:

| Model | Params | HC (#) | AG (#) | GAIA LocAcc | SWE-bench LocAcc |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 0.6B | 16 | 44 | 0.591 | 0.451 |
| Qwen3-1.7B | 1.7B | 13 | 42 | 0.621 | 0.482 |
| Llama-3.2-1B | 1B | 11 | 47 | 0.660 | 0.489 |
| Llama-3.2-3B | 3B | 12 | 50 | 0.643 | 0.512 |

## Output Structure

Generated runs include summary metrics, ranked candidate failure sources, symptom-step records, and TRAIL scorer outputs when available. Runtime outputs are written under `results/runs/` unless overridden by `OUTPUT`; this directory is intentionally excluded from the archived artifact by default.

## Release Hygiene Statement

This artifact is prepared for DOI-backed release. The package excludes private connection commands, private ports, credentials, machine-local absolute paths, raw benchmark traces, model weights, and unrelated historical sweep artifacts from the released materials.

## License

The MASPrism artifact code and included documentation/result tables are released under the MIT License. Raw benchmark data and model weights are not redistributed in this package and remain subject to the licenses and terms of their original providers.

## Data Availability Statement

The DOI package should contain this code, scripts, documentation, figures, dataset-layout instructions, baseline notes, paper-table-level result files, and sanitized raw output evidence. Raw benchmark data, model weights, and historical experiment outputs are not redistributed and must be obtained or regenerated from their original public sources.

`results/raw_outputs_sanitized/` contains sanitized per-sample or aggregate outputs sufficient to verify the paper tables and figures, while excluding raw benchmark traces, model weights, and unrelated historical sweep artifacts.
