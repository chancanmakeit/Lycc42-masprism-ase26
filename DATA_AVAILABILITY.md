# Data Availability Statement

The reproduction package for this paper will be archived with a DOI and includes the implementation of MASPrism, scripts for running the main experiments, documentation of the required dataset layouts, links to the original Who&When and TRAIL datasets, links to the model checkpoints used in our experiments, machine-readable result tables, and sanitized raw output evidence corresponding to the paper's main figures and tables.

We do not redistribute raw benchmark traces or model weights. Users should obtain them from their original sources according to their licenses:

- Who&When: https://github.com/ag2ai/Agents_Failure_Attribution/tree/main
- TRAIL: https://github.com/patronus-ai/trail-benchmark
- Qwen3-0.6B: https://huggingface.co/Qwen/Qwen3-0.6B
- Qwen3-1.7B: https://huggingface.co/Qwen/Qwen3-1.7B
- Llama-3.2-1B: https://modelscope.cn/models/LLM-Research/Llama-3.2-1B
- Llama-3.2-3B: https://modelscope.cn/models/LLM-Research/Llama-3.2-3B

## Included Materials

- Runnable MASPrism implementation and public wrapper scripts.
- Documentation for placing externally downloaded benchmark data.
- Documentation for benchmark split scope and evaluation contracts.
- Clean CSV files containing paper-table-level results.
- Sanitized per-sample or aggregate result evidence under `results/raw_outputs_sanitized/`.
- Baseline reproducibility notes that separate reproduced results from externally reported proprietary-model comparisons.

## Excluded Materials

- Raw Who&When traces.
- Raw TRAIL traces.
- Model checkpoint files.
- Historical experiment directories, sweep logs, machine-local outputs, private server scripts, private connection details, credentials, and local absolute paths.

These exclusions keep the artifact license-compliant and suitable for DOI-backed release while preserving the information needed to understand how the reported results were produced.

## Statement for Paper Submission

```latex
\section*{Data Availability Statement}
The reproduction package for this paper will be archived with a DOI and includes the implementation of MASPrism, scripts for running the main experiments, documentation of the required dataset layouts, links to the original Who\&When and TRAIL datasets, links to the model checkpoints used in our experiments, machine-readable result tables, and sanitized raw output evidence corresponding to the paper's main figures and tables. We do not redistribute raw benchmark traces or model weights; users should obtain them from their original sources according to their licenses.
```
