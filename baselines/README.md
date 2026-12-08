# Baseline Reproducibility Notes

The paper compares MASPrism against prompting baselines, prior failure-attribution systems, and TRAIL's prompted LLM judge results. This directory documents the comparison scope without bundling proprietary model outputs or historical experiment logs.

## Comparison Categories

| Category | Examples | Artifact treatment |
| --- | --- | --- |
| Prompting baselines | All-at-Once, Step-by-Step, Binary Search | Reported as paper-table-level results |
| Prior systems | A2P, AgenTracer | Reported as paper-table-level results |
| TRAIL prompted LLM judges | OpenAI o3, Claude-3.7-Sonnet, Gemini-2.5-Pro | Reported as paper-table-level results |

## Availability Notes

- Proprietary LLM outputs are not redistributed because API model versions, access controls, and costs can change over time.
- The artifact records the table-level comparison values used by the paper under `results/paper_tables/`.
- Reproducing proprietary-model baselines may require access to the relevant APIs and the original benchmark data from upstream sources.
- MASPrism's runnable implementation and wrapper scripts are included in the artifact.
