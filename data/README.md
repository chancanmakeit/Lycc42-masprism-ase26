# Data Contract

This artifact does not redistribute raw benchmark data. Download each benchmark from its official source and place it locally before running the provided scripts.

## Sources

| Benchmark | Source |
| --- | --- |
| Who&When | https://github.com/ag2ai/Agents_Failure_Attribution/tree/main |
| TRAIL | https://github.com/patronus-ai/trail-benchmark |

## Expected Layout

The runners accept local paths through environment variables. The examples below use placeholder paths.

```text
/path/to/WhoAndWhen/
  Hand-Crafted/
  Algorithm-Generated/

/path/to/trail-benchmark/
  benchmarking/
    datasets/
    evaluation/
```

Set these variables when running the artifact:

```bash
WHO_WHEN_DIR=/path/to/WhoAndWhen
TRAIL_ROOT=/path/to/trail-benchmark
```

## Evaluation Scope

The paper reports results on four evaluation subsets:

| Subset | Task | Metric |
| --- | --- | --- |
| Who&When Hand-Crafted | Root-cause step localization | Top-1 accuracy |
| Who&When Algorithm-Generated | Root-cause step localization | Top-1 accuracy |
| TRAIL GAIA | Error-location recovery | Location Accuracy |
| TRAIL SWE-bench | Error-location recovery | Location Accuracy |

Who&When and TRAIL should be obtained from their upstream repositories. Any restrictions imposed by the upstream licenses or data providers remain applicable.

## Notes

- The artifact does not include raw traces, labels, or generated model predictions.
- Runtime outputs produced by local reproduction runs are written under `results/runs/` by default and are ignored by version control.
- Paper-table-level result files are stored separately under `results/paper_tables/`.
