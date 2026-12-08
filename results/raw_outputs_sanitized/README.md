# Sanitized Raw Outputs

This directory contains paper-linked result evidence for MASPrism. The files are curated from frozen RQ outputs and remote empirical-study outputs that were used to support the paper tables, figures, and empirical motivation.

The package keeps per-sample identifiers, gold labels or locations when present in the result files, predictions, aggregate metrics, and table-level provenance. It excludes raw benchmark trace text, reconstructed prompts, model weights, large tensors, debug logs, and unrelated historical sweep outputs.

`manifest.csv` maps each included file to the paper table, figure, or empirical-study claim it supports and records the corresponding source file.
