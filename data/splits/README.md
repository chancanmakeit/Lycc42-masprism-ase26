# Split Scope

This directory documents the benchmark split scope used by the paper without redistributing raw benchmark content.

## Included Subsets

| Split name | Upstream benchmark | Description |
| --- | --- | --- |
| `whowhen_hand_crafted` | Who&When | Hand-crafted failed multi-agent traces |
| `whowhen_algorithm_generated` | Who&When | Algorithm-generated failed multi-agent traces |
| `trail_gaia` | TRAIL | TRAIL GAIA subset |
| `trail_swe_bench` | TRAIL | TRAIL SWE-bench subset |

## Reproduction Contract

The public scripts load the subsets from the upstream benchmark directories supplied through `WHO_WHEN_DIR` and `TRAIL_ROOT`. The artifact does not bundle raw trace identifiers or trace contents because the benchmark data should be obtained from the original sources.

When producing a DOI archive, keep this directory as a lightweight record of the evaluated subset names and data-acquisition contract. If the final manuscript introduces additional exclusions or fixed ID lists, add them here as sanitized split files that contain only stable public identifiers and no raw trace text.
