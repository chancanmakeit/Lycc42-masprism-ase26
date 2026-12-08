# Release Checklist

Run this checklist before uploading the artifact to a DOI-backed archive.

## Source and Packaging

- Confirm that the package contains only source code, runner scripts, documentation, figures, result tables, and sanitized raw output evidence.
- Confirm that no raw benchmark data is bundled.
- Confirm that no model weights are bundled.
- Confirm that no historical experiment directories, private logs, tarballs, or temporary files are included.
- Confirm that generated output directories such as `results/runs/` are empty or excluded from the archive.

## Static Checks

```bash
python3 -m py_compile \
  masprism.py \
  masprism_compressor.py \
  runners/trail_runner.py \
  runners/calculate_scores.py

bash -n scripts/run_trail_main.sh
bash -n scripts/run_who_when_main.sh

./scripts/run_trail_main.sh --help
./scripts/run_who_when_main.sh --help
```

## Release Audit

Run a private-token search before release. The pattern should include local usernames, private host aliases, private network addresses, absolute machine-local path prefixes, credential keywords, and SSH command fragments used in the authors' execution environment.

```bash
rg -n "<PRIVATE_TOKEN_PATTERN>" .
```

The following search should not find raw benchmark directories inside the artifact:

```bash
find . -maxdepth 4 -type d | rg "Who&When|WhoAndWhen|trail-benchmark-main|benchmarking/data|processed_annotations"
```

## Output Audit

Confirm that the archive does not include historical experiment outputs. Any generated outputs used during local validation should be regenerated from the documented scripts.

## DOI Notes

- Upload the artifact archive before submission if the venue requires a DOI-backed package.
- Use Zenodo, Figshare, OSF, or another DOI-backed archive that provides long-term access.
- Keep DOI metadata consistent with the paper title, artifact title, author list, and selected release license.
