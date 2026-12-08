# Reproduction Contract

This artifact expects external datasets and model weights to be supplied by the reviewer. Raw benchmark data is not bundled.

## Environment

Install Python dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

GPU execution is recommended for full runs. The code can parse arguments and run static checks without GPU access, but the model-forward evaluation path requires a PyTorch-supported model runtime.

## Model Convention

Use `MODEL_PATH` for either a Qwen Hugging Face model id or a local model directory. Llama checkpoints should be downloaded from ModelScope and supplied as local directories. The models used in the paper are available from their original providers:

- Qwen3-0.6B: https://huggingface.co/Qwen/Qwen3-0.6B
- Qwen3-1.7B: https://huggingface.co/Qwen/Qwen3-1.7B
- Llama-3.2-1B: https://modelscope.cn/models/LLM-Research/Llama-3.2-1B
- Llama-3.2-3B: https://modelscope.cn/models/LLM-Research/Llama-3.2-3B

```bash
MODEL_PATH=Qwen/Qwen3-0.6B
MODEL_PATH=/path/to/models/Qwen3-0.6B
```

The artifact does not include model weights.

## Who&When

Source: https://github.com/ag2ai/Agents_Failure_Attribution/tree/main

Place a local copy as follows:

```text
WHO_WHEN_DIR/
  Hand-Crafted/
    *.json
  Algorithm-Generated/
    *.json
```

Run:

```bash
MODEL_PATH=/path/to/models/Qwen3-0.6B \
WHO_WHEN_DIR=/path/to/WhoAndWhen \
./scripts/run_who_when_main.sh Hand-Crafted
```

## TRAIL

Source: https://github.com/patronus-ai/trail-benchmark

Set `TRAIL_ROOT` to a local TRAIL repository root containing `benchmarking/`:

```text
TRAIL_ROOT/
  benchmarking/
    data/
      GAIA/
        *.json
      SWE Bench/
        *.json
    processed_annotations_gaia/
      *.json
    processed_annotations_swe_bench/
      *.json
```

Run the TRAIL evaluation:

```bash
MODEL_PATH=Qwen/Qwen3-0.6B \
TRAIL_ROOT=/path/to/trail-benchmark-main \
./scripts/run_trail_main.sh
```

The wrapper writes:

```text
results/runs/trail_qwen06.json
results/runs/trail_qwen06_candidate_roots.json
results/runs/trail_qwen06_symptom_steps.json
results/runs/official_style_outputs/
```
