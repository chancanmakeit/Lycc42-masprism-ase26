# Data Availability Statement Template

The artifact for this paper is archived at DOI: TBD.

The archived package contains the MASPrism implementation, runnable wrappers, documentation, figures, result tables, and sanitized raw output evidence needed to inspect or reproduce the reported results after users provide the external datasets and model checkpoints. The package does not redistribute raw benchmark traces, model weights, or historical experiment outputs.

The Who&When benchmark can be obtained from https://github.com/ag2ai/Agents_Failure_Attribution/tree/main. The TRAIL benchmark can be obtained from https://github.com/patronus-ai/trail-benchmark. Open-weight model checkpoints should be obtained from their original model providers, including Qwen3-0.6B from https://huggingface.co/Qwen/Qwen3-0.6B and Llama-3.2 models from ModelScope. After these external resources are placed locally, the scripts in the artifact reproduce the evaluation pipeline using paths supplied through environment variables or command-line arguments.

Private connection commands, credentials, machine-local absolute paths, and private execution environment details have been removed from the artifact.
