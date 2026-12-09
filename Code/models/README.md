# Model assets

Download models separately into this directory. Asset files are excluded from Git;
this repository keeps only the download instructions. Existing local files can stay here.

| Model | Download source | Local directory |
| --- | --- | --- |
| BERT Base (uncased) | [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) | `bert-base-uncased/` |
| BERT Large (uncased) | [google-bert/bert-large-uncased](https://huggingface.co/google-bert/bert-large-uncased) | `bert-large-uncased/` |
| GPT-2 Medium | [openai-community/gpt2-medium](https://huggingface.co/openai-community/gpt2-medium) | `gpt2-medium/` |
| Llama 3.2 1B | [meta-llama/Llama-3.2-1B](https://huggingface.co/meta-llama/Llama-3.2-1B) | `Llama-3.2-1B/` |
| Llama 3 8B | [meta-llama/Meta-Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B) | `Meta-Llama-3-8B/` |

## Required format

Use the Hugging Face Transformers files: `config.json`, tokenizer files and,
for fine-tuning/inference, pretrained weights. Prefer `model.safetensors` or all
safetensors shards plus `model.safetensors.index.json`. Keep filenames unchanged
and place these files directly inside the selected model directory.

Use the exact base models above, rather than Instruct, GGUF or quantized variants.
Llama downloads may require signing in and accepting the upstream access/license
terms. Meta's `original/consolidated.00.pth` is not the format loaded by these workloads.
Duplicate PyTorch `.bin` weights are unnecessary when equivalent safetensors files are present.

Pretraining initializes weights from scratch and needs only configuration and
tokenizer assets. Fine-tuning and inference also need pretrained weights. Vision
training constructs its models directly and normally does not use this directory.

Set `model_dir` in the workload's `CONFIG`, or pass `--model-dir`. Model loading
uses local files; download assets before submitting a job. Defaults resolve under
`Code/`, or under `GPU_PROFILE_ROOT` when that environment variable is set.

For exact reproduction, record the upstream model revision/commit and file checksums.
The links identify the intended model families; historical download revisions have
not been verified, so a fresh download is not guaranteed to be byte-identical.
