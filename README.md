# WattAI GPU Power Traces

Time-resolved GPU power traces from image and language training, offline inference and online serving workloads, accompanied by the
experiment matrix, execution logs, visualization notebook, and workload code.

## Repository structure

```text
.
├── Workload_Experiment_Matrix.xlsx  # Experiment configurations and comparisons
├── visualization.ipynb             # Single-trace and group visualization
├── WattAI_power_trace/
│   └── expXXX_power
├── Logs/
│   ├── output/
│   │   └── expXXX_output.txt
│   └── error/
│       └── expXXX_error.txt
└── Code/
    ├── workloads/                  # Training and inference workloads
    ├── scripts/                    # Power collection and supporting scripts
    ├── models/                     # Model download instructions
    └── datasets/                   # Dataset download and preparation instructions
```

The collection contains **304 power trace files**. Files with the same
`expXXX` prefix correspond to the same publication experiment ID.

## Experiment matrix

[`Workload_Experiment_Matrix.xlsx`](Workload_Experiment_Matrix.xlsx) has two sheets:

- **Experiments:** one row per experiment, including its configuration.
- **Group Compare:** experiments organized into comparison groups. An experiment
  may appear in multiple groups; highlighted cells identify the compared variables.

## Power traces and logs

[`WattAI_power_trace/`](WattAI_power_trace/) stores the recorded GPU power traces
as binary files named `expXXX_power`. Each file contains timestamped power
readings for the sampled GPU(s). Use [`visualization.ipynb`](visualization.ipynb)
to plot the trace and calculate duration, power and energy statistics.

[`Logs/`](Logs/) contains the retained execution logs:

- **`output/expXXX_output.txt`:** workload configuration, training or inference
  progress, completion messages and performance metrics.
- **`error/expXXX_error.txt`:** standard error, including library warnings,
  runtime errors and scheduler/sampler messages. Warnings or sampler shutdown
  messages alone do not establish that the workload failed.

The trace and both logs are linked by their publication experiment ID. For
example, EXP-009 uses `exp009_power`, `exp009_output.txt` and `exp009_error.txt`.
Log contents retain the original experiment IDs and job information.

## Visualization

Open [`visualization.ipynb`](visualization.ipynb) to view:

- **Single power trace:** select an experiment using `SINGLE_EXP`.
- **All comparison groups:** visualize groups from the matrix; use `GROUP_IDS`
  to select specific groups.

The notebook reads `WattAI_power_trace/` directly and displays power curves,
duration, and energy statistics. Detected leading/trailing idle is shaded and excluded from
statistics; `WINDOWS` can override the interval manually.

## Code

Workload entries cover training and inference; the helper modules support shared
loading, training and backend logic. Change the top-of-file `CONFIG` or override
its values on the command line. Model, precision, batch size and stopping rule
are parameters, so separate scripts are not needed for every experiment.

### `Code/workloads/`

| File | Purpose |
| --- | --- |
| `train_cifar.py` | CIFAR10/CIFAR100 classification with selectable models and data profiles. |
| `train_imagenet100.py` | ImageNet100 classification from image folders or a saved Hugging Face dataset. |
| `train_detection.py` | YOLOv8 detection on COCO, with epoch or optimizer-update stopping. |
| `train_segmentation.py` | Cityscapes segmentation using UNet/ResNet34 or DeepLabV3. |
| `pretrain_lm.py` | BERT masked LM or GPT2/Llama causal LM pretraining from local configurations. |
| `finetune_imdb.py` | Pretrained BERT/Llama classification fine-tuning on raw or cached IMDB. |
| `train_parallel.py` | Compare DataParallel, DDP, FSDP and ZeRO-3 with an explicit global batch. |
| `inference_offline.py` | Batched offline generation with configurable prompt/output lengths and backend. |
| `inference_server.py` | Start a text-generation server for online inference requests. |
| `inference_client.py` | Send online requests with rate/concurrency controls and record completion metrics. |
| `prepare_imdb_tokenized.py` | Tokenize IMDB and record tokenizer/split metadata for reusable caches. |
| `engine_backends.py` | PyTorch, vLLM and DeepSpeed inference adapters. |
| `common.py` | Shared configuration, data loading, training and validation helpers. |

### `Code/scripts/`

| File | Purpose |
| --- | --- |
| `run_one.slurm` | Editable single-GPU Slurm example for PACE. |
| `run_workload.sh` | Launch a workload with power profiling. |
| `node_agent.py` | Coordinate the workload, sampler and result collection. |
| `build_power.sh` | Build the sampler; called automatically by `node_agent.py`. |
| `power_sampler.c` | Collect GPU power readings using MPI, CUDA and NVML. |

### `Code/models/`

Local model configurations, tokenizers and weights are stored here. Language-model
pretraining uses the configuration/tokenizer and initializes weights from scratch;
fine-tuning and inference load pretrained weights. Set `model_dir` to the selected
model folder. Vision training examples construct their models directly and do not
normally need these language-model assets. Download links and required formats are
listed in [`Code/models/README.md`](Code/models/README.md); weights are supplied separately.

### `Code/datasets/`

Datasets are supplied separately; set `data_dir` to the selected dataset's root.
One run only needs its selected dataset. See [`Code/datasets/README.md`](Code/datasets/README.md)
for download links, expected layouts and preprocessing requirements.

## Running an experiment

Prepare the GPU Python environment, dataset and required model assets, then edit
`CONFIG` or the flags in [`Code/scripts/run_one.slurm`](Code/scripts/run_one.slurm).
Replace its account, email and resource settings for your cluster. From the
repository root:

```bash
sbatch Code/scripts/run_one.slurm
```

The call sequence will be `run_one.slurm` → `run_workload.sh` → `node_agent.py`.
The controller automatically calls `build_power.sh`, runs the workload with the
sampler, and saves new results under `Code/results/{power,output,error,status}`.
