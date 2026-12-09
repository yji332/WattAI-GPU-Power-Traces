# Dataset assets

Download datasets separately into this directory. Asset files are excluded from Git;
this repository keeps only the download instructions. Existing local files can stay here.
Set `data_dir` in the workload's `CONFIG`, or pass `--data-dir`. Defaults resolve
under `Code/`, or under `GPU_PROFILE_ROOT` when that environment variable is set.

| Dataset | Download source | Preparation |
| --- | --- | --- |
| CIFAR-10 / CIFAR-100 | [Official downloads](https://cave.cs.toronto.edu/kriz/cifar.html) | Choose the **Python version** and extract as shown below. |
| IMDB | [Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/index.html) | Download `aclImdb_v1.tar.gz` and extract it. |
| WikiText-103 | [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext) | Export the training text to a supported text file; see below. |
| COCO 2017 | [Official downloads](https://cocodataset.org/#download) | Download train/validation images and annotations; convert detection labels to YOLO format. |
| Cityscapes | [Official downloads](https://www.cityscapes-dataset.com/downloads/) | Sign in, download `leftImg8bit_trainvaltest.zip` and `gtFine_trainvaltest.zip`, and extract under one root. |
| ImageNet100 | [Kaggle: ambityga/imagenet100](https://www.kaggle.com/datasets/ambityga/imagenet100/data) | Download and extract the dataset, then arrange the image folders as shown below. |

## Expected layout

```text
Code/datasets/
├── CIFAR10/cifar-10-batches-py/...
├── CIFAR100/cifar-100-python/...
├── IMDB/aclImdb/
│   ├── train/{pos,neg}/*.txt
│   └── test/{pos,neg}/*.txt
├── ImageNet100/
│   ├── train/<class>/*
│   ├── validation/<class>/*
│   └── test/<class>/*                 # Optional; current example uses validation
├── WikiText103/train.txt
├── COCO/
│   ├── images/{train2017,val2017}/*
│   └── labels/{train2017,val2017}/*.txt
└── Cityscapes/
    ├── leftImg8bit/train/<city>/*_leftImg8bit.png
    └── gtFine/train/<city>/*_gtFine_labelIds.png
```

## Format notes

- **CIFAR / IMDB:** official archives match the raw inputs expected by the code
  after extraction into the layout above. CIFAR loading does not download automatically.
- **ImageNet100:** `train_imagenet100.py` reads ImageFolder directories, with matching
  train/validation class names. It also supports a Hugging Face DatasetDict saved
  with `save_to_disk`, containing image/label columns and contiguous labels from zero.
  To reproduce the existing data, its original source, 100-class list, image selection
  and split procedure still need to be documented. A generic download link cannot
  establish equivalence to the historical dataset.
- **WikiText-103:** the workload reads plain UTF-8 text: `wiki.train.tokens`,
  `wiki.train.raw` or `train.txt`. Hugging Face Arrow/Parquet files are not read directly.
  Export the chosen training split's `text` records to a text file, preserving their
  order. `wikitext-103-v1` and `wikitext-103-raw-v1` are different inputs; the historical
  variant/export procedure has not been verified. Record both before claiming equivalence.
- **COCO:** official annotations are JSON; this workload expects one YOLO `.txt`
  label file per annotated image. Follow the [Ultralytics conversion guide](https://docs.ultralytics.com/guides/coco-to-yolo),
  using the standard COCO 80-class mapping (`cls91to80=True`). Preserve the corresponding
  image/label basenames. The official archive alone is not a ready-to-run input.
- **Cityscapes:** keep the original directory structure and `labelIds` masks.
  The workload converts IDs to its 19 training classes internally.
- **Cached IMDB:** generate `train.pt`, `validation.pt`, `test.pt` and
  `preprocessing.json` using [`prepare_imdb_tokenized.py`](../workloads/prepare_imdb_tokenized.py).
  Match the fine-tuning run's tokenizer, sequence length, split order, train fraction
  and seed; caches from different settings are not interchangeable.

Keep dataset versions, preprocessing settings and upstream usage terms with any
reproduction. Do not assume matching file formats alone imply identical samples.
