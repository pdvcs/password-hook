# Using a locally downloaded codebert-base

`from_pretrained` accepts either a Hub model ID or a local directory path, so you can download the model files once and point the training script at the directory.

## Download the model

Using the `huggingface_hub` CLI (pulled in transitively by `transformers`):

```bash
huggingface-cli download microsoft/codebert-base --local-dir ./models/codebert-base
```

Or from Python:

```python
from huggingface_hub import snapshot_download
snapshot_download("microsoft/codebert-base", local_dir="./models/codebert-base")
```

Either way you get a directory containing all the model files (`config.json`, `pytorch_model.bin`, `vocab.json`, `merges.txt`, etc.).

## Use the local copy for training

Pass the directory path via the `--model` flag:

```bash
python -m secret_detector.train --model ./models/codebert-base
```

`train.py:117` and `train.py:126` pass `cfg.model_name` straight to `from_pretrained`, which treats any string that resolves to an existing directory as a local path rather than a Hub ID.

## Air-gapped / offline use

To ensure no network calls happen at all, set:

```bash
export TRANSFORMERS_OFFLINE=1
```

With this set, `from_pretrained` will error immediately if the model isn't found locally rather than attempting a download.
