# Developer Reference

## 1. Dev environment setup

### Prerequisites

- Python 3.10+
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (`pip install uv` or the official installer)
- Git

### Install

```bash
git clone <repo>
cd password-hook
make install          # uv sync --extra ml
```

This creates `.venv/` and installs all runtime + ML dependencies (torch, transformers, scikit-learn, onnxruntime) plus dev tools (pytest, ruff, pre-commit).

> **First run note:** training downloads `microsoft/codebert-base` (~500 MB) from Hugging Face. This only happens once; the model is cached by the `transformers` library.

### Verify the install

```bash
make test             # 122 tests, should all pass
make lint             # ruff — should be clean
```

---

## 2. Training pipeline

The pipeline has four sequential stages. Run them individually or all at once.

### Full pipeline

```bash
make all
```

Equivalent to running the four stages below in order.

### Stage by stage

```bash
# 1. Generate synthetic labelled dataset  (~50 k samples, ~2–3 min)
make generate-data

# 2. Fine-tune CodeBERT  (CPU: ~1–2 h;  GPU: ~10–15 min)
make train

# 3. Sweep thresholds and write the optimal one back to detector_config.json
make evaluate

# 4. Export PyTorch → ONNX → INT8-quantized ONNX  (the fast inference backend)
make export
```

Artefacts land in `output/best_model/`:

```
output/best_model/
  config.json                  # HuggingFace model config
  pytorch_model.bin            # PyTorch weights
  tokenizer files              # vocab, merges, etc.
  detector_config.json         # decision_threshold, val_avg_precision
  onnx/
    model.onnx
    quantized/
      model_quantized.onnx     # preferred inference backend
```

### Quick smoke-test (no GPU needed, ~5 min)

Trains on 500 samples for 1 epoch — enough to verify the whole pipeline works end-to-end:

```bash
make smoke
```

Artefacts land in `output_smoke/` and `data_smoke/`, leaving `output/` untouched.

### CPU-friendly training run

```bash
make train-small
```

5 000 samples, 3 epochs. Reasonable quality for testing hook integration without a GPU.

### Key hyperparameters

Override any default via CLI flags (see `python -m secret_detector.train --help`):

| Flag | Default | Effect |
|------|---------|--------|
| `--num-samples` | 50000 | Dataset size |
| `--epochs` | 5 | Training epochs |
| `--batch-size` | 16 | Batch size |
| `--pos-class-weight` | 2.0 | Loss weight for the positive (secret) class |
| `--min-recall` | 0.95 | Recall floor for threshold sweep in `evaluate` |

---

## 3. Using the hook in a real repository

There are two installation paths depending on whether you want ML inference or regex-only detection.

### Path A: regex-only (no model required)

Fastest setup. Catches service-specific secrets (AWS, GitHub, Stripe, Slack, connection strings, private keys, JWTs) and generic `keyword = high-entropy-value` patterns.

In the target repo's `.pre-commit-config.yaml`:

```yaml
repos:
  - repo: /absolute/path/to/password-hook   # or the remote URL once published
    rev: master
    hooks:
      - id: secret-detector-no-ml
```

Then install:

```bash
pre-commit install
```

Test it without committing:

```bash
pre-commit run secret-detector-no-ml --all-files
```

### Path B: regex + ML model

Requires a trained model in `output/best_model/`. Run the training pipeline first (see section 2), then point the hook at it.

```yaml
repos:
  - repo: /absolute/path/to/password-hook
    rev: master
    hooks:
      - id: secret-detector
        args: [--model-dir, /absolute/path/to/password-hook/output/best_model]
```

> The hook resolves `output/best_model` relative to the current working directory when invoked by pre-commit, which is the target repo's root — not the hook repo. Use an absolute path to be safe.

### Manual invocation (useful for testing)

```bash
# Scan the staged diff (normal pre-commit mode)
secret-detector --no-ml

# Scan specific files
secret-detector --no-ml --files src/config.py .env

# Scan from stdin
cat suspicious_file.py | secret-detector --no-ml --stdin

# Machine-readable output
secret-detector --no-ml --files src/config.py --json

# Override the ML threshold at runtime
secret-detector --model-dir output/best_model --threshold 0.4 --files src/config.py
```

### Exit codes

| Code | Meaning |
|------|---------|
| 0 | No secrets found |
| 1 | One or more secrets found — commit blocked |
| 2 | Operational error (git failure, unreadable file, model load failure) |

### Suppressing a false positive

Add a `nosecret` annotation on the offending line:

```python
EXAMPLE_API_KEY = "AKIAIOSFODNN7EXAMPLE"  # nosecret
```

Also accepted: `// nosecret` (JS/Go) and `/* nosecret */`.

### Bypassing the hook entirely

```bash
git commit --no-verify
```

Use sparingly. Prefer `# nosecret` for documented suppressions.
