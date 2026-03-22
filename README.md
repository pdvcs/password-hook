# secret-detector

A lightweight pre-commit hook that detects hardcoded passwords and secrets in source code. It uses a hybrid **regex + fine-tuned CodeBERT** pipeline: fast regex patterns run first and catch known token formats (AWS keys, GitHub PATs, Stripe keys, JWTs, connection strings, private keys, etc.); if no regex matches, a quantized INT8 ONNX model scores the hunk for novel or obfuscated secrets. The full pipeline runs locally on CPU in sub-second time per hunk.

---

## Quick Start

```bash
# 1. Install
uv sync --extra ml                # installs ML stack + dev tools from uv.lock

# 2. Generate training data
make generate-data                # writes ~50 000 samples to data/

# 3. Train
make train                        # fine-tunes CodeBERT → output/best_model/

# 4. Tune threshold
make evaluate                     # sweeps thresholds, writes best back to detector_config.json

# 5. Export to ONNX
make export                       # quantised INT8 model → output/best_model/onnx/quantized/
```

The hook works without training via `--no-ml` (regex only). Steps 2–5 are only needed for the ML backend.

---

## Hook Installation

### Using [pre-commit](https://pre-commit.com/) (recommended)

Add to your project's `.pre-commit-config.yaml`:

```yaml
repos:
  - repo: https://github.com/yourorg/secret-detector   # replace with actual repo URL
    rev: v0.1.0
    hooks:
      - id: secret-detector          # regex + ML (requires trained model)
        # — or —
      - id: secret-detector-no-ml   # regex only, no model needed
```

Then install the hooks:

```bash
pre-commit install
```

### Manual git hook

```bash
# .git/hooks/pre-commit
#!/bin/sh
secret-detector
```

---

## CLI Reference

### Hook (`secret-detector`)

```
secret-detector [OPTIONS]

Options:
  --files FILE [FILE ...]   Scan specific files instead of reading the staged diff
  --stdin                   Read text from stdin
  --model-dir PATH          Override the model directory (default: output/best_model)
  --no-ml                   Regex-only mode — skip the ML model entirely
  --threshold FLOAT         Override the confidence threshold (default: from detector_config.json)
  --json                    Emit JSON instead of coloured terminal output

Exit codes:
  0   No secrets found — commit proceeds
  1   Secrets found — commit blocked
```

Examples:

```bash
# Scan staged changes (normal hook invocation)
secret-detector

# Scan a specific file
secret-detector --files config.py

# Regex-only, useful when no model is trained yet
secret-detector --no-ml

# Machine-readable output for CI pipelines
secret-detector --json | jq '.[] | .file + ":" + (.line_number|tostring)'

# Pipe arbitrary text
cat leaked_config.env | secret-detector --stdin
```

### Training pipeline

```bash
# Generate synthetic labelled dataset
python -m secret_detector.data_gen \
    --num-samples 50000 \
    --output ./data

# Fine-tune CodeBERT
python -m secret_detector.train \
    --data-dir ./data \
    --output-dir ./output \
    --epochs 5 \
    --batch-size 16 \
    --model microsoft/codebert-base

# Evaluate and tune decision threshold
python -m secret_detector.evaluate \
    --checkpoint ./output/best_model \
    --data-dir ./data \
    --update-threshold          # writes best threshold to detector_config.json

# Export to ONNX + INT8 quantization
python -m secret_detector.export \
    --checkpoint ./output/best_model \
    --validate
```

---

## Architecture

```
Staged diff
    │
    ▼
hook.py  ──  parse unified diff into Hunks (file, text, start_line)
    │
    ▼
regex_layer.py  ──  fast first-pass, near-100% precision patterns
    │  (AWS keys, GitHub tokens, Slack, Stripe, connection strings,
    │   private keys, JWTs, generic keyword+high-entropy patterns)
    │
    ├─ findings found → report immediately (exit 1)
    │
    └─ no findings → model.py  (SecretDetectorModel)
                         │
                         ├─ prefers quantized ONNX  (<100 MB INT8)
                         ├─ falls back to ONNX
                         └─ falls back to PyTorch (microsoft/codebert-base)
                         │
                         └─ prob ≥ threshold → report ML finding (exit 1)
                            prob < threshold → clean (exit 0)
```

**Regex layer** (`regex_layer.py`): covers AWS Access Key IDs, AWS Secret Access Keys, GitHub PATs (classic and fine-grained), GitHub OAuth tokens, Slack tokens, Stripe secret keys, generic `password`/`secret`/`api_key` assignments with high-entropy values, database connection strings (`postgres://`, `mysql://`, `mongodb://`, `redis://`), HTTPS URLs with inline credentials, PEM private keys, and JWTs.

**ML backend** (`model.py`): `SecretDetectorModel` auto-selects the fastest available backend (quantized ONNX > ONNX > PyTorch). Reads `decision_threshold` from `detector_config.json` saved alongside the model weights.

---

## Suppressing False Positives

Add a `nosecret` marker to the line — the regex layer and hook both skip it:

```python
KNOWN_HASH = "a94a8fe5ccb19ba61c4c0873d391e987982fbbd3"  # nosecret
```

Accepted comment styles: `# nosecret`, `// nosecret`, `/* nosecret */` (case-insensitive).

To bypass the hook entirely for a single commit (e.g. committing test fixtures):

```bash
git commit --no-verify
```

---

## Retraining on Your Own Data

1. **Add generators** in `src/secret_detector/data_gen.py` — each generator returns a code snippet string. Add positive examples (label=1) to `_SECRET_GENERATORS` and hard negatives (label=0) to `_HARD_NEGATIVE_GENERATORS`.

2. **Regenerate data** and retrain:

   ```bash
   make generate-data
   make train
   make evaluate
   make export
   ```

3. **Review error analysis** — `make evaluate` prints the top-10 false positives and false negatives, showing which patterns to strengthen or add to the hard-negative set.

---

## Performance Expectations

| Artifact | Size |
|---|---|
| `microsoft/codebert-base` (PyTorch) | ~500 MB |
| ONNX (FP32) | ~440 MB |
| ONNX INT8 quantized | <100 MB |

Inference time on CPU (p95 per hunk):

- Regex-only (`--no-ml`): < 1 ms
- Full pipeline (quantized ONNX): < 200 ms

GPU (CUDA) is auto-detected during training; inference always runs on CPU.

---

## Development

```bash
make install    # uv sync --extra ml  (dev tools included automatically)
make test       # pytest + coverage
make lint       # ruff
make smoke        # fast end-to-end validation (500 samples, 1 epoch)
make train-small  # 5k-sample, 3-epoch training (~12 min CPU); good intermediate checkpoint
make all          # full pipeline: generate 50k samples, train, evaluate, export, test
```

---

## License

MIT
