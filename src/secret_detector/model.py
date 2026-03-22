"""Inference wrapper for the secret detector model."""
from __future__ import annotations

import json
from pathlib import Path


class SecretDetectorModel:
    """Load and run inference with the secret detector.

    Backend priority: quantized ONNX > ONNX > PyTorch (CPU/GPU).
    """

    def __init__(self, model_dir: str, use_onnx: bool = True):
        self._model_dir = Path(model_dir)
        self._threshold: float = 0.5
        self._max_length: int = 512
        self._backend: str = "pytorch"
        self._session = None   # onnxruntime InferenceSession
        self._pt_model = None  # transformers model
        self._tokenizer = None

        config_path = self._model_dir / "detector_config.json"
        if config_path.exists():
            with open(config_path, encoding="utf-8") as f:
                cfg = json.load(f)
            self._threshold = float(cfg.get("decision_threshold", 0.5))
            self._max_length = int(cfg.get("max_length", 512))

        if use_onnx:
            self._try_load_onnx()

        if self._session is None:
            self._load_pytorch()

    # ------------------------------------------------------------------
    # Backend loading
    # ------------------------------------------------------------------

    def _try_load_onnx(self) -> None:
        try:
            import onnxruntime as ort
        except ImportError:
            return

        candidates = [
            (self._model_dir / "onnx" / "quantized" / "model_quantized.onnx", "onnx_quantized"),
            (self._model_dir / "onnx" / "model.onnx",                          "onnx"),
        ]
        for path, backend_name in candidates:
            if path.exists():
                try:
                    self._session = ort.InferenceSession(
                        str(path),
                        providers=["CPUExecutionProvider"],
                    )
                    self._backend = backend_name
                    self._load_tokenizer()
                    return
                except Exception:
                    self._session = None
                    continue

    def _load_tokenizer(self) -> None:
        from transformers import AutoTokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(str(self._model_dir))

    def _load_pytorch(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(str(self._model_dir))
        self._pt_model = AutoModelForSequenceClassification.from_pretrained(str(self._model_dir))
        self._pt_model.eval()
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._pt_model.to(self._device)
        self._backend = "pytorch"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def backend(self) -> str:
        return self._backend

    def predict(self, texts: list[str]) -> list[float]:
        """Return P(secret) for each text snippet."""
        if not texts:
            return []

        enc = self._tokenizer(
            texts,
            max_length=self._max_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )

        if self._session is not None:
            return self._predict_onnx(enc)
        return self._predict_pytorch(enc)

    # ------------------------------------------------------------------
    # Backend dispatch
    # ------------------------------------------------------------------

    def _predict_onnx(self, enc) -> list[float]:
        import numpy as np

        # Run one sample at a time: PyTorch 2.x dynamo-exported ONNX models
        # may not support dynamic batch dimensions despite dynamic_axes being set.
        results: list[float] = []
        for i in range(enc["input_ids"].shape[0]):
            inputs = {
                "input_ids":      enc["input_ids"][i : i + 1].numpy(),
                "attention_mask": enc["attention_mask"][i : i + 1].numpy(),
            }
            logits = self._session.run(["logits"], inputs)[0]
            shifted = logits - logits.max(axis=-1, keepdims=True)
            exp = np.exp(shifted)
            prob = float((exp / exp.sum(axis=-1, keepdims=True))[0, 1])
            results.append(prob)
        return results

    def _predict_pytorch(self, enc) -> list[float]:
        import torch

        with torch.no_grad():
            input_ids      = enc["input_ids"].to(self._device)
            attention_mask = enc["attention_mask"].to(self._device)
            logits = self._pt_model(
                input_ids=input_ids, attention_mask=attention_mask
            ).logits
            probs = torch.softmax(logits, dim=-1)[:, 1]
        return probs.cpu().tolist()
