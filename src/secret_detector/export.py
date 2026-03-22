"""ONNX export + INT8 quantization for the secret detector model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class _OnnxWrapper(torch.nn.Module):
    """Thin wrapper so torch.onnx.export traces a clean (input_ids, attention_mask) -> logits graph."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def _load_model(checkpoint: Path):
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint))
    model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint))
    model.eval()
    return model, tokenizer


def _export_onnx(model, tokenizer, onnx_path: Path, max_length: int) -> None:
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = tokenizer(
        "sample code snippet",
        max_length=min(max_length, 128),
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    input_ids = dummy["input_ids"]
    attention_mask = dummy["attention_mask"]

    wrapper = _OnnxWrapper(model)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (input_ids, attention_mask),
            str(onnx_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids":      {0: "batch", 1: "sequence"},
                "attention_mask": {0: "batch", 1: "sequence"},
                "logits":         {0: "batch"},
            },
            opset_version=14,
            do_constant_folding=True,
        )
    size_mb = onnx_path.stat().st_size / 1e6
    print(f"ONNX model saved: {onnx_path} ({size_mb:.1f} MB)")


def _quantize_onnx(onnx_path: Path, quantized_path: Path) -> None:
    quantized_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from optimum.onnxruntime import ORTQuantizer
        from optimum.onnxruntime.configuration import AutoQuantizationConfig

        quantizer = ORTQuantizer.from_pretrained(str(onnx_path.parent), file_name=onnx_path.name)
        qconfig = AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=False)
        quantizer.quantize(save_dir=str(quantized_path.parent), quantization_config=qconfig)
        # optimum may name the file differently; rename if needed
        candidate = quantized_path.parent / f"{onnx_path.stem}_quantized.onnx"
        if candidate.exists() and not quantized_path.exists():
            candidate.rename(quantized_path)
        print(f"Quantized with optimum -> {quantized_path}")
    except (ImportError, Exception) as exc:
        if not isinstance(exc, ImportError):
            print(f"optimum quantization failed ({exc}), falling back to onnxruntime")
        from onnxruntime.quantization import QuantType, quantize_dynamic

        try:
            quantize_dynamic(str(onnx_path), str(quantized_path), weight_type=QuantType.QInt8)
            print(f"Quantized with onnxruntime -> {quantized_path}")
        except Exception as qexc:
            import shutil
            print(f"onnxruntime quantization failed ({qexc}), copying FP32 ONNX as fallback")
            shutil.copy2(str(onnx_path), str(quantized_path))
            # PyTorch 2.x ONNX exporter stores weights in an external data file.
            # The ONNX file references it by its original name, so copy it with
            # that same name into the quantized directory so onnxruntime can find it.
            data_src = Path(str(onnx_path) + ".data")
            if data_src.exists():
                shutil.copy2(str(data_src), str(quantized_path.parent / data_src.name))

    size_mb = quantized_path.stat().st_size / 1e6
    print(f"Quantized model size: {size_mb:.1f} MB")
    if size_mb >= 100:
        print(f"WARNING: quantized model is {size_mb:.1f} MB (target: <100 MB)")
    else:
        print(f"Size check passed: {size_mb:.1f} MB < 100 MB")


def _validate(model, tokenizer, onnx_path: Path, max_length: int, n_samples: int = 20) -> float:
    """Compare PyTorch vs ONNX predictions; return agreement rate."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path))

    test_texts = (
        [f"password = 'Secret{i}Abc123XY_long_enough'" for i in range(n_samples // 2)]
        + ["host = 'localhost'" for _ in range(n_samples // 2)]
    )

    agreements = 0
    for text in test_texts:
        enc = tokenizer(
            text,
            max_length=max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        with torch.no_grad():
            pt_logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
        pt_prob = torch.softmax(pt_logits, dim=-1)[0, 1].item()

        onnx_inputs = {
            "input_ids":      enc["input_ids"].numpy(),
            "attention_mask": enc["attention_mask"].numpy(),
        }
        onnx_logits = sess.run(["logits"], onnx_inputs)[0]
        exp = np.exp(onnx_logits - onnx_logits.max(axis=-1, keepdims=True))
        onnx_prob = float((exp / exp.sum(axis=-1, keepdims=True))[0, 1])

        if (pt_prob >= 0.5) == (onnx_prob >= 0.5):
            agreements += 1

    rate = agreements / len(test_texts)
    print(f"PyTorch/ONNX agreement: {rate:.1%} ({agreements}/{len(test_texts)})")
    if rate < 0.95:
        print(f"WARNING: agreement {rate:.1%} is below the 95% target")
    else:
        print("Agreement check passed")
    return rate


def export(checkpoint: str = "./output/best_model", validate_flag: bool = False) -> None:
    checkpoint_path = Path(checkpoint)
    config_path = checkpoint_path / "detector_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"detector_config.json not found in {checkpoint_path}")

    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)
    max_length = cfg.get("max_length", 512)

    # Print PyTorch model size
    for weights_file in ["model.safetensors", "pytorch_model.bin"]:
        pt_weights = checkpoint_path / weights_file
        if pt_weights.exists():
            print(f"PyTorch model ({weights_file}): {pt_weights.stat().st_size / 1e6:.1f} MB")
            break

    print(f"\nLoading model from {checkpoint_path} ...")
    model, tokenizer = _load_model(checkpoint_path)

    onnx_dir = checkpoint_path / "onnx"
    onnx_path = onnx_dir / "model.onnx"
    quantized_path = onnx_dir / "quantized" / "model_quantized.onnx"

    print(f"\nExporting to ONNX (opset 14, max_length={max_length}) ...")
    _export_onnx(model, tokenizer, onnx_path, max_length)

    print("\nQuantizing to INT8 ...")
    _quantize_onnx(onnx_path, quantized_path)

    if validate_flag:
        print("\nValidating ONNX vs PyTorch ...")
        _validate(model, tokenizer, onnx_path, max_length)

    print("\nExport complete.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Export secret detector model to ONNX and quantize")
    parser.add_argument("--checkpoint", type=str, default="./output/best_model",
                        help="Path to the trained model directory")
    parser.add_argument("--validate", action="store_true",
                        help="Validate ONNX vs PyTorch agreement after export")
    args = parser.parse_args()
    export(checkpoint=args.checkpoint, validate_flag=args.validate)


if __name__ == "__main__":
    main()
