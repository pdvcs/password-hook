"""Evaluation and threshold tuning for the secret detector model."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from secret_detector.train import SecretDataset, _load_jsonl


def _load_model_and_tokenizer(checkpoint: str):
    checkpoint_path = Path(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_path))
    model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint_path))
    model.eval()
    return model, tokenizer


def _run_inference(model, tokenizer, records: list[dict], max_length: int, batch_size: int, device) -> tuple[list[float], list[int]]:
    ds = SecretDataset(records, tokenizer, max_length)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    all_probs: list[float] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"]
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            all_probs.extend(probs.tolist())
            all_labels.extend(labels.tolist())

    return all_probs, all_labels


def _find_optimal_threshold(probs: list[float], labels: list[int], min_recall: float = 0.95) -> float | None:
    """Return the threshold in [0.10, 0.95] with the best F1 that satisfies min_recall.

    Returns None when no threshold in the sweep meets the recall constraint, so
    the caller can distinguish "infeasible" from a legitimately chosen threshold.
    """
    best_threshold: float | None = None
    best_f1 = -1.0

    for t_int in range(10, 96):
        t = t_int / 100.0
        preds = [1 if p >= t else 0 for p in probs]
        rec = recall_score(labels, preds, zero_division=0)
        if rec < min_recall:
            continue
        f1 = f1_score(labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = t

    return best_threshold


def _print_error_analysis(probs: list[float], labels: list[int], records: list[dict], threshold: float, top_n: int = 10) -> None:
    preds = [1 if p >= threshold else 0 for p in probs]

    fp_indices = [(i, probs[i]) for i in range(len(labels)) if labels[i] == 0 and preds[i] == 1]
    fn_indices = [(i, probs[i]) for i in range(len(labels)) if labels[i] == 1 and preds[i] == 0]

    fp_indices.sort(key=lambda x: -x[1])
    fn_indices.sort(key=lambda x: x[1])

    print("\n--- Top False Positives (predicted secret, actually clean) ---")
    for i, (idx, prob) in enumerate(fp_indices[:top_n], 1):
        text_preview = records[idx]["text"][:120].replace("\n", " ")
        print(f"  {i}. prob={prob:.3f} | {text_preview}")

    print("\n--- Top False Negatives (missed secrets) ---")
    for i, (idx, prob) in enumerate(fn_indices[:top_n], 1):
        text_preview = records[idx]["text"][:120].replace("\n", " ")
        print(f"  {i}. prob={prob:.3f} | {text_preview}")


def evaluate(
    checkpoint: str,
    data_dir: str,
    update_threshold: bool = False,
    batch_size: int = 32,
    min_recall: float = 0.95,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    checkpoint_path = Path(checkpoint)
    config_path = checkpoint_path / "detector_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"detector_config.json not found in {checkpoint_path}")

    with open(config_path, encoding="utf-8") as f:
        detector_cfg = json.load(f)
    max_length = detector_cfg.get("max_length", 512)

    test_path = Path(data_dir) / "test" / "data.jsonl"
    if not test_path.exists():
        raise FileNotFoundError(f"Test data not found: {test_path}")

    records = _load_jsonl(test_path)
    print(f"Loaded {len(records)} test samples")

    print(f"Loading model from {checkpoint_path}")
    model, tokenizer = _load_model_and_tokenizer(str(checkpoint_path))
    model.to(device)

    print("Running inference...")
    probs, labels = _run_inference(model, tokenizer, records, max_length, batch_size, device)

    # --- Core metrics at current threshold ---
    current_threshold = detector_cfg.get("decision_threshold", 0.5)
    preds = [1 if p >= current_threshold else 0 for p in probs]

    print(f"\n=== Evaluation at threshold={current_threshold:.2f} ===")
    print(classification_report(labels, preds, target_names=["clean", "secret"], digits=4))

    cm = confusion_matrix(labels, preds)
    print("Confusion matrix (rows=actual, cols=predicted):")
    print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
    print(f"  FN={cm[1,0]}  TP={cm[1,1]}")

    ap = average_precision_score(labels, probs)
    print(f"\nAverage Precision (PR-AUC): {ap:.4f}")

    # --- Threshold optimization ---
    print(f"\nSweeping thresholds (min_recall={min_recall}) ...")
    optimal_threshold = _find_optimal_threshold(probs, labels, min_recall=min_recall)

    if optimal_threshold is None:
        print(
            f"\nsecret-detector: error: no threshold in [0.10, 0.95] satisfies "
            f"recall >= {min_recall}. The model likely needs retraining.",
            file=sys.stderr,
        )
        if update_threshold:
            print("  Config NOT updated (would encode a recall-violating threshold).", file=sys.stderr)
        sys.exit(2)

    opt_preds = [1 if p >= optimal_threshold else 0 for p in probs]
    opt_recall = recall_score(labels, opt_preds, zero_division=0)
    opt_f1 = f1_score(labels, opt_preds, zero_division=0)
    opt_prec = precision_score(labels, opt_preds, zero_division=0)
    print(f"Optimal threshold: {optimal_threshold:.2f}")
    print(f"  precision={opt_prec:.4f}  recall={opt_recall:.4f}  f1={opt_f1:.4f}")

    # --- Error analysis ---
    _print_error_analysis(probs, labels, records, optimal_threshold)

    # --- Recall check (must pass before any config write) ---
    if opt_recall < min_recall:
        print(f"\nWARNING: recall={opt_recall:.4f} is below the min_recall={min_recall} target.")
    else:
        print(f"\nRecall target met: recall={opt_recall:.4f} >= {min_recall}")

    # --- Update threshold in config ---
    if update_threshold:
        detector_cfg["decision_threshold"] = optimal_threshold
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(detector_cfg, f, indent=2)
        print(f"\nUpdated detector_config.json threshold -> {optimal_threshold:.2f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the secret detector model")
    parser.add_argument("--checkpoint", type=str, default="./output/best_model")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--update-threshold", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--min-recall", type=float, default=0.95)
    args = parser.parse_args()

    evaluate(
        checkpoint=args.checkpoint,
        data_dir=args.data_dir,
        update_threshold=args.update_threshold,
        batch_size=args.batch_size,
        min_recall=args.min_recall,
    )


if __name__ == "__main__":
    main()
