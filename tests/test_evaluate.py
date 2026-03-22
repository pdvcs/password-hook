"""Tests for evaluate.py — threshold sweep and recall constraint enforcement."""
import json

import pytest

from secret_detector.evaluate import _find_optimal_threshold


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _probs_labels(tp_prob: float = 0.9, tn_prob: float = 0.1, n: int = 100):
    """Return a perfectly separable (probs, labels) pair."""
    probs  = [tp_prob] * n + [tn_prob] * n
    labels = [1]       * n + [0]       * n
    return probs, labels


# ---------------------------------------------------------------------------
# Issue 4: _find_optimal_threshold return-type and recall-constraint fixes
# ---------------------------------------------------------------------------

def test_returns_float_when_feasible():
    probs, labels = _probs_labels()
    result = _find_optimal_threshold(probs, labels, min_recall=0.95)
    assert isinstance(result, float)


def test_returned_threshold_meets_min_recall():
    probs, labels = _probs_labels()
    threshold = _find_optimal_threshold(probs, labels, min_recall=0.95)
    assert threshold is not None
    preds = [1 if p >= threshold else 0 for p in probs]
    tp = sum(1 for p, l in zip(preds, labels) if p == 1 and l == 1)
    fn = sum(1 for p, l in zip(preds, labels) if p == 0 and l == 1)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    assert recall >= 0.95


def test_returns_none_when_no_threshold_meets_recall():
    # Positives all have prob 0.05 — below the sweep floor of 0.10.
    # At every threshold t >= 0.10, all positives are missed → recall = 0.
    probs  = [0.05] * 50 + [0.9] * 50
    labels = [1]    * 50 + [0]   * 50
    result = _find_optimal_threshold(probs, labels, min_recall=0.95)
    assert result is None


def test_returns_none_not_magic_default():
    """Regression: must not silently return 0.5 when sweep is infeasible."""
    probs  = [0.05] * 50 + [0.9] * 50
    labels = [1]    * 50 + [0]   * 50
    result = _find_optimal_threshold(probs, labels, min_recall=0.95)
    assert result != 0.5


def test_respects_custom_min_recall():
    # 80 positives at prob 0.9, 20 positives below sweep floor (prob 0.05).
    # Max achievable recall = 80/100 = 0.80.
    # → min_recall=0.95 infeasible; min_recall=0.75 feasible.
    probs  = [0.9]  * 80 + [0.05] * 20 + [0.05] * 100
    labels = [1]    * 80 + [1]    * 20 + [0]    * 100

    strict = _find_optimal_threshold(probs, labels, min_recall=0.95)
    relaxed = _find_optimal_threshold(probs, labels, min_recall=0.75)

    assert strict is None        # can't achieve 95% recall
    assert relaxed is not None   # can achieve 75% recall


def test_infeasible_threshold_blocks_config_write(tmp_path):
    """evaluate() must not write detector_config.json when sweep is infeasible."""
    from unittest.mock import MagicMock, patch

    config = {"decision_threshold": 0.5, "max_length": 128}
    config_path = tmp_path / "detector_config.json"
    config_path.write_text(json.dumps(config))

    # Create the data file so evaluate() can open it normally
    data_dir = tmp_path / "test"
    data_dir.mkdir()
    (data_dir / "data.jsonl").write_text(json.dumps({"text": "x", "label": 0}) + "\n")

    fake_probs  = [0.9] * 50 + [0.1] * 50
    fake_labels = [0]   * 50 + [1]   * 50

    with (
        patch("secret_detector.evaluate._load_model_and_tokenizer",
              return_value=(MagicMock(), MagicMock())),
        patch("secret_detector.evaluate._run_inference",
              return_value=(fake_probs, fake_labels)),
        # Force the sweep to return None — isolates the caller's guard logic
        patch("secret_detector.evaluate._find_optimal_threshold", return_value=None),
    ):
        from secret_detector.evaluate import evaluate
        with pytest.raises(SystemExit) as exc_info:
            evaluate(
                checkpoint=str(tmp_path),
                data_dir=str(tmp_path),
                update_threshold=True,
            )

    assert exc_info.value.code not in (0, 1)
    # Config on disk must be unchanged
    saved = json.loads(config_path.read_text())
    assert saved["decision_threshold"] == 0.5
