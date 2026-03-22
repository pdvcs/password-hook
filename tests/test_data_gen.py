"""Tests for data_gen.py (Phase 1)."""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import pytest

from secret_detector.data_gen import (
    _CLEAN_GENERATORS,
    _HARD_NEG_GENERATORS,
    _SECRET_GENERATORS,
    generate_dataset,
    split_dataset,
)


# ---------------------------------------------------------------------------
# All generators produce non-empty strings
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("gen", _SECRET_GENERATORS)
def test_secret_generator_nonempty(gen):
    result = gen()
    assert isinstance(result, str)
    assert len(result) > 0


@pytest.mark.parametrize("gen", _CLEAN_GENERATORS)
def test_clean_generator_nonempty(gen):
    result = gen()
    assert isinstance(result, str)
    assert len(result) > 0


@pytest.mark.parametrize("gen", _HARD_NEG_GENERATORS)
def test_hard_neg_generator_nonempty(gen):
    result = gen()
    assert isinstance(result, str)
    assert len(result) > 0


# ---------------------------------------------------------------------------
# Class balance
# ---------------------------------------------------------------------------

def test_class_balance():
    n = 1000
    samples = generate_dataset(n=n, seed=0)

    n_pos = sum(1 for s in samples if s["label"] == 1)
    n_neg = sum(1 for s in samples if s["label"] == 0)

    # Expect ~50% positive, tolerance ±5%
    assert abs(n_pos / n - 0.50) < 0.05, f"Positive ratio {n_pos/n:.2f} out of expected range"

    # Expect ~50% negative total
    assert abs(n_neg / n - 0.50) < 0.05, f"Negative ratio {n_neg/n:.2f} out of expected range"


# ---------------------------------------------------------------------------
# No label leakage — specific checks
# ---------------------------------------------------------------------------

def test_env_read_is_clean():
    """os.environ.get(...) reads should NOT be label=1."""
    from secret_detector.data_gen import _gen_env_read_python
    line = _gen_env_read_python()
    # Should contain .get( or environ, not an actual secret value
    assert "environ" in line or ".get(" in line


def test_placeholder_is_hard_neg():
    """Placeholder values should be label=0 (hard negatives)."""
    from secret_detector.data_gen import _gen_placeholder
    line = _gen_placeholder()
    # Hard negatives include placeholders like <PLACEHOLDER>, xxxxxxxx, etc.
    assert any(p in line for p in ["<", "x" * 5, "YOUR_KEY", "REPLACE"])


def test_masked_value_is_hard_neg():
    """Masked values (***) should be hard negatives."""
    from secret_detector.data_gen import _gen_masked_value
    line = _gen_masked_value()
    assert "***" in line or "****" in line


# ---------------------------------------------------------------------------
# Dataset structure
# ---------------------------------------------------------------------------

def test_dataset_records_have_required_fields():
    samples = generate_dataset(n=50, seed=1)
    for s in samples:
        assert "text" in s
        assert "label" in s
        assert s["label"] in (0, 1)
        assert isinstance(s["text"], str)
        assert len(s["text"]) > 0


def test_dataset_is_shuffled():
    """Labels shouldn't all be grouped (positives first then negatives)."""
    samples = generate_dataset(n=200, seed=7)
    labels = [s["label"] for s in samples]
    # If first 100 were all 1 and last 100 all 0, it wasn't shuffled
    first_half_pos = sum(labels[:100])
    second_half_pos = sum(labels[100:])
    # Both halves should have some positive labels
    assert first_half_pos > 0
    assert second_half_pos > 0


# ---------------------------------------------------------------------------
# JSONL output
# ---------------------------------------------------------------------------

def test_split_dataset_creates_jsonl():
    samples = generate_dataset(n=100, seed=42)
    with tempfile.TemporaryDirectory() as tmpdir:
        split_dataset(samples, val=0.1, test=0.1, output_dir=tmpdir)
        for split in ("train", "val", "test"):
            path = Path(tmpdir) / split / "data.jsonl"
            assert path.exists(), f"Missing {path}"
            lines = path.read_text().strip().splitlines()
            assert len(lines) > 0
            for line in lines:
                row = json.loads(line)
                assert "text" in row
                assert "label" in row
                assert row["label"] in (0, 1)


def test_split_dataset_sizes():
    n = 1000
    samples = generate_dataset(n=n, seed=10)
    with tempfile.TemporaryDirectory() as tmpdir:
        split_dataset(samples, val=0.1, test=0.1, output_dir=tmpdir)
        counts = {}
        for split in ("train", "val", "test"):
            path = Path(tmpdir) / split / "data.jsonl"
            counts[split] = sum(1 for _ in path.read_text().strip().splitlines())

        assert counts["test"] == int(n * 0.1)
        assert counts["val"] == int(n * 0.1)
        assert counts["train"] == n - counts["test"] - counts["val"]
        assert sum(counts.values()) == n


def test_context_wrapping_multiline():
    """Each sample should have multiple lines (wrapping applied)."""
    samples = generate_dataset(n=20, seed=5)
    for s in samples:
        assert "\n" in s["text"], "Sample should be multi-line after context wrapping"
