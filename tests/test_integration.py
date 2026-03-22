"""Integration tests for SecretDetectorModel.

All tests are skipped automatically when no trained model is present.
The smoke model at output_smoke/best_model/ is used if the full model
at output/best_model/ is not available.
"""
import pytest
from pathlib import Path

_REPO = Path(__file__).parent.parent
_MODEL_CANDIDATES = [
    _REPO / "output" / "best_model",
    _REPO / "output_smoke" / "best_model",
]


def _find_model() -> str | None:
    for d in _MODEL_CANDIDATES:
        if d.exists() and (d / "detector_config.json").exists():
            return str(d)
    return None


MODEL_PATH = _find_model()
pytestmark = pytest.mark.skipif(MODEL_PATH is None, reason="No trained model found")

# Snippets that should be classified as secrets (label=1 in training data)
KNOWN_SECRETS = [
    'password = "Xyz9kQ2mRpL7vNsT3wBa"',
    'API_KEY = "AbC1dEf2GhI3JkL4MnO5PqR6"',
    'secret = "tY7uWx8VzQ9rSnKpLmNj0oHg"',
    'db_password = "P@ssw0rdVeryLong12345"',
    'auth_token = "MnPqRsTuVwXyZaB1C2D3E4F5"',
]

# Snippets that should NOT be classified as secrets (label=0 in training data)
KNOWN_CLEAN = [
    'host = "localhost"',
    'port = 8080',
    'password = os.environ.get("DB_PASSWORD")',
    'url = "https://example.com/api/v1"',
    'user_id = "550e8400-e29b-41d4-a716-446655440000"',
]


def test_model_loads():
    from secret_detector.model import SecretDetectorModel
    model = SecretDetectorModel(MODEL_PATH)
    assert model.backend in ("pytorch", "onnx", "onnx_quantized")
    assert 0.0 <= model.threshold <= 1.0


def test_predict_returns_valid_probabilities():
    from secret_detector.model import SecretDetectorModel
    model = SecretDetectorModel(MODEL_PATH)
    probs = model.predict(['password = "hello123abc"'])
    assert len(probs) == 1
    assert 0.0 <= probs[0] <= 1.0


def test_predict_empty_input():
    from secret_detector.model import SecretDetectorModel
    model = SecretDetectorModel(MODEL_PATH)
    assert model.predict([]) == []


def test_batch_predict_length():
    from secret_detector.model import SecretDetectorModel
    model = SecretDetectorModel(MODEL_PATH)
    texts = KNOWN_SECRETS + KNOWN_CLEAN
    probs = model.predict(texts)
    assert len(probs) == len(texts)
    assert all(0.0 <= p <= 1.0 for p in probs)


def test_known_secrets_score_above_threshold():
    from secret_detector.model import SecretDetectorModel
    model = SecretDetectorModel(MODEL_PATH)
    probs = model.predict(KNOWN_SECRETS)
    above = sum(1 for p in probs if p > model.threshold)
    # At least 3/5 clearly-secret snippets must exceed the threshold
    assert above >= 3, (
        f"Only {above}/5 secrets scored above threshold={model.threshold:.2f}. "
        f"Probs: {[f'{p:.3f}' for p in probs]}"
    )


def test_known_clean_score_below_threshold():
    from secret_detector.model import SecretDetectorModel
    model = SecretDetectorModel(MODEL_PATH)
    probs = model.predict(KNOWN_CLEAN)
    below = sum(1 for p in probs if p <= model.threshold)
    # At least 3/5 clearly-clean snippets must be below the threshold
    assert below >= 3, (
        f"Only {below}/5 clean snippets scored below threshold={model.threshold:.2f}. "
        f"Probs: {[f'{p:.3f}' for p in probs]}"
    )
