"""Tests for hook.py — diff parsing, scanning pipeline, CLI flags."""
import json
import subprocess
import sys
import types
from unittest.mock import MagicMock, patch

import pytest

from secret_detector.hook import Hunk, _get_staged_diff, _load_ml_model, _parse_hunks
from secret_detector.regex_layer import regex_scan

# ---------------------------------------------------------------------------
# Sample unified diff
# ---------------------------------------------------------------------------

SAMPLE_DIFF = """\
diff --git a/config.py b/config.py
index 1234567..abcdefg 100644
--- a/config.py
+++ b/config.py
@@ -1,3 +1,4 @@
 import os
+password = "realSecret123xyz"
 host = "localhost"
 port = 8080
"""


# ---------------------------------------------------------------------------
# Diff parsing
# ---------------------------------------------------------------------------

def test_parse_hunks_extracts_correct_file():
    hunks = _parse_hunks(SAMPLE_DIFF)
    assert len(hunks) == 1
    assert hunks[0].file == "config.py"


def test_parse_hunks_contains_added_line():
    hunks = _parse_hunks(SAMPLE_DIFF)
    assert 'password = "realSecret123xyz"' in hunks[0].text


def test_parse_hunks_excludes_context_lines():
    hunks = _parse_hunks(SAMPLE_DIFF)
    # Context lines (no leading '+') should not appear in hunk text
    assert "import os" not in hunks[0].text
    assert "host" not in hunks[0].text


def test_parse_hunks_start_line():
    hunks = _parse_hunks(SAMPLE_DIFF)
    assert hunks[0].start_line == 1  # +1,4 in the @@ header


def test_parse_hunks_multiple_files():
    diff = (
        "diff --git a/a.py b/a.py\n"
        "+++ b/a.py\n"
        "@@ -1,1 +1,2 @@\n"
        "+secret_a = 'valueA'\n"
        "diff --git a/b.py b/b.py\n"
        "+++ b/b.py\n"
        "@@ -1,1 +2,2 @@\n"
        "+secret_b = 'valueB'\n"
    )
    hunks = _parse_hunks(diff)
    files = [h.file for h in hunks]
    assert "a.py" in files
    assert "b.py" in files


def test_parse_hunks_binary_file_skipped():
    diff = (
        "+++ b/image.png\n"
        "Binary files a/image.png and b/image.png differ\n"
    )
    hunks = _parse_hunks(diff)
    # No added lines from a binary file
    assert all(h.text.strip() == "" or h.file != "image.png" for h in hunks)


# ---------------------------------------------------------------------------
# Scanning — direct regex_scan calls (unit-level)
# ---------------------------------------------------------------------------

def test_hardcoded_password_flagged():
    findings = regex_scan('password = "realSecret123xyz"')
    assert findings


def test_env_var_read_not_flagged():
    findings = regex_scan('password = os.environ["PASSWORD"]')
    assert not findings


def test_nosecret_suppression():
    findings = regex_scan('password = "realSecret123xyz"  # nosecret')
    assert not findings


# ---------------------------------------------------------------------------
# CLI — subprocess tests
# ---------------------------------------------------------------------------

def _run_hook(*args, stdin_text: str | None = None) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "secret_detector.hook", *args]
    return subprocess.run(
        cmd,
        input=stdin_text,
        capture_output=True,
        text=True,
    )


def test_exit_1_on_finding(tmp_path):
    f = tmp_path / "secrets.py"
    f.write_text('password = "realSecret123xyz"\n')
    result = _run_hook("--no-ml", "--files", str(f))
    assert result.returncode == 1


def test_exit_0_on_clean_file(tmp_path):
    f = tmp_path / "clean.py"
    f.write_text('host = "localhost"\nport = 8080\n')
    result = _run_hook("--no-ml", "--files", str(f))
    assert result.returncode == 0


def test_no_ml_mode_requires_no_model(tmp_path):
    """--no-ml must work even when no ML model is present."""
    f = tmp_path / "clean.py"
    f.write_text('x = 1\n')
    result = _run_hook("--no-ml", "--files", str(f))
    assert result.returncode == 0


def test_json_output_is_valid_json(tmp_path):
    f = tmp_path / "secrets.py"
    f.write_text('password = "realSecret123xyz"\n')
    result = _run_hook("--no-ml", "--json", "--files", str(f))
    data = json.loads(result.stdout)
    assert isinstance(data, list)
    assert len(data) > 0


def test_json_output_shape(tmp_path):
    f = tmp_path / "secrets.py"
    f.write_text('password = "realSecret123xyz"\n')
    result = _run_hook("--no-ml", "--json", "--files", str(f))
    data = json.loads(result.stdout)
    entry = data[0]
    assert "file" in entry
    assert "description" in entry
    assert "matched_text" in entry
    assert "line_number" in entry


def test_stdin_mode_finding():
    result = _run_hook("--no-ml", "--stdin", stdin_text='password = "realSecret123xyz"\n')
    assert result.returncode == 1


def test_stdin_mode_clean():
    result = _run_hook("--no-ml", "--stdin", stdin_text='host = "localhost"\n')
    assert result.returncode == 0


def test_json_clean_file_empty_array(tmp_path):
    f = tmp_path / "clean.py"
    f.write_text('host = "localhost"\n')
    result = _run_hook("--no-ml", "--json", "--files", str(f))
    data = json.loads(result.stdout)
    assert data == []


# ---------------------------------------------------------------------------
# Issue 3: --files unreadable-file error handling
# ---------------------------------------------------------------------------

def test_files_nonexistent_path_exits_nonzero(tmp_path):
    result = _run_hook("--no-ml", "--files", str(tmp_path / "does_not_exist.py"))
    assert result.returncode not in (0, 1)


def test_files_nonexistent_path_prints_error(tmp_path):
    result = _run_hook("--no-ml", "--files", str(tmp_path / "does_not_exist.py"))
    assert "error" in result.stderr.lower()


def test_files_scans_readable_before_failing(tmp_path):
    """Findings from readable files are reported even when another path fails."""
    good = tmp_path / "secrets.py"
    good.write_text('password = "realSecret123xyz"\n')
    result = _run_hook("--no-ml", "--json", "--files", str(good), str(tmp_path / "missing.py"))
    # exit 2: scan error (not 0=clean, not 1=findings-only)
    assert result.returncode not in (0, 1)
    # finding from the readable file IS in the JSON output
    data = json.loads(result.stdout)
    assert len(data) > 0
    # error about the unreadable file is on stderr
    assert "missing.py" in result.stderr


# ---------------------------------------------------------------------------
# Issue 1: _get_staged_diff fail-open fixes
# ---------------------------------------------------------------------------

def _make_run_result(returncode: int, stdout: str = "", stderr: str = "") -> MagicMock:
    r = MagicMock()
    r.returncode = returncode
    r.stdout = stdout
    r.stderr = stderr
    return r


def test_get_staged_diff_nonzero_returncode_exits():
    with patch("secret_detector.hook.subprocess.run",
               return_value=_make_run_result(128, stderr="fatal: not a git repository")):
        with pytest.raises(SystemExit) as exc_info:
            _get_staged_diff()
    assert exc_info.value.code not in (0, 1)


def test_get_staged_diff_nonzero_returncode_prints_stderr(capsys):
    with patch("secret_detector.hook.subprocess.run",
               return_value=_make_run_result(128, stderr="fatal: not a git repository")):
        with pytest.raises(SystemExit):
            _get_staged_diff()
    assert "fatal: not a git repository" in capsys.readouterr().err


def test_get_staged_diff_git_not_found_exits():
    with patch("secret_detector.hook.subprocess.run", side_effect=FileNotFoundError):
        with pytest.raises(SystemExit) as exc_info:
            _get_staged_diff()
    assert exc_info.value.code not in (0, 1)


def test_get_staged_diff_git_not_found_prints_error(capsys):
    with patch("secret_detector.hook.subprocess.run", side_effect=FileNotFoundError):
        with pytest.raises(SystemExit):
            _get_staged_diff()
    assert "git not found" in capsys.readouterr().err


def test_hook_exits_nonzero_outside_git_repo(tmp_path):
    """CLI-level: running in a non-git directory must not exit 0."""
    result = subprocess.run(
        [sys.executable, "-m", "secret_detector.hook", "--no-ml"],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
    )
    assert result.returncode not in (0, 1)
    assert result.stderr  # must emit a message


# ---------------------------------------------------------------------------
# Issue 2: ML load failure visibility fixes
# ---------------------------------------------------------------------------

def _make_mock_model_module(side_effect: Exception) -> types.ModuleType:
    """Return a fake secret_detector.model module whose SecretDetectorModel raises."""
    mod = types.ModuleType("secret_detector.model")
    mod.SecretDetectorModel = MagicMock(side_effect=side_effect)  # type: ignore[attr-defined]
    return mod


def test_explicit_model_dir_load_failure_exits(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "detector_config.json").write_text("{}")

    mod = _make_mock_model_module(RuntimeError("corrupt weights"))
    with patch.dict("sys.modules", {"secret_detector.model": mod}):
        with pytest.raises(SystemExit) as exc_info:
            _load_ml_model(str(model_dir))
    assert exc_info.value.code not in (0, 1)


def test_explicit_model_dir_load_failure_prints_error(tmp_path, capsys):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "detector_config.json").write_text("{}")

    mod = _make_mock_model_module(RuntimeError("corrupt weights"))
    with patch.dict("sys.modules", {"secret_detector.model": mod}):
        with pytest.raises(SystemExit):
            _load_ml_model(str(model_dir))
    assert "error" in capsys.readouterr().err.lower()


def test_implicit_model_load_failure_returns_none(tmp_path):
    import secret_detector.hook as hook_module

    model_dir = tmp_path / "best_model"
    model_dir.mkdir()
    (model_dir / "detector_config.json").write_text("{}")

    mod = _make_mock_model_module(RuntimeError("corrupt weights"))
    with patch.dict("sys.modules", {"secret_detector.model": mod}):
        with patch.object(hook_module, "_DEFAULT_MODEL_DIRS", [model_dir]):
            result = _load_ml_model(None)
    assert result is None


def test_implicit_model_load_failure_warns(tmp_path, capsys):
    import secret_detector.hook as hook_module

    model_dir = tmp_path / "best_model"
    model_dir.mkdir()
    (model_dir / "detector_config.json").write_text("{}")

    mod = _make_mock_model_module(RuntimeError("corrupt weights"))
    with patch.dict("sys.modules", {"secret_detector.model": mod}):
        with patch.object(hook_module, "_DEFAULT_MODEL_DIRS", [model_dir]):
            _load_ml_model(None)
    assert "warning" in capsys.readouterr().err.lower()
