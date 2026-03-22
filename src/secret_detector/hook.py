"""Pre-commit hook entry point for the secret detector."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from secret_detector.regex_layer import Finding, regex_scan

_RED    = "\033[91m"
_YELLOW = "\033[93m"
_CYAN   = "\033[96m"
_BOLD   = "\033[1m"
_RESET  = "\033[0m"

# Default model search paths (tried in order)
_DEFAULT_MODEL_DIRS = [
    Path("output") / "best_model",
]


@dataclass
class Hunk:
    file: str
    text: str        # added lines only, joined by \n
    start_line: int  # line number in the new file where this hunk begins


def _get_staged_diff() -> str:
    try:
        result = subprocess.run(
            ["git", "diff", "--cached", "--unified=3", "--diff-filter=ACMR"],
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        print("secret-detector: error: git not found on PATH", file=sys.stderr)
        sys.exit(2)
    if result.returncode != 0:
        msg = result.stderr.strip() or "(no stderr)"
        print(
            f"secret-detector: error: git diff failed (exit {result.returncode}): {msg}",
            file=sys.stderr,
        )
        sys.exit(2)
    return result.stdout


def _parse_hunks(diff: str) -> list[Hunk]:
    """Parse a unified diff into Hunk objects containing only added lines."""
    hunks: list[Hunk] = []
    current_file = ""
    hunk_lines: list[str] = []
    hunk_start = 1

    def _flush() -> None:
        nonlocal hunk_lines
        if hunk_lines and current_file:
            hunks.append(Hunk(file=current_file, text="\n".join(hunk_lines), start_line=hunk_start))
        hunk_lines = []

    for line in diff.splitlines():
        if line.startswith("+++ b/"):
            _flush()
            current_file = line[6:]
        elif line.startswith("Binary files"):
            continue
        elif line.startswith("@@ "):
            _flush()
            try:
                # @@ -old_start,old_count +new_start,new_count @@ ...
                plus_part = line.split("+")[1].split(" ")[0]
                hunk_start = int(plus_part.split(",")[0])
            except (IndexError, ValueError):
                hunk_start = 1
        elif line.startswith("+") and not line.startswith("+++"):
            hunk_lines.append(line[1:])  # strip leading '+'

    _flush()
    return hunks


def _load_ml_model(model_dir: str | None):
    """Try to load SecretDetectorModel; return None if unavailable.

    Distinguishes two failure modes:
    - Model directory not found → silent None (normal: no model installed).
    - Model directory exists but load crashes:
        * explicit --model-dir → hard error, exit 2.
        * default search path  → warning to stderr, fall back to regex-only.
    """
    try:
        from secret_detector.model import SecretDetectorModel
    except ImportError:
        return None

    explicit = model_dir is not None
    search_dirs: list[Path] = [Path(model_dir)] if explicit else list(_DEFAULT_MODEL_DIRS)

    for d in search_dirs:
        if d.exists() and (d / "detector_config.json").exists():
            try:
                return SecretDetectorModel(str(d))
            except Exception as exc:
                if explicit:
                    print(
                        f"secret-detector: error: failed to load model from {d}: {exc}",
                        file=sys.stderr,
                    )
                    sys.exit(2)
                print(
                    f"secret-detector: warning: model found at {d} but failed to load "
                    f"({exc}); falling back to regex-only. Pass --no-ml to suppress.",
                    file=sys.stderr,
                )
                return None
    return None


def _ml_finding(hunk: Hunk, prob: float) -> Finding:
    preview = hunk.text[:40].replace("\n", " ")
    return Finding(
        source="ML",
        description="ML-detected secret",
        matched_text=preview,
        confidence=round(prob, 4),
        line_number=hunk.start_line,
    )


def _scan_text(text: str, ml_model, threshold: float, filename: str) -> list[tuple[str, Finding]]:
    """Regex-first scan of a flat text block; fall through to ML if no hits."""
    results: list[tuple[str, Finding]] = []
    regex_findings = regex_scan(text)
    if regex_findings:
        for f in regex_findings:
            results.append((filename, f))
    elif ml_model is not None:
        probs = ml_model.predict([text])
        if probs[0] >= threshold:
            hunk = Hunk(file=filename, text=text, start_line=1)
            results.append((filename, _ml_finding(hunk, probs[0])))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect hardcoded secrets in staged changes.")
    parser.add_argument("--files", nargs="+", metavar="FILE", help="Scan specific files instead of git diff")
    parser.add_argument("--stdin",      action="store_true",  help="Read from stdin")
    parser.add_argument("--model-dir",  metavar="PATH",       help="Override model directory")
    parser.add_argument("--no-ml",      action="store_true",  help="Regex-only mode; skip ML model")
    parser.add_argument("--threshold",  type=float, default=None, metavar="FLOAT",
                        help="Confidence threshold override (default: from detector_config.json or 0.5)")
    parser.add_argument("--json",       action="store_true", dest="json_output", help="Emit JSON instead of coloured text")
    args = parser.parse_args()

    # Load ML model once (unless --no-ml)
    ml_model = None
    if not args.no_ml:
        ml_model = _load_ml_model(args.model_dir)

    # Determine effective threshold
    if args.threshold is not None:
        threshold = args.threshold
    elif ml_model is not None:
        threshold = ml_model.threshold
    else:
        threshold = 0.5

    all_findings: list[tuple[str, Finding]] = []  # (filename, finding)
    read_errors: list[str] = []

    if args.stdin:
        text = sys.stdin.read()
        all_findings.extend(_scan_text(text, ml_model, threshold, "<stdin>"))

    elif args.files:
        for path in args.files:
            try:
                with open(path, encoding="utf-8", errors="replace") as fh:
                    text = fh.read()
            except OSError as exc:
                read_errors.append(f"{path}: {exc}")
                continue
            all_findings.extend(_scan_text(text, ml_model, threshold, path))

    else:
        diff = _get_staged_diff()
        for hunk in _parse_hunks(diff):
            regex_findings = regex_scan(hunk.text)
            if regex_findings:
                for f in regex_findings:
                    f.line_number += hunk.start_line - 1
                    all_findings.append((hunk.file, f))
            elif ml_model is not None:
                probs = ml_model.predict([hunk.text])
                if probs[0] >= threshold:
                    all_findings.append((hunk.file, _ml_finding(hunk, probs[0])))

    # --- output ---
    if args.json_output:
        output = [
            {
                "file":         filename,
                "source":       f.source,
                "description":  f.description,
                "matched_text": f.matched_text,
                "confidence":   f.confidence,
                "line_number":  f.line_number,
            }
            for filename, f in all_findings
        ]
        print(json.dumps(output, indent=2))
    else:
        for filename, f in all_findings:
            print(
                f"{_BOLD}{_RED}[{f.source}]{_RESET} "
                f"{_CYAN}{filename}:{f.line_number}{_RESET} "
                f"{_YELLOW}{f.description}{_RESET} "
                f"— {repr(f.matched_text)}"
            )
        if all_findings:
            print(
                f"\n{_BOLD}Add `# nosecret` to suppress, "
                f"or `git commit --no-verify` to bypass.{_RESET}"
            )

    if read_errors:
        for msg in read_errors:
            print(f"secret-detector: error: cannot read file: {msg}", file=sys.stderr)
        sys.exit(2)

    sys.exit(1 if all_findings else 0)


if __name__ == "__main__":
    main()
