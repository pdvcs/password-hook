from __future__ import annotations

import math
import re
from dataclasses import dataclass


@dataclass
class Finding:
    source: str
    description: str
    matched_text: str  # truncated to 40 chars
    confidence: float
    line_number: int


# Patterns are checked in order; first match per line wins.
# Password in HTTP/HTTPS URLs: require the password to start with a letter so
# that port numbers (e.g. user:8080@proxy) and template variables
# (${VAR}, <placeholder>) are not flagged at the regex layer.
PATTERNS: list[tuple[str, str]] = [
    # AWS
    (r"AKIA[0-9A-Z]{16}", "AWS Access Key ID"),
    (r"(?i)aws.{0,20}['\"][0-9a-zA-Z/+]{40}['\"]", "AWS Secret Access Key"),
    # GitHub
    (r"ghp_[A-Za-z0-9]{36}", "GitHub PAT"),
    (r"gho_[A-Za-z0-9]{36}", "GitHub OAuth Token"),
    (r"github_pat_[A-Za-z0-9_]{82}", "GitHub Fine-Grained PAT"),
    # Slack
    (r"xox[bpors]-[A-Za-z0-9\-]{10,}", "Slack Token"),
    # Stripe
    (r"sk_live_[A-Za-z0-9]{24,}", "Stripe Secret Key"),
    # Generic keyword + high-entropy value
    (
        r'(?i)(password|passwd|pwd|secret|token|api_key|apikey)'
        r'\s*[=:]\s*["\'][A-Za-z0-9+/=_\-]{16,}["\']',
        "Hardcoded secret",
    ),
    # Connection strings (postgres, mysql, etc.)
    (r"(?i)(postgres|mysql|mongodb|redis|amqp)://\w+:[^@\s]{8,}@", "Connection string with password"),
    # HTTP/HTTPS URLs with inline credentials.
    # Password must start with a letter to exclude port numbers and template vars.
    (r"https?://[^@\s/:]+:[A-Za-z][A-Za-z0-9+/=_\-]{3,}@[^\s/]+", "HTTP URL with inline password"),
    # Private keys
    (r"-----BEGIN (RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----", "Private key"),
    # JWT (three base64url segments separated by dots)
    (
        r"eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",
        "JWT Token",
    ),
]

_NOSECRET = re.compile(r"#\s*nosecret|//\s*nosecret|/\*\s*nosecret\s*\*/", re.IGNORECASE)
_COMPILED = [(re.compile(pat), desc) for pat, desc in PATTERNS]

# Entropy gate applied only to the generic keyword pattern to filter low-entropy
# false positives like `password = "exampleexample"` in --no-ml mode.
_ENTROPY_THRESHOLD = 3.5
_ENTROPY_DESCRIPTIONS = frozenset({"Hardcoded secret"})
_QUOTED_VALUE = re.compile(r"""["']([A-Za-z0-9+/=_\-]{16,})["']""")


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    freq: dict[str, int] = {}
    for c in s:
        freq[c] = freq.get(c, 0) + 1
    n = len(s)
    return -sum((count / n) * math.log2(count / n) for count in freq.values())


def regex_scan(text: str) -> list[Finding]:
    findings: list[Finding] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if _NOSECRET.search(line):
            continue
        for pattern, description in _COMPILED:
            m = pattern.search(line)
            if m:
                matched = m.group(0)
                if description in _ENTROPY_DESCRIPTIONS:
                    val = _QUOTED_VALUE.search(matched)
                    if val and shannon_entropy(val.group(1)) < _ENTROPY_THRESHOLD:
                        break
                findings.append(
                    Finding(
                        source="REGEX",
                        description=description,
                        matched_text=matched[:40],
                        confidence=1.0,
                        line_number=lineno,
                    )
                )
                break  # one finding per line
    return findings
