"""Tests for regex_layer — each pattern has ≥2 positive and ≥2 negative cases."""
import pytest
from secret_detector.regex_layer import Finding, regex_scan, shannon_entropy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def found(text: str) -> bool:
    return bool(regex_scan(text))


def descriptions(text: str) -> list[str]:
    return [f.description for f in regex_scan(text)]


# ---------------------------------------------------------------------------
# AWS Access Key ID
# ---------------------------------------------------------------------------

def test_aws_key_id_positive():
    assert found("key = 'AKIAIOSFODNN7EXAMPLE'")
    assert found("AKIAIOSFODNN7EXAMPLE123")  # inline, no quotes


def test_aws_key_id_negative():
    assert not found("BKIAIOSFODNN7EXAMPL")   # wrong prefix
    assert not found("AKIA123")               # too short (< 16 chars after prefix)


# ---------------------------------------------------------------------------
# GitHub PAT
# ---------------------------------------------------------------------------

def test_github_pat_positive():
    assert found("token = 'ghp_" + "A" * 36 + "'")
    assert found("Authorization: Bearer ghp_" + "b" * 36)


def test_github_pat_negative():
    assert not found("ghp_short")
    assert not found("ghp_" + "A" * 35)  # exactly one char short


# ---------------------------------------------------------------------------
# GitHub OAuth Token
# ---------------------------------------------------------------------------

def test_github_oauth_positive():
    assert found("gho_" + "X" * 36)
    assert found("export TOKEN=gho_" + "Y" * 36)


def test_github_oauth_negative():
    assert not found("gho_" + "X" * 35)
    assert not found("gho_")


# ---------------------------------------------------------------------------
# Slack Token
# ---------------------------------------------------------------------------

def test_slack_token_positive():
    assert found("xoxb-1234567890-abcdefghij")
    assert found("token = 'xoxp-abc-def-ghi-jkl-mno'")


def test_slack_token_negative():
    assert not found("xoxa-short")      # 'a' not in [bpors]
    assert not found("xoxb-tiny")       # too short after dash


# ---------------------------------------------------------------------------
# Stripe Secret Key
# ---------------------------------------------------------------------------

def test_stripe_key_positive():
    assert found("sk_live_" + "a" * 24)
    assert found("STRIPE_KEY=sk_live_" + "Z" * 30)


def test_stripe_key_negative():
    assert not found("sk_test_" + "a" * 24)   # test key, not live
    assert not found("sk_live_short")          # too short


# ---------------------------------------------------------------------------
# Generic hardcoded secret (keyword + high-entropy value)
# ---------------------------------------------------------------------------

def test_generic_secret_positive():
    assert found('password = "supersecretvalue1234"')
    assert found("api_key: 'abcdefghij1234567890'")


def test_generic_secret_negative():
    assert not found('password = os.environ["PASSWORD"]')   # env var read
    assert not found("password = 'tooshort'")               # value < 16 chars


# ---------------------------------------------------------------------------
# Entropy gate (generic keyword pattern only)
# ---------------------------------------------------------------------------

def test_entropy_helper_empty():
    assert shannon_entropy("") == 0.0


def test_entropy_helper_uniform():
    # All same character → entropy = 0
    assert shannon_entropy("aaaa") == 0.0


def test_entropy_helper_max():
    # All unique characters → entropy = log2(n)
    import math
    s = "abcdefghij1234567890"  # 20 unique chars
    assert abs(shannon_entropy(s) - math.log2(20)) < 1e-9


def test_entropy_gate_filters_low_entropy():
    # "passwordpassword" has entropy ≈ 2.75 — should be suppressed
    assert not found('password = "passwordpassword"')
    assert not found("secret = 'aaaaaaaaaaaaaaaa'")  # entropy = 0


def test_entropy_gate_passes_high_entropy():
    # "supersecretvalue1234" has entropy ≈ 3.62 — should still be flagged
    assert found('password = "supersecretvalue1234"')


def test_entropy_gate_does_not_affect_other_patterns():
    # AWS keys and GitHub tokens bypass the entropy gate entirely
    assert found("key = 'AKIAIOSFODNN7EXAMPLE'")
    assert found("token = 'ghp_" + "A" * 36 + "'")


# ---------------------------------------------------------------------------
# Connection strings
# ---------------------------------------------------------------------------

def test_connection_string_positive():
    assert found("postgres://admin:s3cr3tpass@db.example.com/mydb")
    assert found("mongodb://user:longpassword@host:27017/db")


def test_connection_string_negative():
    assert not found("postgres://admin:short@db")      # password < 8 chars
    assert not found("ftp://user:longpassword@host")   # ftp scheme not in the list


# ---------------------------------------------------------------------------
# HTTP/HTTPS URL with inline password
# ---------------------------------------------------------------------------

def test_http_url_inline_password_positive():
    assert found("url = 'https://user:secretpass@example.com'")
    assert found("endpoint = 'http://admin:hunter2abc@internal.host/api'")


def test_http_url_inline_password_negative():
    assert not found("url = 'https://example.com/path'")              # no credentials
    assert not found("url = f'https://{user}:{password}@host'")       # f-string interpolation
    assert not found("url = 'https://user:${DB_PASS}@host'")          # shell template
    assert not found("url = 'https://user:<password>@host'")          # angle-bracket placeholder
    assert not found("url = 'https://user:8080@proxy.internal'")      # port number


# ---------------------------------------------------------------------------
# Private keys
# ---------------------------------------------------------------------------

def test_private_key_positive():
    assert found("-----BEGIN RSA PRIVATE KEY-----")
    assert found("-----BEGIN PRIVATE KEY-----")


def test_private_key_negative():
    assert not found("-----BEGIN PUBLIC KEY-----")
    assert not found("BEGIN RSA PRIVATE KEY")   # missing dashes


# ---------------------------------------------------------------------------
# JWT
# ---------------------------------------------------------------------------

def test_jwt_positive():
    header  = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
    payload = "eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIiwiaWF0IjoxNTE2MjM5MDIyfQ"
    sig     = "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    assert found(f"token = '{header}.{payload}.{sig}'")
    assert found(f"Bearer {header}.{payload}.{sig}")


def test_jwt_negative():
    assert not found("eyJhbGci.short.sig")
    assert not found("not.a.jwt")


# ---------------------------------------------------------------------------
# nosecret suppression
# ---------------------------------------------------------------------------

def test_nosecret_hash():
    assert not found('password = "supersecretvalue1234"  # nosecret')


def test_nosecret_double_slash():
    assert not found('password = "supersecretvalue1234"  // nosecret')


def test_nosecret_block_comment():
    assert not found('password = "supersecretvalue1234"  /* nosecret */')


def test_nosecret_case_insensitive():
    assert not found('password = "supersecretvalue1234"  # NOSECRET')


def test_nosecret_only_suppresses_its_own_line():
    text = 'password = "supersecretvalue1234"  # nosecret\npassword = "anothersecretvalue56"'
    findings = regex_scan(text)
    assert len(findings) == 1
    assert findings[0].line_number == 2


# ---------------------------------------------------------------------------
# Line numbers
# ---------------------------------------------------------------------------

def test_line_number_first_line():
    findings = regex_scan("AKIAIOSFODNN7EXAMPLE123")
    assert findings[0].line_number == 1


def test_line_number_not_first_line():
    text = "clean = 'nothing here'\npassword = 'supersecretvalue1234'\nmore = 'clean'"
    findings = regex_scan(text)
    assert findings[0].line_number == 2


# ---------------------------------------------------------------------------
# matched_text truncation
# ---------------------------------------------------------------------------

def test_matched_text_truncated_to_40():
    # AWS key followed by extra chars — match itself is exactly 20 chars but
    # embed it in a long line to exercise the truncation path.
    long_key = "AKIAIOSFODNN7EXAMPLE" + "A" * 30   # 50-char AWS-like string
    findings = regex_scan(long_key)
    assert findings
    assert all(len(f.matched_text) <= 40 for f in findings)


def test_matched_text_not_truncated_when_short():
    # AWS pattern matches exactly 20 chars (AKIA + 16 uppercase/digits).
    findings = regex_scan("AKIAIOSFODNN7EXAMPLE123")
    assert findings
    assert findings[0].matched_text == "AKIAIOSFODNN7EXAMPLE"  # trailing '123' outside match
    assert len(findings[0].matched_text) <= 40
