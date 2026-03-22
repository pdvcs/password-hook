"""Synthetic labeled dataset generator for secret detector training."""
from __future__ import annotations

import argparse
import json
import os
import random
import string
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rand_str(chars: str, length: int) -> str:
    return "".join(random.choices(chars, k=length))


def _rand_hex(length: int) -> str:
    return _rand_str(string.hexdigits[:16], length)


def _rand_b64(length: int) -> str:
    alphabet = string.ascii_letters + string.digits + "+/"
    return _rand_str(alphabet, length)


def _rand_alphanum(length: int) -> str:
    return _rand_str(string.ascii_letters + string.digits, length)


_SECRET_VAR_NAMES = [
    "password", "passwd", "pwd", "secret", "api_key", "apikey",
    "auth_token", "access_token", "db_pass", "db_password",
    "private_key", "client_secret", "app_secret",
]

_QUOTES = ['"', "'"]


def _q(value: str, quote: str | None = None) -> str:
    q = quote or random.choice(_QUOTES)
    return f"{q}{value}{q}"


# ---------------------------------------------------------------------------
# Secret generators  (label = 1)
# ---------------------------------------------------------------------------

def _gen_aws_access_key() -> str:
    key = "AKIA" + _rand_str(string.ascii_uppercase + string.digits, 16)
    var = random.choice(["AWS_ACCESS_KEY_ID", "aws_key", "access_key"])
    q = random.choice(_QUOTES)
    return f'{var} = {q}{key}{q}'


def _gen_aws_secret_key() -> str:
    secret = _rand_b64(40)
    var = random.choice(["AWS_SECRET_ACCESS_KEY", "aws_secret", "secret_key"])
    q = random.choice(_QUOTES)
    return f'{var} = {q}{secret}{q}'


def _gen_github_pat() -> str:
    token = "ghp_" + _rand_alphanum(36)
    var = random.choice(["GITHUB_TOKEN", "github_pat", "gh_token"])
    q = random.choice(_QUOTES)
    return f'{var} = {q}{token}{q}'


def _gen_github_oauth() -> str:
    token = "gho_" + _rand_alphanum(36)
    var = random.choice(["GITHUB_OAUTH", "oauth_token"])
    q = random.choice(_QUOTES)
    return f'{var} = {q}{token}{q}'


def _gen_slack_token() -> str:
    prefixes = ["xoxb", "xoxp", "xoxo", "xoxr", "xoxs"]
    token = random.choice(prefixes) + "-" + "-".join(_rand_alphanum(random.randint(8, 12)) for _ in range(3))
    var = random.choice(["SLACK_TOKEN", "slack_bot_token", "slack_api_key"])
    q = random.choice(_QUOTES)
    return f'{var} = {q}{token}{q}'


def _gen_stripe_key() -> str:
    key = "sk_live_" + _rand_alphanum(random.randint(24, 32))
    var = random.choice(["STRIPE_SECRET_KEY", "stripe_key", "payment_secret"])
    q = random.choice(_QUOTES)
    return f'{var} = {q}{key}{q}'


def _gen_python_password() -> str:
    var = random.choice(_SECRET_VAR_NAMES)
    val = _rand_alphanum(random.randint(16, 32))
    q = random.choice(_QUOTES)
    return f'{var} = {q}{val}{q}'


def _gen_js_secret() -> str:
    var = random.choice(_SECRET_VAR_NAMES)
    val = _rand_alphanum(random.randint(16, 32))
    q = random.choice(_QUOTES)
    decl = random.choice(["const", "let", "var"])
    return f'{decl} {var} = {q}{val}{q}'


def _gen_js_export_secret() -> str:
    var = random.choice(["API_KEY", "SECRET", "AUTH_TOKEN"]).upper()
    val = _rand_alphanum(random.randint(16, 32))
    q = random.choice(_QUOTES)
    return f'export const {var} = {q}{val}{q}'


def _gen_js_bearer() -> str:
    token = _rand_alphanum(random.randint(20, 40))
    return f'headers: {{ Authorization: `Bearer {token}` }}'


def _gen_java_constant() -> str:
    var = random.choice(["PASSWORD", "API_KEY", "SECRET_KEY"]).upper()
    val = _rand_alphanum(random.randint(16, 32))
    return f'private static final String {var} = "{val}";'


def _gen_go_var() -> str:
    var = random.choice(["apiKey", "secretKey", "authToken"])
    val = _rand_alphanum(random.randint(16, 32))
    q = random.choice(_QUOTES)
    return f'var {var} = {q}{val}{q}'


def _gen_ruby_env_set() -> str:
    var = random.choice(["SECRET", "API_KEY", "PASSWORD"]).upper()
    val = _rand_alphanum(random.randint(16, 32))
    q = random.choice(_QUOTES)
    return f'ENV["{var}"] = {q}{val}{q}'


def _gen_yaml_password() -> str:
    var = random.choice(["password", "api_key", "secret", "token"])
    prefixes = ["sk-", "ghp_", ""]
    val = random.choice(prefixes) + _rand_alphanum(random.randint(16, 32))
    return f"{var}: {val}"


def _gen_dotenv() -> str:
    var = random.choice(["DATABASE_PASSWORD", "API_KEY", "SECRET_KEY", "AUTH_TOKEN"])
    val = _rand_alphanum(random.randint(16, 32))
    return f"{var}={val}"


def _gen_postgres_url() -> str:
    user = random.choice(["admin", "postgres", "app"])
    pw = _rand_alphanum(random.randint(12, 24))
    host = random.choice(["db.example.com", "localhost", "postgres-prod"])
    db = random.choice(["mydb", "production", "appdb"])
    return f'DATABASE_URL = "postgres://{user}:{pw}@{host}/{db}"'


def _gen_mongodb_url() -> str:
    user = random.choice(["admin", "mongo", "app"])
    pw = _rand_alphanum(random.randint(12, 24))
    host = random.choice(["mongo.example.com", "localhost", "cluster0.mongodb.net"])
    return f'MONGO_URI = "mongodb://{user}:{pw}@{host}/mydb"'


def _gen_redis_url() -> str:
    pw = _rand_alphanum(random.randint(12, 24))
    host = random.choice(["redis.example.com", "localhost"])
    return f'REDIS_URL = "redis://default:{pw}@{host}:6379"'


def _gen_http_url_with_creds() -> str:
    user = random.choice(["admin", "user", "api"])
    # Password starts with a letter (required by regex pattern), 4+ chars
    pw = random.choice(string.ascii_letters) + _rand_alphanum(random.randint(7, 20))
    host = random.choice(["example.com", "api.service.io", "internal.company.com"])
    path = random.choice(["/api/v1", "/webhook", ""])
    return f'url = "https://{user}:{pw}@{host}{path}"'


def _gen_private_key() -> str:
    key_type = random.choice(["RSA ", "EC ", "DSA ", "OPENSSH ", ""])
    return f"-----BEGIN {key_type}PRIVATE KEY-----"


def _gen_jwt() -> str:
    header = "eyJ" + _rand_alphanum(random.randint(20, 40))
    payload = "eyJ" + _rand_alphanum(random.randint(30, 60))
    sig = _rand_alphanum(random.randint(30, 60))
    var = random.choice(["token", "jwt", "auth_token", "access_token"])
    q = random.choice(_QUOTES)
    return f'{var} = {q}{header}.{payload}.{sig}{q}'


_SECRET_GENERATORS = [
    _gen_aws_access_key,
    _gen_aws_secret_key,
    _gen_github_pat,
    _gen_github_oauth,
    _gen_slack_token,
    _gen_stripe_key,
    _gen_python_password,
    _gen_js_secret,
    _gen_js_export_secret,
    _gen_js_bearer,
    _gen_java_constant,
    _gen_go_var,
    _gen_ruby_env_set,
    _gen_yaml_password,
    _gen_dotenv,
    _gen_postgres_url,
    _gen_mongodb_url,
    _gen_redis_url,
    _gen_http_url_with_creds,
    _gen_private_key,
    _gen_jwt,
]


# ---------------------------------------------------------------------------
# Clean generators  (label = 0)
# ---------------------------------------------------------------------------

def _gen_env_read_python() -> str:
    var = random.choice(_SECRET_VAR_NAMES)
    key = var.upper()
    return f'{var} = os.environ.get("{key}")'


def _gen_env_read_js() -> str:
    var = random.choice(["API_KEY", "SECRET", "TOKEN"]).upper()
    return f'const {var.lower()} = process.env.{var}'


def _gen_vault_reference() -> str:
    path = random.choice(["secret/data/prod", "kv/api_keys", "secret/credentials"])
    return f'secret = vault.read("{path}")'


def _gen_innocent_assignment() -> str:
    assignments = [
        'port = 8080',
        'host = "localhost"',
        'timeout = 30',
        'max_retries = 3',
        'debug = True',
        'version = "1.0.0"',
        'name = "myapp"',
        'log_level = "INFO"',
    ]
    return random.choice(assignments)


def _gen_var_to_var() -> str:
    var = random.choice(_SECRET_VAR_NAMES)
    sources = [
        f"{var} = user.{var}",
        f"{var} = config.get('{var}')",
        f"{var} = settings.{var.upper()}",
        f"{var} = request.{var}",
    ]
    return random.choice(sources)


def _gen_url_no_creds() -> str:
    urls = [
        'url = "https://example.com/api/v1"',
        'endpoint = "https://api.service.io/webhook"',
        'base_url = "http://localhost:8080"',
        'api_url = "https://httpbin.org/get"',
    ]
    return random.choice(urls)


_CLEAN_GENERATORS = [
    _gen_env_read_python,
    _gen_env_read_js,
    _gen_vault_reference,
    _gen_innocent_assignment,
    _gen_var_to_var,
    _gen_url_no_creds,
]


# ---------------------------------------------------------------------------
# Hard negative generators  (label = 0, look like secrets)
# ---------------------------------------------------------------------------

def _gen_hash_constant() -> str:
    hash_val = _rand_hex(random.choice([32, 40, 64]))
    var = random.choice(["SHA256", "CHECKSUM", "HASH", "MD5"])
    q = random.choice(_QUOTES)
    return f'{var} = {q}{hash_val}{q}  # checksum'


def _gen_test_fixture() -> str:
    var = random.choice(_SECRET_VAR_NAMES)
    val = random.choice(["test123", "password123", "secret_test", "fixture_value", "dummy_secret"])
    q = random.choice(_QUOTES)
    return f'{var} = {q}{val}{q}  # nosecret'


def _gen_placeholder() -> str:
    var = random.choice(["API_KEY", "TOKEN", "SECRET"]).upper()
    placeholder = random.choice(["<PLACEHOLDER>", "xxxxxxxx", "YOUR_KEY_HERE", "REPLACE_ME"])
    q = random.choice(_QUOTES)
    return f'{var} = {q}{placeholder}{q}'


def _gen_masked_value() -> str:
    var = random.choice(_SECRET_VAR_NAMES)
    masked = "*" * random.randint(8, 16)
    q = random.choice(_QUOTES)
    return f'{var} = {q}{masked}{q}'


def _gen_uuid() -> str:
    def seg(n: int) -> str:
        return _rand_hex(n)
    uuid = f"{seg(8)}-{seg(4)}-{seg(4)}-{seg(4)}-{seg(12)}"
    var = random.choice(["id", "request_id", "trace_id", "correlation_id"])
    q = random.choice(_QUOTES)
    return f'{var} = {q}{uuid}{q}'


def _gen_comment_about_secret() -> str:
    comments = [
        "# TODO: rotate API keys",
        "# NOTE: password stored in vault",
        "# See env var SECRET_KEY for configuration",
        "// Remember to update the token before deploy",
    ]
    return random.choice(comments)


def _gen_encrypted_reference() -> str:
    var = random.choice(_SECRET_VAR_NAMES)
    return f'{var} = AES.decrypt(encrypted_blob, encryption_key)'


def _gen_url_with_port() -> str:
    user = random.choice(["admin", "user", "proxy"])
    port = random.choice([8080, 3128, 8888, 1080])
    host = random.choice(["proxy.internal", "squid.corp.com", "proxy.example.com"])
    return f'proxy_url = "https://{user}:{port}@{host}"'


def _gen_url_with_template_var() -> str:
    user = random.choice(["admin", "user"])
    var_styles = [
        "${DB_PASS}", "${PASSWORD}", "${API_KEY}",
        "#{config.password}", "#{settings.pass}",
        "{password}", "{api_key}",
    ]
    host = random.choice(["db.example.com", "api.service.io"])
    var = random.choice(var_styles)
    return f'url = f"https://{user}:{var}@{host}/db"'


def _gen_url_with_angle_placeholder() -> str:
    user = random.choice(["admin", "user"])
    host = random.choice(["example.com", "api.service.io"])
    return f'url = "https://{user}:<password>@{host}/api"'


_HARD_NEG_GENERATORS = [
    _gen_hash_constant,
    _gen_test_fixture,
    _gen_placeholder,
    _gen_masked_value,
    _gen_uuid,
    _gen_comment_about_secret,
    _gen_encrypted_reference,
    _gen_url_with_port,
    _gen_url_with_template_var,
    _gen_url_with_angle_placeholder,
]


# ---------------------------------------------------------------------------
# Context wrapping
# ---------------------------------------------------------------------------

_PYTHON_CONTEXT = [
    "import os\nimport sys\n",
    "from typing import Optional\nimport logging\n",
    "import requests\nimport json\n",
    "class Config:\n    def __init__(self):\n",
    "def setup():\n",
    "def connect():\n",
]

_JS_CONTEXT = [
    "const axios = require('axios');\n",
    "import { createClient } from './client';\n",
    "module.exports = {\n",
    "async function init() {\n",
]

_JAVA_CONTEXT = [
    "public class Config {\n",
    "import java.sql.Connection;\npublic class DatabaseUtil {\n",
]

_GO_CONTEXT = [
    "package main\nimport \"os\"\n",
    "package config\n\nfunc NewClient() {\n",
]

_YAML_CONTEXT = [
    "database:\n  host: localhost\n  port: 5432\n",
    "app:\n  name: myservice\n  debug: false\n",
]

_GENERIC_CONTEXT = [
    "",
    "# Configuration\n",
    "// Settings\n",
]


def _wrap_with_context(secret_line: str) -> str:
    n_before = random.randint(3, 10)
    n_after = random.randint(0, 3)

    context_pool = (
        _PYTHON_CONTEXT * 3 + _JS_CONTEXT + _JAVA_CONTEXT + _GO_CONTEXT
        + _YAML_CONTEXT + _GENERIC_CONTEXT
    )
    ctx_prefix = random.choice(context_pool)

    indent = random.choice(["", "    ", "  "])

    before_lines = []
    before_snippets = [
        "x = 1", "result = None", "count = 0",
        'name = "app"', "debug = False", "logger.info('connecting')",
        'host = "localhost"', "port = 5432", "timeout = 30",
    ]
    for _ in range(n_before):
        before_lines.append(f"{indent}{random.choice(before_snippets)}")

    after_lines = []
    after_snippets = [
        "return result", "pass", "logger.debug('done')",
        "conn.close()", "client.connect()", "print('ok')",
    ]
    for _ in range(n_after):
        after_lines.append(f"{indent}{random.choice(after_snippets)}")

    parts = [ctx_prefix] + before_lines + [f"{indent}{secret_line}"] + after_lines
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Dataset assembly
# ---------------------------------------------------------------------------

def generate_dataset(n: int = 50000, seed: int = 42) -> list[dict]:
    random.seed(seed)

    n_pos = int(n * 0.50)
    n_clean = int(n * 0.35)
    n_hard = n - n_pos - n_clean

    samples: list[dict] = []

    for _ in range(n_pos):
        gen = random.choice(_SECRET_GENERATORS)
        line = gen()
        text = _wrap_with_context(line)
        samples.append({"text": text, "label": 1})

    for _ in range(n_clean):
        gen = random.choice(_CLEAN_GENERATORS)
        line = gen()
        text = _wrap_with_context(line)
        samples.append({"text": text, "label": 0})

    for _ in range(n_hard):
        gen = random.choice(_HARD_NEG_GENERATORS)
        line = gen()
        text = _wrap_with_context(line)
        samples.append({"text": text, "label": 0})

    random.shuffle(samples)
    return samples


def split_dataset(
    samples: list[dict],
    val: float = 0.1,
    test: float = 0.1,
    output_dir: str = "./data",
) -> None:
    n = len(samples)
    n_test = int(n * test)
    n_val = int(n * val)

    test_samples = samples[:n_test]
    val_samples = samples[n_test : n_test + n_val]
    train_samples = samples[n_test + n_val :]

    base = Path(output_dir)
    for split_name, split_data in [("train", train_samples), ("val", val_samples), ("test", test_samples)]:
        split_dir = base / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        out_path = split_dir / "data.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for row in split_data:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"Saved {len(train_samples)} train / {len(val_samples)} val / {len(test_samples)} test"
        f" samples to {base}/"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic secret-detection dataset")
    parser.add_argument("--num-samples", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="./data")
    parser.add_argument("--val", type=float, default=0.1)
    parser.add_argument("--test", type=float, default=0.1)
    args = parser.parse_args()

    print(f"Generating {args.num_samples} samples (seed={args.seed}) ...")
    samples = generate_dataset(n=args.num_samples, seed=args.seed)
    split_dataset(samples, val=args.val, test=args.test, output_dir=args.output)


if __name__ == "__main__":
    main()
