"""Redacted Secret Scanner for AI Virtual Try-On.

Reports ONLY file path, line number, and matched rule name — NEVER prints secret values.
Use as a manual audit or Git pre-commit hook (`git config core.hooksPath .githooks`).
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {
    "node_modules",
    "venv",
    "repos",
    "models",
    "outputs",
    "uploads",
    "logs",
    "dist",
    "__pycache__",
    ".git",
    "database",
}
SCAN_EXTS = {".py", ".js", ".jsx", ".ts", ".tsx", ".html", ".json", ".bat", ".sh", ".md", ".conf"}

PATTERNS = {
    "aws_access_key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "github_token": re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    "openai_api_key": re.compile(r"sk-[A-Za-z0-9]{20,}"),
    "google_api_key": re.compile(r"AIza[0-9A-Za-z_\-]{35}"),
    "stripe_live_key": re.compile(r"sk_live_[0-9a-zA-Z]{20,}"),
    "private_key_block": re.compile(r"BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY"),
    "hardcoded_secret_assignment": re.compile(
        r"(?i)\b(api_key|secret_key|jwt_secret|client_secret|access_token|smtp_password)\s*[:=]\s*['\"][^'\"]{8,}['\"]"
    ),
}


def iter_files(staged_only: bool) -> Iterable[Path]:
    if staged_only:
        proc = subprocess.run(
            ["git", "-C", str(ROOT), "diff", "--cached", "--name-only", "--diff-filter=ACM"],
            capture_output=True,
            text=True,
            check=False,
        )
        for line in proc.stdout.splitlines():
            p = (ROOT / line.strip()).resolve()
            if p.is_file():
                yield p
        return

    import os

    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fname in filenames:
            if fname.startswith(".env") and fname != ".env.example":
                continue
            p = Path(dirpath) / fname
            if p.suffix.lower() in SCAN_EXTS:
                yield p


def scan_paths(paths: Iterable[Path]) -> List[Tuple[str, int, str]]:
    hits: List[Tuple[str, int, str]] = []
    for p in paths:
        if p.name == "scan_secrets.py":
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        rel = str(p.relative_to(ROOT))
        for lineno, line in enumerate(text.splitlines(), 1):
            for rule, rx in PATTERNS.items():
                if rx.search(line):
                    hits.append((rel, lineno, rule))
    return hits


def main() -> int:
    staged = "--staged" in sys.argv
    hits = scan_paths(iter_files(staged_only=staged))
    if not hits:
        print("SECRET_SCAN_CLEAN: 0 potential secrets found.")
        return 0
    print(f"SECRET_SCAN_WARNING: {len(hits)} potential match(es) (values redacted):")
    for rel, lineno, rule in hits:
        print(f"  - {rel}:{lineno} [{rule}]")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
