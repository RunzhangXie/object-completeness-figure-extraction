"""Check the public tree for accidental credentials, local paths, and syntax errors."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".json", ".jsonl", ".csv", ".md", ".txt", ".cff", ".gitignore"}
FORBIDDEN = [
    re.compile(r"[A-Za-z]:[\\/]Users[\\/]", re.I),
    re.compile(r"[A-Za-z]:[\\/]Harness[\\/]", re.I),
    re.compile(r"[A-Za-z]:[\\/]Kimi[\\/]", re.I),
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
]
errors = []
checked_text = 0
checked_python = 0
for path in ROOT.rglob("*"):
    if not path.is_file() or ".git" in path.parts or "results" in path.parts:
        continue
    rel = path.relative_to(ROOT).as_posix()
    if path.suffix == ".py":
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError as exc:
            errors.append(f"{rel}: Python syntax: {exc}")
        checked_python += 1
    if path.suffix.lower() in TEXT_SUFFIXES or path.name in {"LICENSE", "LICENSE-CONTENT", ".gitignore"}:
        text = path.read_text(encoding="utf-8", errors="replace")
        checked_text += 1
        for pattern in FORBIDDEN:
            if pattern.search(text):
                errors.append(f"{rel}: matches forbidden pattern {pattern.pattern!r}")
        if "Weida" + " Hu" in text or "wdhu" + "@" in text:
            errors.append(f"{rel}: obsolete second-author information")

report = {
    "status": "PASS" if not errors else "FAIL",
    "text_files_checked": checked_text,
    "python_files_parsed": checked_python,
    "errors": errors,
}
print(json.dumps(report, ensure_ascii=False, indent=2))
raise SystemExit(0 if not errors else 1)
