#!/usr/bin/env python3
"""Validate the multi-repository layout and local Markdown links."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[1]
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")


def repository_errors() -> list[str]:
    manifest = json.loads((ROOT / "workspace-repos.json").read_text(encoding="utf-8"))
    errors: list[str] = []
    for item in manifest["repositories"]:
        path = ROOT if item["path"] == "." else ROOT / item["path"]
        if not path.is_dir():
            errors.append(f"missing repository: {item['path']}")
        elif not (path / ".git").exists():
            errors.append(f"not a Git repository: {item['path']}")
    return errors


def markdown_files() -> list[Path]:
    manifest = json.loads((ROOT / "workspace-repos.json").read_text(encoding="utf-8"))
    files: set[Path] = set()
    for item in manifest["repositories"]:
        base = ROOT if item["path"] == "." else ROOT / item["path"]
        if not base.is_dir():
            continue
        files.update(base.glob("*.md"))
        docs = base / "docs"
        if docs.is_dir():
            files.update(docs.rglob("*.md"))
    return sorted(path for path in files if path.is_file())


def link_errors() -> list[str]:
    errors: list[str] = []
    for source in markdown_files():
        text = source.read_text(encoding="utf-8")
        text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        for raw in LINK_RE.findall(text):
            target = raw.strip().strip("<>")
            if not target or target.startswith(("#", "http://", "https://", "mailto:")):
                continue
            target = unquote(target.split("#", 1)[0])
            resolved = (source.parent / target).resolve()
            if not resolved.exists():
                errors.append(f"broken link: {source.relative_to(ROOT)} -> {target}")
    return errors


def main() -> int:
    errors = repository_errors() + link_errors()
    if errors:
        for error in errors:
            print(error)
        return 1
    print(f"workspace OK: 4 repositories, {len(markdown_files())} authored Markdown files checked")
    return 0


if __name__ == "__main__":
    sys.exit(main())
