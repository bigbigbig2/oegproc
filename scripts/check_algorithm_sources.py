"""Review provenance of algorithm implementations without importing their code."""
from __future__ import annotations

import argparse
import ast
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = "third_party/algorithms.toml"
IMPLEMENTATIONS = ("csrc", "src/oegproc/prior", "src/oegproc/codec", "runtime_wgsl", "third_party/src")
HISTORICAL_EXEMPTIONS = frozenset({"csrc/oegproc_kernel.c", "csrc/oegproc_kernel.h"})


def local_file(root: Path, relative: str) -> bool:
    path = root / relative
    return (
        not Path(relative).is_absolute()
        and path.resolve().is_relative_to(root.resolve())
        and path.is_file()
        and path.stat().st_size > 0
    )


def implementation_paths(root: Path) -> set[str]:
    sources = set()
    for folder in IMPLEMENTATIONS:
        for path in (root / folder).rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.name == "__init__.py":
                body = ast.parse(path.read_text("utf-8")).body
                if not body or (len(body) == 1 and isinstance(body[0], ast.Expr)
                                and isinstance(body[0].value, ast.Constant)
                                and isinstance(body[0].value.value, str)):
                    continue
            rel = path.relative_to(root).as_posix()
            if rel in HISTORICAL_EXEMPTIONS:
                continue
            sources.add(rel)
    return sources


def check_sources(root: Path, *, strict: bool) -> tuple[list[str], list[str]]:
    registry = tomllib.loads((root / REGISTRY).read_text("utf-8"))
    records = registry.get("algorithm")
    if registry.get("schema") != 1 or not isinstance(records, list) or not records:
        return ["Expected schema 1 and at least one [[algorithm]] entry"], []

    errors, pending = [], []
    names, covered = set(), set()
    for index, item in enumerate(records, 1):
        if not isinstance(item, dict):
            errors.append(f"Entry {index}: expected a table")
            continue
        label = f"Entry {index}"
        for field in ("name", "entrypoint", "runtime", "differences"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                errors.append(f"{label}: missing {field}")
        name = str(item.get("name", label))
        if name in names:
            errors.append(f"Duplicate algorithm: {name}")
        names.add(name)
        files = item.get("paths")
        if not isinstance(files, list) or not files:
            errors.append(f"{name}: missing paths")
            continue
        for relative in files:
            if not isinstance(relative, str) or not local_file(root, relative):
                errors.append(f"{name}: invalid source {relative}")
            else:
                covered.add(relative)

        if item.get("status") == "pending":
            pending.append(name)
            continue
        if item.get("status") != "reviewed":
            errors.append(f"{name}: expected pending or reviewed")
        priority = item.get("priority")
        if priority not in ("P0", "P1", "P2", "P3", "P4"):
            errors.append(f"{name}: invalid priority")
        required = ["license"]
        if priority == "P4":
            required.extend(["alternatives", "rationale"])
        else:
            required.extend(["upstream", "upstream_files"])
            if not re.fullmatch(r"[a-fA-F0-9]{40}|[a-fA-F0-9]{64}", str(item.get("revision", ""))):
                errors.append(f"{name}: pin upstream commit or package SHA-256")
        for field in required:
            if not isinstance(item.get(field), str) or not item[field].strip():
                errors.append(f"{name}: missing {field}")
        for field in ("parity_test", "evidence"):
            relative = item.get(field)
            if not isinstance(relative, str) or not local_file(root, relative):
                errors.append(f"{name}: missing local {field}")
    for path in sorted(implementation_paths(root) - covered):
        errors.append(f"Unregistered implementation: {path}")
    if strict and pending:
        errors.append("Pending source reviews prevent approval")
    return errors, pending


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="Require all registered reviews to be complete")
    args = parser.parse_args()
    errors, pending = check_sources(ROOT, strict=args.strict)
    for name in pending:
        print(f"PENDING  {name}")
    for error in errors:
        print(f"ERROR    {error}")
    print(f"Source inventory: {len(errors)} errors, {len(pending)} pending. Human parity review required.")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
