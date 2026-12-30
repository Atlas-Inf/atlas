#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Ratchet on the number of distinct `ATLAS_*` names the crates reference.

Every `"ATLAS_…"` string literal in `crates/**/*.rs` counts once, whichever
helper reads it (`env::var`, `opt_in`, `tunable`, `env_usize`, …), so routing
a new knob through a helper does not dodge the budget. The ceiling lives in
`scripts/atlas_env_budget.txt` and only ever moves down: CI fails when the
count rises above it, and asks for the file to be lowered when pruning brings
the count below it. See #117 (repo diet) and the CONTRIBUTING rule that a
neutral opt-in arm does not merge.

While the tree is over the budget, only a change that raises the count fails,
measured against the commit it lands on (`HEAD^1`: the base of a PR's merge
commit). A check that is red on every PR tells nobody anything.

Stdlib only; the runner's system python3 suffices.
"""
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
BUDGET_FILE = ROOT / "scripts" / "atlas_env_budget.txt"
NAME = re.compile(r'"(ATLAS_[A-Z0-9_]+)"')


def names() -> set[str]:
    found: set[str] = set()
    for path in (ROOT / "crates").rglob("*.rs"):
        if "target" in path.parts:
            continue
        found.update(NAME.findall(path.read_text(encoding="utf-8", errors="replace")))
    return found


def base_names() -> set[str] | None:
    """The names at `HEAD^1`, or None when that commit is not here."""
    grep = ["git", "grep", "-hE", NAME.pattern, "HEAD^1", "--", "crates/*.rs"]
    out = subprocess.run(grep, cwd=ROOT, capture_output=True, text=True)
    return set(NAME.findall(out.stdout)) if out.returncode == 0 else None


def main() -> int:
    budget = int(BUDGET_FILE.read_text().split()[0])
    now = names()
    count = len(now)
    base = base_names() if count > budget else None
    if base is not None and count <= len(base):
        print(
            f"ATLAS_* env budget: {count} / {budget}. Over, but not raised by this change "
            f"(its base has {len(base)}). Prune towards the budget (#117)."
        )
        return 0
    if count > budget:
        if base is not None:
            print(f"This change adds: {', '.join(sorted(now - base))}")
        print(
            f"FAIL: crates reference {count} distinct ATLAS_* names, over the budget of {budget}.\n"
            "A new env knob needs an old one removed, or a CLI flag / MODEL.toml field instead.\n"
            "An opt-in arm measured neutral does not merge (CONTRIBUTING); see #117."
        )
        return 1
    if count < budget:
        print(
            f"FAIL: {count} distinct ATLAS_* names, below the budget of {budget}. "
            f"Lower scripts/atlas_env_budget.txt to {count} so the ratchet keeps the win."
        )
        return 1
    print(f"ATLAS_* env budget: {count} / {budget}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
