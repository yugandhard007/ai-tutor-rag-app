"""Step 1: sparse-clone each documentation repo at its pinned commit.

Only the docs folders (and, where needed, the package source for API pages)
are checked out, so the download stays small.

    python -m tutor.ingest.fetch
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from tutor.settings import CHECKOUT_DIR, SOURCES, Source


def _git(args: list[str], cwd: Path | None = None) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


def fetch_source(source: Source) -> Path:
    """Shallow, sparse fetch of exactly the pinned commit."""
    target = CHECKOUT_DIR / source.key
    if not (target / ".git").exists():
        target.mkdir(parents=True, exist_ok=True)
        _git(["init", "--quiet"], cwd=target)
        _git(["remote", "add", "origin", source.repo], cwd=target)
        _git(["sparse-checkout", "init", "--cone"], cwd=target)
    _git(["sparse-checkout", "set", *source.docs_dirs], cwd=target)
    _git(["fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin", source.commit], cwd=target)
    _git(["checkout", "--quiet", "--force", "FETCH_HEAD"], cwd=target)
    return target


def main() -> None:
    for source in SOURCES.values():
        path = fetch_source(source)
        n_files = sum(1 for p in (path / source.docs_root).rglob("*") if p.suffix in source.extensions)
        print(f"{source.key:12s} {source.commit}  {n_files:4d} doc files  -> {path}")


if __name__ == "__main__":
    main()
