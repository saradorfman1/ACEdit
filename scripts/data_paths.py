"""Image paths in the DOCCI / CommonCatalog manifests are relative to the manifest's own directory (as in every training
manifest, `editing_dmd.dataset`), e.g. `../../data/docci_subset/real/<id>.png` from `manifests/docci/`. The data
scripts write them that way and resolve them that way."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def resolve_image(path: str | os.PathLike, manifest: str | os.PathLike) -> Path:
    """`path` as recorded in `manifest`: absolute as it is, relative against the manifest's directory."""
    p = Path(path)
    return p if p.is_absolute() else Path(manifest).parent / p


def manifest_relative(path: str | os.PathLike, manifest: str | os.PathLike) -> str:
    """How `manifest` records the image at `path`: relative to the manifest's directory."""
    # abspath, not resolve(): a symlinked data/ must not leak its target into the manifests
    return os.path.relpath(os.path.abspath(path), os.path.dirname(os.path.abspath(manifest)))


def repo_relative(value) -> str:
    """`value` for a record committed to the repo: a path under the repository root relative to it, anything else as
    str(value); a path outside the repository as its name only. Keeps the user's absolute paths out of summaries."""
    if not isinstance(value, Path):
        return str(value)
    absolute = os.path.abspath(value)  # not resolve(): a symlinked .cache/ or data/ inside the repo stays repo-relative
    for root in {str(ROOT), os.path.abspath(Path(__file__).parent.parent)}:
        if absolute == root or absolute.startswith(root + os.sep):
            return os.path.relpath(absolute, root)
    return f"<outside the repository>/{value.name}"
