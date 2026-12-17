"""Per-image dataset format and loader for FLUX.2 Klein multi-edit DMD
(EDITING_DMD_DESIGN.md section 2's `I_0`/instruction notation; not yet
referenced by any design-doc stage -- this is new scaffolding, deliberately
kept minimal).

Manifest format: JSONL (one JSON object per non-blank line), each object:

    {"image": "images/000001.png",
     "instructions": ["change the shirt to blue", "add black sunglasses", "add a silver necklace"]}

* "image": path to the original image `I_0`. Relative paths are resolved
  against the manifest file's own directory (so a manifest can be moved
  together with its images); absolute paths are used as-is.
* "instructions": the ORDERED list of edit instructions associated with
  that image, exactly as authored -- this module treats it as opaque raw
  material.
* "aggregated_instructions" (optional): one nonempty rewritten instruction
  per edit, describing the net changes from the ORIGINAL image after that
  edit. Index i resolves instructions[:i+1], including overrides and undo
  operations. Used only for score conditioning, never for generator edits.
* "type" (optional): one of `VALID_ENTRY_TYPES` ("no-op", "cycle",
  "cumulative"), describing the instruction chain's shape for validation
  tooling (e.g. scripts/train_editing_dmd.py's preservation metrics, computed
  only for "no-op" entries). Omitted entirely on manifests that predate this
  field (e.g. the training manifest) -- absence parses as `None`, never
  defaulted to one of the three values. A PRESENT value outside the three is
  a hard `ManifestFormatError`, not silently ignored.

First-version fixed-count requirement: `EditManifestDataset` takes an
explicit, non-hardcoded `num_edits: int` and requires every manifest entry
to contain EXACTLY that many instructions -- a wrong count raises
`ManifestFormatError` (naming the line number and the expected/actual
counts) rather than being fixed up by sampling, truncating, or reordering.
`load_manifest` itself stays general-purpose: its own `num_edits` parameter
is optional (`None` by default) and only `EditManifestDataset` always
supplies it.

The loader preserves local instructions and optional aggregate targets,
without sampling, truncation, rewriting, or semantic conflict resolution.
`require_aggregated_instructions=True` preflights every entry for aggregated
training before images or models are loaded. The dataset training loop selects
whether to use the supplied aggregates or the default history rules.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import PIL.Image
import torch.utils.data


class ManifestFormatError(ValueError):
    """A manifest line/entry is missing a required field or has the wrong
    type/shape. Always carries the manifest path and line number (or entry
    index) so the bad line is easy to find.
    """


VALID_ENTRY_TYPES = frozenset({"no-op", "cycle", "cumulative"})

# Canonical no-op instruction text. Reused verbatim in every "no-op" manifest
# entry's instructions, and substituted (never derived from a manifest's own
# "cycle" instruction text) as the resolved score-model history at every
# even-numbered edit of a "cycle" rollout -- see
# editing_dmd.self_forcing_rollout.run_self_forcing_rollout's `entry_type`
# handling and EDITING_DMD_DESIGN.md section 7's resolved-history exception.
NO_OP_INSTRUCTION = "Keep the image exactly as it is. Do not change anything."


@dataclass
class ManifestEntry:
    """One raw, unresolved manifest entry -- exactly as parsed, before any
    image path resolution or image loading.
    """

    image: str  # exactly as written in the manifest -- relative or absolute
    instructions: list[str]  # ordered, exactly as written -- no reordering/filtering
    type: str | None = None  # one of VALID_ENTRY_TYPES, or None if the manifest omits it
    aggregated_instructions: list[str] | None = None


@dataclass
class Sample:
    """One dataset example: the loaded original image and its full,
    unmodified, ordered instruction list.
    """

    image: PIL.Image.Image
    instructions: list[str]
    image_path: Path  # the resolved path the image was actually loaded from
    type: str | None = None  # forwarded verbatim from ManifestEntry.type
    aggregated_instructions: list[str] | None = None


def validate_aggregated_instructions(value: object, num_edits: int, *, location: str) -> None:
    """Validate explicit per-edit score targets; never infer or pad missing targets."""
    if not isinstance(value, list) or len(value) != num_edits:
        raise ManifestFormatError(
            f"{location}: aggregated_instructions must be a list of exactly {num_edits} strings"
        )
    if not all(isinstance(prompt, str) and prompt.strip() for prompt in value):
        raise ManifestFormatError(f"{location}: aggregated_instructions must contain nonempty strings")


def _parse_entry(raw: object, *, location: str, num_edits: int | None) -> ManifestEntry:
    if not isinstance(raw, dict):
        raise ManifestFormatError(f"{location}: expected a JSON object, got {type(raw).__name__}")

    if "image" not in raw:
        raise ManifestFormatError(f"{location}: missing required field 'image'")
    image = raw["image"]
    if not isinstance(image, str) or not image:
        raise ManifestFormatError(f"{location}: 'image' must be a non-empty string, got {image!r}")

    if "instructions" not in raw:
        raise ManifestFormatError(f"{location}: missing required field 'instructions'")
    instructions = raw["instructions"]
    if not isinstance(instructions, list) or not all(isinstance(c, str) for c in instructions):
        raise ManifestFormatError(f"{location}: 'instructions' must be a list of strings, got {instructions!r}")
    if len(instructions) == 0:
        raise ManifestFormatError(f"{location}: 'instructions' must contain at least one instruction")
    if num_edits is not None and len(instructions) != num_edits:
        raise ManifestFormatError(
            f"{location}: expected exactly {num_edits} instructions, got {len(instructions)}"
        )

    entry_type = raw.get("type")
    if entry_type is not None and entry_type not in VALID_ENTRY_TYPES:
        raise ManifestFormatError(
            f"{location}: 'type' must be one of {sorted(VALID_ENTRY_TYPES)} or omitted, got {entry_type!r}"
        )

    aggregated = raw.get("aggregated_instructions")
    if "aggregated_instructions" in raw:
        validate_aggregated_instructions(aggregated, len(instructions), location=location)

    return ManifestEntry(
        image=image, instructions=list(instructions), type=entry_type,
        aggregated_instructions=list(aggregated) if aggregated is not None else None,
    )


def load_manifest(path: str | Path, *, num_edits: int | None = None) -> list[ManifestEntry]:
    """Parse a JSONL manifest into a list of `ManifestEntry`, in file order.
    Blank lines are skipped; every other line must be exactly one JSON
    object with 'image' and a non-empty 'instructions' list of strings.

    `num_edits`: if given, every entry's 'instructions' list must contain
    exactly this many instructions (EditManifestDataset's first-version
    fixed-count requirement); `None` (the default) applies no such check,
    so this function stays usable as a general-purpose manifest parser.
    Instructions are never sampled, truncated, or reordered to satisfy this
    check -- a wrong count is a hard error, not something to fix up.
    """
    path = Path(path)
    entries: list[ManifestEntry] = []
    # The EdiVal Fibo manifests are committed gzipped (GitHub's 100 MB file limit).
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            location = f"{path}:{line_number}"
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ManifestFormatError(f"{location}: invalid JSON ({exc})") from exc
            entries.append(_parse_entry(raw, location=location, num_edits=num_edits))
    return entries


class EditManifestDataset(torch.utils.data.Dataset):
    """Minimal per-image dataset: parses the manifest once at construction,
    then loads each example's image lazily on `__getitem__`. Returns each
    example's image and instruction list verbatim -- no modification,
    filtering, reordering, or sampling of the instructions.

    First-version fixed-count requirement: every manifest entry must
    contain EXACTLY `num_edits` instructions -- enforced at construction
    time (via `load_manifest(..., num_edits=num_edits)`), never by
    sampling, truncating, or reordering a mismatched entry down/up to fit.
    A wrong count anywhere in the manifest is a hard `ManifestFormatError`,
    raised before any image is ever loaded.
    """

    def __init__(self, manifest_path: str | Path, num_edits: int, *, require_aggregated_instructions: bool = False):
        self.manifest_path = Path(manifest_path)
        self.num_edits = num_edits
        self._entries = load_manifest(self.manifest_path, num_edits=num_edits)
        if require_aggregated_instructions:
            for index, entry in enumerate(self._entries):
                validate_aggregated_instructions(
                    entry.aggregated_instructions, len(entry.instructions),
                    location=f"{self.manifest_path}: example {index}",
                )

    def __len__(self) -> int:
        return len(self._entries)

    def __getitem__(self, index: int) -> Sample:
        entry = self._entries[index]
        image_path = Path(entry.image)
        if not image_path.is_absolute():
            image_path = self.manifest_path.parent / image_path
        if not image_path.exists():
            raise FileNotFoundError(
                f"{self.manifest_path}: example {index} references missing image {image_path}"
            )
        image = PIL.Image.open(image_path).convert("RGB")
        return Sample(
            image=image, instructions=list(entry.instructions), image_path=image_path, type=entry.type,
            aggregated_instructions=(
                list(entry.aggregated_instructions) if entry.aggregated_instructions is not None else None
            ),
        )
