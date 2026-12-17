"""Build the reviewed 10-edit aggregate manifest without an external model/API.

The update file contains authored target-state clauses, not raw edit commands.
Each source row has ten pipe-separated updates. An update normally introduces
a state clause; @N: replaces the clause introduced at edit N. Multiple updates
at one edit are separated by ~. This permits later edits to rewrite earlier
targets (e.g. retaining an empty basket when changing its material).
This builder is specific to the fingerprinted existing dataset; it is not a
general natural-language conflict resolver.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "manifests/train/real_train_v1_train_manifest_10edit.jsonl"
UPDATES = ROOT / "manifests/train/real_train_v1_train_manifest_10edit_aggregate_updates.txt"
OUTPUT = ROOT / "manifests/train/real_train_v1_train_manifest_10edit_aggregated.jsonl"
SOURCE_SHA256 = "8d13eaea057bf9afe1012b606ea79679f1f07ffceda9875a67677259bf64e92a"


def aggregate_updates(updates: list[str]) -> list[str]:
    """Materialize independent target prompts for every prefix of a sequence."""
    state: dict[int, str] = {}
    prompts = []
    for edit, update in enumerate(updates, start=1):
        for clause in update.split("~"):
            target = edit
            if clause.startswith("@"):
                number, clause = clause[1:].split(":", 1)
                target = int(number)
                if target not in state:
                    raise ValueError(f"edit {edit}: cannot replace missing state slot {target}")
            if not clause.strip():
                raise ValueError(f"edit {edit}: empty state clause")
            state[target] = clause.strip()
        prompts.append(
            "Edit the original image to match this state: "
            + "; ".join(state.values()) + ". Preserve all other details."
        )
    return prompts


def build_manifest(source: Path = SOURCE, updates_path: Path = UPDATES) -> list[dict]:
    content = source.read_bytes()
    if hashlib.sha256(content).hexdigest() != SOURCE_SHA256:
        raise ValueError("Source manifest changed; review and rebind the authored aggregate updates first")
    entries = [json.loads(line) for line in content.splitlines() if line.strip()]
    updates_by_row = {}
    for line in updates_path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        row, updates = line.split("\t", 1)
        row = int(row)
        if row in updates_by_row:
            raise ValueError(f"Duplicate source row {row}")
        updates_by_row[row] = updates.split("|")
    if set(updates_by_row) != set(range(1, len(entries) + 1)):
        raise ValueError("Authored updates must cover every source row exactly once")
    for row, entry in enumerate(entries, start=1):
        updates = updates_by_row[row]
        if len(updates) != len(entry["instructions"]):
            raise ValueError(f"Source row {row}: expected one target update per edit")
        entry["aggregated_instructions"] = aggregate_updates(updates)
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the checked-in manifest matches the authored updates")
    args = parser.parse_args()
    text = "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in build_manifest())
    if args.check:
        if OUTPUT.read_text() != text:
            raise SystemExit("Aggregate manifest differs from authored updates; rebuild it")
        print("Aggregate manifest verified: 96 examples, 960 target prompts")
    else:
        OUTPUT.write_text(text)
        print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
