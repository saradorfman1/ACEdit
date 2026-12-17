"""Lightweight, GPU-free diagnostics for `editing_dmd.dataset`.

No real weights, no rollout machinery -- these tests only exercise manifest
parsing and image loading against tiny temporary files.

Run with: python scripts/tests/test_dataset.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import PIL.Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from editing_dmd.dataset import (  # noqa: E402
    EditManifestDataset,
    ManifestFormatError,
    load_manifest,
)


def _write_manifest(dir_path: Path, lines: list[dict | str]) -> Path:
    manifest_path = dir_path / "manifest.jsonl"
    with manifest_path.open("w") as f:
        for line in lines:
            f.write((json.dumps(line) if not isinstance(line, str) else line) + "\n")
    return manifest_path


def _write_tiny_image(path: Path, color=(128, 64, 200), size=(16, 16)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    PIL.Image.new("RGB", size, color=color).save(path)


def _run(name, fn):
    try:
        fn()
        print(f"PASS: {name}")
        return True
    except Exception as exc:  # noqa: BLE001 -- diagnostic script, want to report and continue
        print(f"FAIL: {name}: {exc!r}")
        return False


# --- tests -------------------------------------------------------------


def test_manifest_parsing():
    """`load_manifest` parses a well-formed JSONL manifest, in file order,
    with fields preserved exactly.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, [
            {"image": "images/000001.png", "instructions": ["change the shirt to blue", "add black sunglasses"]},
            {"image": "images/000002.png", "instructions": ["add a silver necklace"]},
        ])
        entries = load_manifest(manifest_path)

    assert len(entries) == 2
    assert entries[0].image == "images/000001.png"
    assert entries[0].instructions == ["change the shirt to blue", "add black sunglasses"]
    assert entries[1].image == "images/000002.png"
    assert entries[1].instructions == ["add a silver necklace"]


def test_manifest_parsing_skips_blank_lines():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = tmp_path / "manifest.jsonl"
        manifest_path.write_text(
            '{"image": "a.png", "instructions": ["x"]}\n'
            "\n"
            "   \n"
            '{"image": "b.png", "instructions": ["y"]}\n'
        )
        entries = load_manifest(manifest_path)
    assert len(entries) == 2
    assert [e.image for e in entries] == ["a.png", "b.png"]


def test_image_loading():
    """`EditManifestDataset.__getitem__` actually opens the referenced
    image file (relative to the manifest's own directory) and returns it as
    a PIL image alongside its instructions.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        _write_tiny_image(tmp_path / "images" / "000001.png", size=(32, 24))
        manifest_path = _write_manifest(tmp_path, [
            {"image": "images/000001.png", "instructions": ["add a hat"]},
        ])
        dataset = EditManifestDataset(manifest_path, num_edits=1)
        assert len(dataset) == 1
        sample = dataset[0]

    assert isinstance(sample.image, PIL.Image.Image)
    assert sample.image.size == (32, 24)
    assert sample.image.mode == "RGB"
    assert sample.instructions == ["add a hat"]
    assert sample.image_path.name == "000001.png"


def test_instruction_order_preserved_exactly():
    """Instructions come back in exactly the order they were written --
    never sorted, deduplicated, or reordered.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        _write_tiny_image(tmp_path / "img.png")
        ordered = ["add a hat", "add a hat", "change pants to black", "add sunglasses"]
        manifest_path = _write_manifest(tmp_path, [{"image": "img.png", "instructions": ordered}])
        dataset = EditManifestDataset(manifest_path, num_edits=4)
        sample = dataset[0]

    assert sample.instructions == ordered  # exact order AND the intentional duplicate preserved
    assert sample.instructions is not ordered  # returned list must be a copy, not the same object


def test_num_edits_exact_count_passes():
    """Every example with exactly `num_edits` instructions loads normally,
    for more than one choice of `num_edits` (confirms it's not hardcoded)."""
    for num_edits in (1, 3, 5):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for i in range(2):
                _write_tiny_image(tmp_path / f"img{i}.png")
            instructions = [f"instruction {j}" for j in range(num_edits)]
            manifest_path = _write_manifest(tmp_path, [
                {"image": "img0.png", "instructions": instructions},
                {"image": "img1.png", "instructions": list(instructions)},
            ])
            dataset = EditManifestDataset(manifest_path, num_edits=num_edits)
            assert len(dataset) == 2
            for i in range(len(dataset)):
                assert len(dataset[i].instructions) == num_edits


def test_num_edits_fewer_instructions_fails_clearly():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        _write_tiny_image(tmp_path / "img.png")
        manifest_path = _write_manifest(tmp_path, [{"image": "img.png", "instructions": ["a", "b"]}])
        try:
            EditManifestDataset(manifest_path, num_edits=5)
            raise AssertionError("expected ManifestFormatError")
        except ManifestFormatError as exc:
            message = str(exc)
            assert "manifest.jsonl:1" in message
            assert "exactly 5" in message
            assert "got 2" in message


def test_num_edits_more_instructions_fails_clearly():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        _write_tiny_image(tmp_path / "img.png")
        manifest_path = _write_manifest(
            tmp_path, [{"image": "img.png", "instructions": ["a", "b", "c", "d", "e", "f"]}]
        )
        try:
            EditManifestDataset(manifest_path, num_edits=5)
            raise AssertionError("expected ManifestFormatError")
        except ManifestFormatError as exc:
            message = str(exc)
            assert "manifest.jsonl:1" in message
            assert "exactly 5" in message
            assert "got 6" in message


def test_num_edits_mismatch_reports_correct_line_number():
    """The wrong entry's own line number is reported, even when earlier
    entries in the same manifest are valid."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for i in range(3):
            _write_tiny_image(tmp_path / f"img{i}.png")
        manifest_path = _write_manifest(tmp_path, [
            {"image": "img0.png", "instructions": ["a", "b", "c"]},
            {"image": "img1.png", "instructions": ["a", "b"]},  # wrong count, line 2
            {"image": "img2.png", "instructions": ["a", "b", "c"]},
        ])
        try:
            EditManifestDataset(manifest_path, num_edits=3)
            raise AssertionError("expected ManifestFormatError")
        except ManifestFormatError as exc:
            assert "manifest.jsonl:2" in str(exc)


def test_num_edits_does_not_affect_instruction_order():
    """Fixing the count requirement does not reorder, sample, or truncate
    instructions -- order is still preserved exactly for valid entries."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        _write_tiny_image(tmp_path / "img.png")
        ordered = ["add a hat", "change pants to black", "add sunglasses"]
        manifest_path = _write_manifest(tmp_path, [{"image": "img.png", "instructions": ordered}])
        dataset = EditManifestDataset(manifest_path, num_edits=3)
        sample = dataset[0]

    assert sample.instructions == ordered


def test_malformed_missing_image_field():
    with tempfile.TemporaryDirectory() as tmp:
        manifest_path = _write_manifest(Path(tmp), [{"instructions": ["a"]}])
        try:
            load_manifest(manifest_path)
            raise AssertionError("expected ManifestFormatError")
        except ManifestFormatError as exc:
            assert "image" in str(exc)


def test_malformed_missing_instructions_field():
    with tempfile.TemporaryDirectory() as tmp:
        manifest_path = _write_manifest(Path(tmp), [{"image": "a.png"}])
        try:
            load_manifest(manifest_path)
            raise AssertionError("expected ManifestFormatError")
        except ManifestFormatError as exc:
            assert "instructions" in str(exc)


def test_malformed_instructions_not_a_list():
    with tempfile.TemporaryDirectory() as tmp:
        manifest_path = _write_manifest(Path(tmp), [{"image": "a.png", "instructions": "add a hat"}])
        try:
            load_manifest(manifest_path)
            raise AssertionError("expected ManifestFormatError")
        except ManifestFormatError as exc:
            assert "instructions" in str(exc)


def test_malformed_instructions_contains_non_string():
    with tempfile.TemporaryDirectory() as tmp:
        manifest_path = _write_manifest(Path(tmp), [{"image": "a.png", "instructions": ["a", 5]}])
        try:
            load_manifest(manifest_path)
            raise AssertionError("expected ManifestFormatError")
        except ManifestFormatError:
            pass


def test_malformed_empty_instructions_list():
    with tempfile.TemporaryDirectory() as tmp:
        manifest_path = _write_manifest(Path(tmp), [{"image": "a.png", "instructions": []}])
        try:
            load_manifest(manifest_path)
            raise AssertionError("expected ManifestFormatError")
        except ManifestFormatError as exc:
            assert "at least one" in str(exc)


def test_malformed_entry_not_an_object():
    with tempfile.TemporaryDirectory() as tmp:
        manifest_path = _write_manifest(Path(tmp), [["a.png", "add a hat"]])
        try:
            load_manifest(manifest_path)
            raise AssertionError("expected ManifestFormatError")
        except ManifestFormatError as exc:
            assert "JSON object" in str(exc)


def test_malformed_invalid_json_syntax():
    with tempfile.TemporaryDirectory() as tmp:
        manifest_path = Path(tmp) / "manifest.jsonl"
        manifest_path.write_text('{"image": "a.png", "instructions": ["a"]\n')  # missing closing brace
        try:
            load_manifest(manifest_path)
            raise AssertionError("expected ManifestFormatError")
        except ManifestFormatError as exc:
            assert "invalid JSON" in str(exc)


def test_type_field_absent_parses_as_none():
    """Manifests written before the "type" field existed (e.g. the training
    manifest) must keep loading unchanged -- absence is `None`, never
    defaulted to one of the three named types.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        _write_tiny_image(tmp_path / "img.png")
        manifest_path = _write_manifest(tmp_path, [{"image": "img.png", "instructions": ["a"]}])
        entries = load_manifest(manifest_path)
        dataset = EditManifestDataset(manifest_path, num_edits=1)
        sample_type = dataset[0].type
    assert entries[0].type is None
    assert sample_type is None


def test_type_field_valid_values_parse_and_propagate_to_sample():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for i, entry_type in enumerate(("no-op", "cycle", "cumulative")):
            _write_tiny_image(tmp_path / f"img{i}.png")
        manifest_path = _write_manifest(tmp_path, [
            {"image": "img0.png", "instructions": ["a"], "type": "no-op"},
            {"image": "img1.png", "instructions": ["a"], "type": "cycle"},
            {"image": "img2.png", "instructions": ["a"], "type": "cumulative"},
        ])
        entries = load_manifest(manifest_path)
        dataset = EditManifestDataset(manifest_path, num_edits=1)
        sample_types = [dataset[i].type for i in range(3)]

    assert [e.type for e in entries] == ["no-op", "cycle", "cumulative"]
    assert sample_types == ["no-op", "cycle", "cumulative"]


def test_type_field_invalid_value_fails_clearly():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        _write_tiny_image(tmp_path / "img.png")
        manifest_path = _write_manifest(
            tmp_path, [{"image": "img.png", "instructions": ["a"], "type": "typo-op"}]
        )
        try:
            load_manifest(manifest_path)
            raise AssertionError("expected ManifestFormatError")
        except ManifestFormatError as exc:
            message = str(exc)
            assert "type" in message
            assert "typo-op" in message


def test_missing_image_file_raises_on_getitem():
    """A well-formed manifest entry whose image file does not exist on disk
    raises a clear error only when actually accessed, not at construction.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, [{"image": "does_not_exist.png", "instructions": ["a"]}])
        dataset = EditManifestDataset(manifest_path, num_edits=1)  # must not raise yet
        try:
            dataset[0]
            raise AssertionError("expected FileNotFoundError")
        except FileNotFoundError as exc:
            assert "does_not_exist.png" in str(exc)


def main() -> None:
    tests = [
        test_manifest_parsing,
        test_manifest_parsing_skips_blank_lines,
        test_image_loading,
        test_instruction_order_preserved_exactly,
        test_num_edits_exact_count_passes,
        test_num_edits_fewer_instructions_fails_clearly,
        test_num_edits_more_instructions_fails_clearly,
        test_num_edits_mismatch_reports_correct_line_number,
        test_num_edits_does_not_affect_instruction_order,
        test_malformed_missing_image_field,
        test_malformed_missing_instructions_field,
        test_malformed_instructions_not_a_list,
        test_malformed_instructions_contains_non_string,
        test_malformed_empty_instructions_list,
        test_malformed_entry_not_an_object,
        test_malformed_invalid_json_syntax,
        test_type_field_absent_parses_as_none,
        test_type_field_valid_values_parse_and_propagate_to_sample,
        test_type_field_invalid_value_fails_clearly,
        test_missing_image_file_raises_on_getitem,
    ]
    results = [_run(t.__name__, t) for t in tests]
    passed, total = sum(results), len(results)
    print(f"\n{passed}/{total} passed")

    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
