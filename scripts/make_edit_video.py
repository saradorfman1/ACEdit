"""Standalone utility: turn one rollout example directory (as produced by
`scripts/infer_from_checkpoint.py`, `scripts/infer_baseline.py`, or
`scripts/train_editing_dmd.py` validation) into a video of the edit
sequence, e.g. the frame-by-frame alternative to squinting at a long
`chain.png`.

Expects the example directory to contain `original.png` and `edit_XX.png`
(zero-padded, any width) -- exactly what those scripts save per example --
and ignores everything else (`chain.png` included). Frames are held for
`--hold-seconds` each; `--label` overlays a "original" / "edit 01" caption
per frame (needs a truetype font available to Pillow, else falls back to
Pillow's tiny bitmap default font).

Usage:
    python scripts/make_edit_video.py \\
        outputs/validation_20edit/results/validation/generator_update_0010/example_01 \\
        --output outputs/validation_20edit/.../example_01/edit_sequence.mp4

    # Whole run at once, one video per example directory found:
    python scripts/make_edit_video.py \\
        outputs/validation_20edit/results/validation/generator_update_0010 --recursive
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

EDIT_RE = re.compile(r"^edit_(\d+)\.png$")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("example_dir", help="Example directory (original.png + edit_XX.png), or a run/example root with --recursive.")
    parser.add_argument("--output", default=None, help="Output video path. Default: <example_dir>/edit_sequence.mp4. Ignored with --recursive.")
    parser.add_argument("--recursive", action="store_true", help="Treat example_dir as a root and make one video per directory under it that contains original.png.")
    parser.add_argument("--fps", type=float, default=1.0, help="Frames per second (default: 1).")
    parser.add_argument("--hold-seconds", type=float, default=1.0, help="Seconds each frame is held on screen (default: 1).")
    parser.add_argument("--label", action="store_true", help="Overlay an 'original' / 'edit NN' caption on each frame.")
    parser.add_argument("--font-size", type=int, default=36, help="Caption font size in pixels (default: 36).")
    return parser.parse_args(argv)


def find_frames(example_dir: Path) -> list[tuple[str, Path]]:
    """Return [(label, path), ...] in sequence order: ("original", ...), ("edit 01", ...), ..."""
    original = example_dir / "original.png"
    if not original.is_file():
        raise FileNotFoundError(f"{example_dir} has no original.png")
    frames = [("original", original)]
    edits: list[tuple[int, Path]] = []
    for path in example_dir.glob("edit_*.png"):
        match = EDIT_RE.match(path.name)
        if match is not None:
            edits.append((int(match.group(1)), path))
    edits.sort(key=lambda pair: pair[0])
    frames.extend((f"edit {index:02d}", path) for index, path in edits)
    return frames


def find_example_dirs(root: Path) -> list[Path]:
    return sorted(p.parent for p in root.rglob("original.png"))


def _label_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def _draw_label(image: Image.Image, text: str, font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> Image.Image:
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    pad = 10
    box = (0, 0, right - left + 2 * pad, bottom - top + 2 * pad)
    draw.rectangle(box, fill=(0, 0, 0))
    draw.text((pad - left, pad - top), text, font=font, fill=(255, 255, 255))
    return image


def _canvas_size(frames: list[tuple[str, Path]]) -> tuple[int, int]:
    """Max width/height across frames, rounded up to even (libx264 requires
    both dimensions even). Per-example original/edit resolutions can differ
    (e.g. differing aspect ratios), so frames are letterboxed into this."""
    widths, heights = zip(*(Image.open(path).size for _, path in frames))
    width, height = max(widths), max(heights)
    return width + (width % 2), height + (height % 2)


def _fit_to_canvas(image: Image.Image, canvas_size: tuple[int, int]) -> Image.Image:
    image = image.convert("RGB")
    canvas_width, canvas_height = canvas_size
    scale = min(canvas_width / image.width, canvas_height / image.height, 1.0)
    if scale < 1.0:
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))))
    canvas = Image.new("RGB", canvas_size, (0, 0, 0))
    canvas.paste(image, ((canvas_width - image.width) // 2, (canvas_height - image.height) // 2))
    return canvas


def make_video(example_dir: Path, output: Path, fps: float, hold_seconds: float, label: bool, font_size: int) -> None:
    frames = find_frames(example_dir)
    if not frames:
        raise FileNotFoundError(f"{example_dir} has no original.png/edit_XX.png frames")

    repeats = max(1, round(hold_seconds * fps))
    font = _label_font(font_size) if label else None
    canvas_size = _canvas_size(frames)

    output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(output), fps=fps, macro_block_size=None)
    try:
        for name, path in frames:
            image = _fit_to_canvas(Image.open(path), canvas_size)
            if label:
                image = _draw_label(image, name, font)
            array = np.asarray(image)
            for _ in range(repeats):
                writer.append_data(array)
    finally:
        writer.close()

    print(f"Wrote {output} ({len(frames)} frames, {repeats} repeats/frame @ {fps} fps, canvas {canvas_size[0]}x{canvas_size[1]})")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    root = Path(args.example_dir)

    if args.recursive:
        if args.output is not None:
            print("--output is ignored with --recursive (one edit_sequence.mp4 is written per example dir)", file=sys.stderr)
        example_dirs = find_example_dirs(root)
        if not example_dirs:
            raise FileNotFoundError(f"No original.png found under {root}")
        for example_dir in example_dirs:
            make_video(
                example_dir,
                example_dir / "edit_sequence.mp4",
                fps=args.fps,
                hold_seconds=args.hold_seconds,
                label=args.label,
                font_size=args.font_size,
            )
        return

    output = Path(args.output) if args.output is not None else root / "edit_sequence.mp4"
    make_video(root, output, fps=args.fps, hold_seconds=args.hold_seconds, label=args.label, font_size=args.font_size)


if __name__ == "__main__":
    main()
