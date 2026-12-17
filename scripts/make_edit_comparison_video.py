"""Standalone utility: given several rollout example directories for the
*same* source image under different experiment settings (e.g. a no-LoRA
baseline in both propagation modes vs. a trained checkpoint), build one
side-by-side comparison video: a frozen "original" panel plus one panel per
experiment, each titled and progressing through its own edit_XX.png
sequence in lockstep.

Each example directory must be in the same format `make_edit_video.py`
expects (`original.png` + `edit_XX.png`); reuses its frame-finding,
letterboxing, and captioning helpers unmodified.

Timeline: frame index i=0 shows every panel's own original.png (so all
panels visibly start from the same place); i=1.. shows edit_{i:02d}.png.
Experiments with fewer edits than the longest one freeze on their last edit
for the remainder of the video (pass --truncate-to-shortest to instead cut
the whole video to the shortest experiment's edit count).

The frozen "original" panel uses the FIRST directory's original.png. If the
other directories' original.png differ from it (they should all be the same
source image), a warning is printed but the video is still built.

Usage:
    python scripts/make_edit_comparison_video.py \\
        outputs/my_experiment/results/baseline_no_vae_roundtrip/example_01 \\
        outputs/my_experiment/results/baseline_vae_roundtrip/example_01 \\
        outputs/my_experiment/results/checkpoint_generator_update_0040/example_01 \\
        --titles "no vae roundtrip" "vae roundtrip" "ours" \\
        --output outputs/my_experiment/comparisons/example_01.mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_edit_video import _fit_to_canvas, _label_font, find_frames  # noqa: E402

PANEL_GAP = 8
PANEL_BACKGROUND = (0, 0, 0)
TITLE_BAR_BACKGROUND = (40, 40, 40)
TITLE_COLOR = (255, 255, 255)
CAPTION_COLOR = (255, 255, 0)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("example_dirs", nargs="+", help="Example directories to compare (original.png + edit_XX.png each).")
    parser.add_argument("--titles", nargs="+", required=True, help="One title per example_dir, same order and count.")
    parser.add_argument("--output", required=True, help="Output video path.")
    parser.add_argument("--fps", type=float, default=1.0, help="Frames per second (default: 1).")
    parser.add_argument("--hold-seconds", type=float, default=1.0, help="Seconds each timeline step is held on screen (default: 1).")
    parser.add_argument("--truncate-to-shortest", action="store_true", help="Cut the video to the shortest experiment's edit count instead of freezing shorter ones on their last edit.")
    parser.add_argument("--label", action="store_true", help="Also overlay a small 'original'/'edit NN' step caption on each panel, in addition to its title.")
    parser.add_argument("--font-size", type=int, default=32, help="Title/caption font size in pixels (default: 32).")
    parser.add_argument("--panel-max-width", type=int, default=None, help="Downscale each panel to at most this width (preserving aspect ratio) before laying out the grid/row. Default: no scaling (original behavior) -- needed when comparing many panels (e.g. many checkpoints) whose combined width would otherwise exceed codec limits.")
    parser.add_argument("--grid-cols", type=int, default=None, help="Arrange panels in a grid with this many columns (wrapping into additional rows as needed) instead of one long single-row strip. Default: None (single row, original behavior) -- useful when many panels (e.g. many checkpoints) makes a single row too small/wide to read comfortably.")
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    if len(args.titles) != len(args.example_dirs):
        raise ValueError(f"--titles must have one entry per example_dir: got {len(args.titles)} titles for {len(args.example_dirs)} dirs")


def _panel_canvas_size(frame_lists: list[list[tuple[str, Path]]]) -> tuple[int, int]:
    widths, heights = zip(*(Image.open(path).size for frames in frame_lists for _, path in frames))
    width, height = max(widths), max(heights)
    return width + (width % 2), height + (height % 2)


def _panel(image: Image.Image, canvas_size: tuple[int, int], title: str, caption: str | None, font) -> Image.Image:
    """One titled panel: a title bar above the letterboxed image, optionally
    with a small step caption overlaid bottom-left."""
    body = _fit_to_canvas(image, canvas_size)
    draw = ImageDraw.Draw(body)
    if caption is not None:
        left, top, right, bottom = draw.textbbox((0, 0), caption, font=font)
        pad = 8
        box = (0, canvas_size[1] - (bottom - top) - 2 * pad, right - left + 2 * pad, canvas_size[1])
        draw.rectangle(box, fill=(0, 0, 0))
        draw.text((pad - left, box[1] + pad - top), caption, font=font, fill=CAPTION_COLOR)

    title_height = font.getbbox(title)[3] + 20 if hasattr(font, "getbbox") else 40
    panel = Image.new("RGB", (canvas_size[0], title_height + canvas_size[1]), PANEL_BACKGROUND)
    title_draw = ImageDraw.Draw(panel)
    title_draw.rectangle((0, 0, canvas_size[0], title_height), fill=TITLE_BAR_BACKGROUND)
    left, top, right, bottom = title_draw.textbbox((0, 0), title, font=font)
    title_draw.text(((canvas_size[0] - (right - left)) // 2 - left, (title_height - (bottom - top)) // 2 - top), title, font=font, fill=TITLE_COLOR)
    panel.paste(body, (0, title_height))
    return panel


def _lay_out_panels(panels: list[Image.Image], grid_cols: int | None) -> Image.Image:
    """Compose already-built panels (uniform size, since `_panel` renders
    every panel onto the same `canvas_size`) into one frame: a single
    left-to-right row when `grid_cols` is None (original behavior), or a
    grid wrapping every `grid_cols` panels into a new row otherwise --
    useful once panel count makes a single row too small/wide to read.
    """
    cols = grid_cols if grid_cols is not None else len(panels)
    panel_width = max(p.width for p in panels)
    panel_height = max(p.height for p in panels)
    num_rows = -(-len(panels) // cols)  # ceil division

    frame_width = cols * panel_width + PANEL_GAP * (cols - 1)
    frame_height = num_rows * panel_height + PANEL_GAP * (num_rows - 1)
    frame_width += frame_width % 2
    frame_height += frame_height % 2  # libx264 requires even width/height

    frame = Image.new("RGB", (frame_width, frame_height), PANEL_BACKGROUND)
    for i, panel in enumerate(panels):
        row, col = divmod(i, cols)
        x = col * (panel_width + PANEL_GAP)
        y = row * (panel_height + PANEL_GAP)
        frame.paste(panel, (x, y))
    return frame


def make_comparison_video(
    example_dirs: list[Path],
    titles: list[str],
    output: Path,
    fps: float,
    hold_seconds: float,
    truncate_to_shortest: bool,
    label: bool,
    font_size: int,
    panel_max_width: int | None = None,
    grid_cols: int | None = None,
) -> None:
    all_frames = [find_frames(d) for d in example_dirs]
    for d, frames in zip(example_dirs, all_frames):
        if not frames:
            raise FileNotFoundError(f"{d} has no original.png/edit_XX.png frames")

    original = Image.open(all_frames[0][0][1])
    original_array = np.asarray(original.convert("RGB"))
    for d, frames in zip(example_dirs[1:], all_frames[1:]):
        other = np.asarray(Image.open(frames[0][1]).convert("RGB"))
        if other.shape != original_array.shape or not np.array_equal(other, original_array):
            print(f"WARNING: {d}/original.png differs from {example_dirs[0]}/original.png -- are these really the same example?", file=sys.stderr)

    edit_counts = [len(frames) - 1 for frames in all_frames]  # frames[0] is "original"
    num_steps = min(edit_counts) if truncate_to_shortest else max(edit_counts)

    canvas_size = _panel_canvas_size(all_frames)
    if panel_max_width is not None and canvas_size[0] > panel_max_width:
        scale = panel_max_width / canvas_size[0]
        new_width = panel_max_width
        new_height = max(2, round(canvas_size[1] * scale))
        canvas_size = (new_width + new_width % 2, new_height + new_height % 2)
    font = _label_font(font_size)
    repeats = max(1, round(hold_seconds * fps))

    output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(output), fps=fps, macro_block_size=None)
    try:
        for step in range(num_steps + 1):
            panels = [_panel(original, canvas_size, "original", "original" if label else None, font)]
            for title, frames, edit_count in zip(titles, all_frames, edit_counts):
                index = min(step, edit_count)
                caption, path = frames[index]
                panels.append(_panel(Image.open(path), canvas_size, title, caption if label else None, font))

            frame = _lay_out_panels(panels, grid_cols)
            array = np.asarray(frame)
            for _ in range(repeats):
                writer.append_data(array)
    finally:
        writer.close()

    print(f"Wrote {output} ({num_steps + 1} steps, {repeats} repeats/step @ {fps} fps, panel canvas {canvas_size[0]}x{canvas_size[1]})")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    validate_args(args)
    make_comparison_video(
        [Path(d) for d in args.example_dirs],
        args.titles,
        Path(args.output),
        fps=args.fps,
        hold_seconds=args.hold_seconds,
        truncate_to_shortest=args.truncate_to_shortest,
        label=args.label,
        font_size=args.font_size,
        panel_max_width=args.panel_max_width,
        grid_cols=args.grid_cols,
    )


if __name__ == "__main__":
    main()
