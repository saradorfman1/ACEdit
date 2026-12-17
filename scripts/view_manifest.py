"""Local web viewer for an `editing_dmd.dataset` manifest: serves a single
page showing every example's image next to its ordered instruction list, so
a manifest can be eyeballed without opening each file by hand.

Read-only and dependency-free (stdlib `http.server` only) -- does not
require `num_edits` and places no fixed-count requirement on entries
(unlike `editing_dmd.dataset.EditManifestDataset`), since a manifest being
reviewed/extended may have a mix of instruction-list lengths.

Usage:
    python scripts/view_manifest.py --manifest path/to/manifest.jsonl
    python scripts/view_manifest.py --manifest path/to/manifest.jsonl --port 8080 --no-browser
"""

from __future__ import annotations

import argparse
import html
import mimetypes
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from editing_dmd.dataset import ManifestEntry, load_manifest  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="Don't auto-open the page in a browser.")
    return parser.parse_args(argv)


def _resolve_image_path(manifest_path: Path, entry: ManifestEntry) -> Path:
    image_path = Path(entry.image)
    if not image_path.is_absolute():
        image_path = manifest_path.parent / image_path
    return image_path


def _load_resolved_entries(manifest_path: Path) -> list[tuple[ManifestEntry, Path]]:
    entries = load_manifest(manifest_path)
    resolved = [(entry, _resolve_image_path(manifest_path, entry)) for entry in entries]
    missing = [str(path) for _, path in resolved if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"{manifest_path}: {len(missing)} example(s) reference missing images:\n"
            + "\n".join(f"  - {path}" for path in missing)
        )
    return resolved


def _render_page(manifest_path: Path, resolved: list[tuple[ManifestEntry, Path]]) -> bytes:
    cards = []
    for index, (entry, image_path) in enumerate(resolved):
        instructions_html = "".join(f"<li>{html.escape(instr)}</li>" for instr in entry.instructions)
        cards.append(f"""
        <div class="card">
          <img src="/image/{index}" alt="{html.escape(entry.image)}" loading="lazy">
          <div class="meta">
            <div class="path">[{index}] {html.escape(entry.image)}</div>
            <ol>{instructions_html}</ol>
          </div>
        </div>""")

    page = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>{html.escape(str(manifest_path))}</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 1.5rem; background: #fafafa; color: #222; }}
  h1 {{ font-size: 1.1rem; font-weight: 600; }}
  h1 code {{ font-weight: 400; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 1rem; }}
  .card {{ background: #fff; border: 1px solid #ddd; border-radius: 8px; overflow: hidden; }}
  .card img {{ width: 100%; height: 220px; object-fit: contain; background: #111; display: block; }}
  .meta {{ padding: 0.6rem 0.8rem; }}
  .path {{ font-size: 0.75rem; color: #888; margin-bottom: 0.4rem; word-break: break-all; }}
  ol {{ margin: 0; padding-left: 1.2rem; font-size: 0.9rem; }}
</style>
</head>
<body>
  <h1>{len(resolved)} examples &mdash; <code>{html.escape(str(manifest_path))}</code></h1>
  <div class="grid">{"".join(cards)}</div>
</body>
</html>"""
    return page.encode("utf-8")


def _make_handler(manifest_path: Path, resolved: list[tuple[ManifestEntry, Path]]):
    page_bytes = _render_page(manifest_path, resolved)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            pass

        def do_GET(self) -> None:
            if self.path == "/" or self.path == "/index.html":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page_bytes)))
                self.end_headers()
                self.wfile.write(page_bytes)
                return

            if self.path.startswith("/image/"):
                try:
                    index = int(self.path.removeprefix("/image/"))
                    _, image_path = resolved[index]
                except (ValueError, IndexError):
                    self.send_error(404, "unknown image index")
                    return
                data = image_path.read_bytes()
                content_type = mimetypes.guess_type(str(image_path))[0] or "application/octet-stream"
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(404, "not found")

    return Handler


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    manifest_path = Path(args.manifest).resolve()

    resolved = _load_resolved_entries(manifest_path)

    handler = _make_handler(manifest_path, resolved)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    url = f"http://{args.host}:{server.server_port}/"
    print(f"Serving {len(resolved)} examples from {manifest_path} at {url}")
    print("Press Ctrl+C to stop.")

    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
