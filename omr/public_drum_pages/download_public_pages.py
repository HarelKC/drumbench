#!/usr/bin/env python3
"""Download the public drum-notation pages listed in manifest.json and build
labeled contact sheets.

Raw PDFs/page images are written under this directory's ignored ``raw/``
folder. Contact sheets are written to ``contact_sheets/``.

Usage:
    python download_public_pages.py                 # download + build sheets
    python download_public_pages.py --download      # only fetch/render raw assets
    python download_public_pages.py --sheets        # only rebuild sheets
    python download_public_pages.py --sheets --per-sheet 16 --cols 4

PDF pages are rendered with PyMuPDF when available, otherwise the script falls
back to the poppler ``pdftoppm`` command. Rendering is capped at 1600 px on the
long side to keep files small and downloads/renders fast.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

try:
    import requests
except ImportError:  # pragma: no cover - stdlib fallback
    requests = None

from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
DEFAULT_MANIFEST = HERE / "manifest.json"
DEFAULT_SHEETS = HERE / "contact_sheets"
MAX_DIM = 1600
USER_AGENT = "omr-public-pages/1.0 (public-domain drum notation research dataset)"


def _fetch(url: str, timeout: float = 30.0) -> bytes:
    headers = {"User-Agent": USER_AGENT}
    if requests is not None:
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        return resp.content
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _download_file(url: str, path: Path, timeout: float = 30.0) -> Path:
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    try:
        data = _fetch(url, timeout=timeout)
        if not data:
            raise RuntimeError(f"empty response for {url}")
        tmp.write_bytes(data)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return path


def _render_pdf_page(pdf_path: Path, page_no: int, out_path: Path) -> Path:
    """Render 1-based PDF page to PNG, capped at MAX_DIM long side."""
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        try:
            import pymupdf as fitz  # type: ignore
        except ImportError:
            import fitz  # type: ignore
    except ImportError:
        fitz = None

    if fitz is not None:
        doc = fitz.open(str(pdf_path))
        try:
            page = doc[page_no - 1]
            longest = max(page.rect.width, page.rect.height)
            zoom = MAX_DIM / longest if longest else 1.0
            pix = page.get_pixmap(
                matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csRGB, alpha=False
            )
            pix.save(str(out_path))
        finally:
            doc.close()
        return out_path

    exe = shutil.which("pdftoppm")
    if exe is None:
        raise RuntimeError(
            "PDF page rendering requires PyMuPDF (pip install pymupdf) or pdftoppm"
        )
    prefix = out_path.with_suffix("")
    subprocess.run(
        [
            exe,
            "-f",
            str(page_no),
            "-l",
            str(page_no),
            "-scale-to",
            str(MAX_DIM),
            "-png",
            "-singlefile",
            str(pdf_path),
            str(prefix),
        ],
        check=True,
    )
    produced = prefix.with_suffix(".png")
    if produced != out_path and produced.exists():
        produced.replace(out_path)
    return out_path


def download_assets(manifest: list[dict], root: Path, timeout: float = 30.0) -> None:
    """Fetch every manifest entry into its local_filename under root."""
    pdf_groups: dict[str, tuple[str, Path]] = {}
    for entry in manifest:
        kind = entry.get("kind")
        local_path = root / entry["local_filename"]
        if kind == "pdf_page":
            group = entry["source_group"]
            if group not in pdf_groups:
                pdf_name = entry.get("source_pdf_filename", f"{group}.pdf")
                pdf_path = root / "raw" / "history" / pdf_name
                pdf_url = entry["download_url"]
                print(f"[pdf] {group}: {pdf_url}")
                _download_file(pdf_url, pdf_path, timeout=max(timeout, 120))
                pdf_groups[group] = (pdf_url, pdf_path)
            _, pdf_path = pdf_groups[group]
            if not local_path.exists() or local_path.stat().st_size == 0:
                _render_pdf_page(pdf_path, int(entry["page"]), local_path)
                print(f"[page] {entry['id']} -> {local_path.relative_to(root)}")
        else:
            if not local_path.exists() or local_path.stat().st_size == 0:
                print(f"[img] {entry['id']}: {entry['download_url']}")
                for attempt in range(3):
                    try:
                        _download_file(entry["download_url"], local_path, timeout=timeout)
                        break
                    except Exception as exc:
                        if attempt == 2:
                            print(f"  WARNING: skipped {entry['id']}: {exc}", file=sys.stderr)
                        else:
                            time.sleep(1.5 * (attempt + 1))


def _label_lines(entry: dict, max_title: int = 42) -> tuple[str, str, str]:
    title = str(entry.get("title", ""))[:max_title]
    line3 = f"{entry.get('license', '')} | {entry.get('kind', '')} p{entry.get('page', '')}"
    return str(entry["id"]), title, line3


def build_contact_sheets(
    manifest: list[dict],
    root: Path,
    out_dir: Path,
    per_sheet: int = 16,
    cols: int = 4,
    thumb_width: int = 360,
    thumb_height: int = 430,
    quality: int = 76,
) -> list[Path]:
    """Create labeled JPEG contact-sheet grids (default 4x4) from manifest entries."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("sheet-*.jpg"):
        old.unlink()
    rows_max = max(1, (per_sheet + cols - 1) // cols)
    label_h = 42
    written: list[Path] = []

    for start in range(0, len(manifest), per_sheet):
        chunk = manifest[start : start + per_sheet]
        rows = max(1, (len(chunk) + cols - 1) // cols)
        sheet = Image.new("RGB", (cols * thumb_width, rows * thumb_height), "#e8e8e8")
        draw = ImageDraw.Draw(sheet)
        for i, entry in enumerate(chunk):
            path = root / entry["local_filename"]
            if not path.exists():
                print(f"WARNING: missing {path}", file=sys.stderr)
                continue
            try:
                with Image.open(path) as src:
                    im = ImageOps.exif_transpose(src).convert("RGB")
            except Exception as exc:
                print(f"WARNING: cannot read {path}: {exc}", file=sys.stderr)
                continue
            im = ImageOps.contain(
                im, (thumb_width - 12, thumb_height - label_h - 12)
            )
            x = (i % cols) * thumb_width
            y = (i // cols) * thumb_height
            sheet.paste(im, (x + (thumb_width - im.width) // 2, y + label_h))
            l1, l2, l3 = _label_lines(entry)
            draw.text((x + 5, y + 4), l1, fill="#111111")
            draw.text((x + 5, y + 16), l2, fill="#222222")
            draw.text((x + 5, y + 28), l3, fill="#444444")
            draw.rectangle(
                [x, y, x + thumb_width - 1, y + thumb_height - 1], outline="#aaaaaa"
            )
        out_path = out_dir / f"sheet-{start // per_sheet + 1:02d}.jpg"
        sheet.save(out_path, quality=quality, optimize=True)
        written.append(out_path)
        print(
            f"[sheet] {out_path.relative_to(root)} "
            f"({sheet.width}x{sheet.height}, {out_path.stat().st_size // 1024} KB)"
        )
    return written


def print_summary(manifest: list[dict]) -> None:
    print(f"Total pages/images: {len(manifest)}")
    print("By source:")
    for k, v in sorted(Counter(e["source_group"] for e in manifest).items()):
        print(f"  {k}: {v}")
    print("By license:")
    for k, v in sorted(Counter(e["license"] for e in manifest).items()):
        print(f"  {k}: {v}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--download", action="store_true", help="Download/render raw assets only"
    )
    parser.add_argument(
        "--sheets", action="store_true", help="Build contact sheets only"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=DEFAULT_SHEETS, help="Contact sheet output dir"
    )
    parser.add_argument("--per-sheet", type=int, default=16)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--quality", type=int, default=76)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args(argv)

    manifest = json.loads(args.manifest.read_text())
    root = args.manifest.resolve().parent
    do_download = args.download or not args.sheets
    do_sheets = args.sheets or not args.download

    print_summary(manifest)
    if do_download:
        download_assets(manifest, root, timeout=args.timeout)
    if do_sheets:
        build_contact_sheets(
            manifest,
            root,
            args.out_dir,
            per_sheet=args.per_sheet,
            cols=args.cols,
            quality=args.quality,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
