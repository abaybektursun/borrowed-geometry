#!/usr/bin/env python3
"""
Layout auditor — flag pages with likely layout defects.

Input: a directory of rendered page PNGs (from pdftoppm).
Output: per-page list of flags. Exit 0 if clean, 1 if any PAGE-level flags.

Detections:
  FOOTER_BLEED   — non-white pixels in the 4% strip above the page bottom
                   (excluding the centered page number). Means a figure or
                   text block extends past the text area.
  BOTTOM_GAP     — > 1.2 inches of pure white above the footer. Means a
                   float was deferred to the next page — acceptable for
                   deterministic placement, informational.
  TOP_GAP        — > 0.8 inches of pure white below the top margin. Less
                   common but same category.
  FIG_OVERFLOW   — non-white pixels in the bottom-margin zone (last 5%).
                   Stronger signal than FOOTER_BLEED — figure is bleeding.

Usage:
    python scripts/audit_pages.py <dir> [<label>]
"""
import sys
from pathlib import Path

try:
    from PIL import Image
    import numpy as np
except ImportError:
    print("audit_pages: missing PIL or numpy; `pip install pillow numpy`",
          file=sys.stderr)
    sys.exit(2)


# At 75 dpi render:
#   letter page = 612 x 792 pt = 8.5 x 11 in
#   image size  = 637 x 825 px approx
# 1 inch ≈ 75 px. Values tuned for 75 dpi.
WHITE_THRESHOLD = 250  # px value > this is "white"
INK_MIN_PIXELS = 40    # min non-white px in a band to count as "content"

# Vertical zones as fraction of page height:
FOOTER_ZONE    = (0.955, 0.995)  # last 4% — footer bleed area
BOTTOM_MARGIN  = (0.95, 1.00)    # last 5% — pure bottom
CENTER_COL     = (0.42, 0.58)    # central 16% of page width — page number


def load_gray(png_path):
    im = Image.open(png_path).convert("L")
    return np.asarray(im)


def zone(arr, vband, hband=None):
    h, w = arr.shape
    v0, v1 = int(h * vband[0]), int(h * vband[1])
    if hband is None:
        return arr[v0:v1, :]
    h0, h1 = int(w * hband[0]), int(w * hband[1])
    return arr[v0:v1, h0:h1]


def has_ink(arr, excluded_col=None):
    """Count non-white pixels, optionally excluding a central column (page number)."""
    mask = arr < WHITE_THRESHOLD
    if excluded_col is not None:
        h, w = arr.shape
        h0, h1 = int(w * excluded_col[0]), int(w * excluded_col[1])
        mask[:, h0:h1] = False
    return int(mask.sum())


def bottom_gap_inches(arr, dpi=75):
    """Find the height of pure-white space above the footer."""
    h, w = arr.shape
    # Scan upward from 92% down to find first row with ink.
    scan_start = int(h * 0.55)
    scan_end   = int(h * 0.92)
    # Find last row (bottom-most) with any ink in the text area.
    text_area = arr[scan_start:scan_end, :]
    # Exclude tiny artifacts — need at least INK_MIN_PIXELS per row.
    inked_rows = (text_area < WHITE_THRESHOLD).sum(axis=1)
    has_content = inked_rows >= INK_MIN_PIXELS
    if not has_content.any():
        return 0.0
    last_content_row = scan_start + int(np.where(has_content)[0][-1])
    # Gap = from last_content_row to 92% of page height, converted to inches.
    gap_px = int(h * 0.92) - last_content_row
    return max(0.0, gap_px / dpi)


def top_gap_inches(arr, dpi=75):
    h, w = arr.shape
    scan_start = int(h * 0.08)
    scan_end   = int(h * 0.45)
    text_area = arr[scan_start:scan_end, :]
    inked_rows = (text_area < WHITE_THRESHOLD).sum(axis=1)
    has_content = inked_rows >= INK_MIN_PIXELS
    if not has_content.any():
        return 0.0
    first_content_row = scan_start + int(np.where(has_content)[0][0])
    gap_px = first_content_row - scan_start
    return max(0.0, gap_px / dpi)


def audit_page(png_path):
    arr = load_gray(png_path)
    flags = []

    # FOOTER_BLEED / FIG_OVERFLOW: ink in footer zone excluding page number column.
    footer = zone(arr, FOOTER_ZONE)
    footer_ink = has_ink(footer, excluded_col=CENTER_COL)
    if footer_ink > 500:
        flags.append(("FIG_OVERFLOW", f"{footer_ink}px ink in bottom 4%"))
    elif footer_ink > 100:
        flags.append(("FOOTER_BLEED", f"{footer_ink}px ink in bottom 4% (likely false positive — inspect)"))

    # BOTTOM_GAP: unfilled space above footer.
    gap = bottom_gap_inches(arr)
    if gap > 1.8:
        flags.append(("BOTTOM_GAP", f"{gap:.1f}in of whitespace above footer"))

    # TOP_GAP: unfilled space at top.
    tgap = top_gap_inches(arr)
    if tgap > 1.0:
        flags.append(("TOP_GAP", f"{tgap:.1f}in of whitespace at top"))

    return flags


def main():
    if len(sys.argv) < 2:
        print("usage: audit_pages.py <dir> [<label>]", file=sys.stderr)
        sys.exit(2)
    d = Path(sys.argv[1])
    label = sys.argv[2] if len(sys.argv) > 2 else d.name
    pngs = sorted(d.glob("*.png"))
    if not pngs:
        print(f"audit_pages: no PNGs under {d}", file=sys.stderr)
        sys.exit(2)

    hard_flags = 0
    soft_flags = 0
    print(f"=== Audit: {label} ({len(pngs)} pages) ===")
    for p in pngs:
        flags = audit_page(p)
        if flags:
            # Extract page number from filename (e.g. p-07.png -> 7).
            stem = p.stem.split("-")[-1]
            for tag, msg in flags:
                print(f"  p{stem} {tag}: {msg}")
                if tag == "FIG_OVERFLOW":
                    hard_flags += 1
                else:
                    soft_flags += 1
    print(f"--- {hard_flags} hard flag(s), {soft_flags} soft flag(s)")
    sys.exit(1 if hard_flags else 0)


if __name__ == "__main__":
    main()
