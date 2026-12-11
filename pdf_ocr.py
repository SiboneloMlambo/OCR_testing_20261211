#!/usr/bin/env python3
"""
pdf_ocr.py - Read text from any PDF, digital or scanned.

For each page it decides how to read it:
  * If the page already has a usable text layer, the text is extracted directly
    (fast and exact).
  * Otherwise the page is rendered to an image, cleaned up, and run through
    Tesseract OCR.

Outputs: plain text (.txt), structured JSON with per-page confidence (.json),
and/or a searchable PDF (original look, selectable text) (.pdf).

Requirements:
    tesseract (with the language packs you need)
    pip install pypdfium2 pytesseract pillow opencv-python-headless pypdf

Examples:
    python pdf_ocr.py scan.pdf                         # prints text
    python pdf_ocr.py scan.pdf -o out.txt
    python pdf_ocr.py scan.pdf -o out.json --lang eng+fra
    python pdf_ocr.py scan.pdf --searchable scan_searchable.pdf
    python pdf_ocr.py doc.pdf --force-ocr --dpi 400 --pages 1-3,7
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, asdict, field

import cv2
import numpy as np
import pypdfium2 as pdfium
import pytesseract
from PIL import Image

# A page whose text layer has fewer real characters than this is treated as scanned.
MIN_TEXT_CHARS = 25


@dataclass
class PageResult:
    page: int                      # 1-based page number
    method: str                    # "text-layer" or "ocr"
    text: str
    confidence: float | None = None  # mean OCR word confidence (0-100); None for text layer
    seconds: float = 0.0
    rotation: int = 0              # degrees the page was rotated before OCR
    pdf_bytes: bytes | None = field(default=None, repr=False)  # searchable-PDF page


# ---------------------------------------------------------------- helpers

def parse_pages(spec: str | None, total: int) -> list[int]:
    """'1-3,7' -> [0,1,2,6] (0-based). None -> all pages."""
    if not spec:
        return list(range(total))
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            start = int(a) if a else 1
            end = int(b) if b else total
            pages.update(range(start, end + 1))
        elif part:
            pages.add(int(part))
    bad = [p for p in pages if p < 1 or p > total]
    if bad:
        raise SystemExit(f"Page(s) out of range 1-{total}: {sorted(bad)}")
    return sorted(p - 1 for p in pages)


def text_layer(page: pdfium.PdfPage) -> str:
    tp = page.get_textpage()
    try:
        return tp.get_text_range() or ""
    finally:
        tp.close()


def has_usable_text(text: str) -> bool:
    real = sum(ch.isalnum() for ch in text)
    return real >= MIN_TEXT_CHARS


def preprocess(img: Image.Image) -> Image.Image:
    """Grayscale, denoise lightly, deskew, and binarise for cleaner OCR."""
    gray = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    gray = cv2.medianBlur(gray, 3)

    # Deskew: find the angle of the ink's minimum-area rectangle.
    inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    coords = cv2.findNonZero(inv)
    if coords is not None and len(coords) > 500:
        angle = cv2.minAreaRect(coords)[-1]
        if angle > 45:
            angle -= 90
        if 0.3 < abs(angle) < 10:  # only fix small skews; big ones are handled by OSD
            h, w = gray.shape
            m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            gray = cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_REPLICATE)

    # Adaptive threshold copes with uneven lighting/shadows on phone scans.
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, 31, 15)
    return Image.fromarray(bw)


def detect_rotation(img: Image.Image) -> int:
    """Use Tesseract OSD to find 90/180/270 rotations. Returns 0 if unsure."""
    try:
        osd = pytesseract.image_to_osd(img, output_type=pytesseract.Output.DICT)
        if osd.get("orientation_conf", 0) >= 2.0:
            return int(osd.get("rotate", 0))
    except pytesseract.TesseractError:
        pass  # too little text for OSD; assume upright
    return 0


def ocr_image(img: Image.Image, lang: str, psm: int) -> tuple[str, float | None]:
    config = f"--oem 1 --psm {psm}"
    text = pytesseract.image_to_string(img, lang=lang, config=config)
    data = pytesseract.image_to_data(img, lang=lang, config=config,
                                     output_type=pytesseract.Output.DICT)
    confs = [float(c) for c, w in zip(data["conf"], data["text"])
             if w.strip() and float(c) >= 0]
    return text, (round(sum(confs) / len(confs), 1) if confs else None)


# ---------------------------------------------------------------- per-page worker

def process_page(args: tuple) -> PageResult:
    pdf_path, index, opts = args
    t0 = time.time()
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        page = pdf[index]
        existing = text_layer(page)

        if not opts["force_ocr"] and has_usable_text(existing):
            result = PageResult(index + 1, "text-layer", existing.strip())
            if opts["searchable"]:
                # Keep the original page as-is; it is already searchable.
                result.pdf_bytes = None
            result.seconds = round(time.time() - t0, 2)
            return result

        scale = opts["dpi"] / 72
        img = page.render(scale=scale).to_pil()
    finally:
        pdf.close()

    rotation = detect_rotation(img) if opts["auto_rotate"] else 0
    if rotation:
        img = img.rotate(-rotation, expand=True)

    clean = preprocess(img) if opts["preprocess"] else img
    text, conf = ocr_image(clean, opts["lang"], opts["psm"])

    pdf_bytes = None
    if opts["searchable"]:
        # Invisible text over the original (unbinarised) image keeps the page looking right.
        pdf_bytes = pytesseract.image_to_pdf_or_hocr(
            img, lang=opts["lang"], extension="pdf",
            config=f"--oem 1 --psm {opts['psm']} -c textonly_pdf=0")

    return PageResult(index + 1, "ocr", text.strip(), conf,
                      round(time.time() - t0, 2), rotation, pdf_bytes)


# ---------------------------------------------------------------- main

def run(pdf_path: str, opts: dict, pages_spec: str | None, workers: int,
        password: str | None) -> list[PageResult]:
    pdf = pdfium.PdfDocument(pdf_path, password=password)
    total = len(pdf)
    pdf.close()
    indices = parse_pages(pages_spec, total)

    jobs = [(pdf_path, i, opts) for i in indices]
    results: list[PageResult] = []
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(process_page, jobs):
                results.append(r)
                log(r, total)
    else:
        for job in jobs:
            r = process_page(job)
            results.append(r)
            log(r, total)
    return results


def log(r: PageResult, total: int) -> None:
    conf = f", conf {r.confidence}" if r.confidence is not None else ""
    rot = f", rotated {r.rotation}°" if r.rotation else ""
    print(f"  page {r.page}/{total}: {r.method}{conf}{rot} ({r.seconds}s)",
          file=sys.stderr)


def write_searchable(src: str, results: list[PageResult], dest: str) -> None:
    from pypdf import PdfReader, PdfWriter
    original = PdfReader(src)
    writer = PdfWriter()
    for r in results:
        if r.pdf_bytes:
            writer.add_page(PdfReader(io.BytesIO(r.pdf_bytes)).pages[0])
        else:
            writer.add_page(original.pages[r.page - 1])
    with open(dest, "wb") as f:
        writer.write(f)


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract text from PDFs, using OCR for scanned pages.")
    ap.add_argument("pdf", help="input PDF")
    ap.add_argument("-o", "--output", help="output file (.txt or .json); default prints text")
    ap.add_argument("--searchable", metavar="PDF", help="also write a searchable PDF here")
    ap.add_argument("-l", "--lang", default="eng",
                    help="Tesseract language(s), e.g. eng, eng+fra (default: eng)")
    ap.add_argument("--dpi", type=int, default=300, help="render resolution for OCR (default 300)")
    ap.add_argument("--pages", help="pages to read, e.g. 1-3,7 (default: all)")
    ap.add_argument("--force-ocr", action="store_true", help="OCR every page, ignoring any text layer")
    ap.add_argument("--psm", type=int, default=3,
                    help="Tesseract page segmentation mode (3=auto, 4=columns, 6=single block)")
    ap.add_argument("--no-preprocess", action="store_true", help="skip image clean-up")
    ap.add_argument("--no-rotate", action="store_true", help="skip automatic orientation detection")
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 1,
                    help="pages processed in parallel (default: CPU count)")
    ap.add_argument("--password", help="password for encrypted PDFs")
    a = ap.parse_args()

    if not os.path.isfile(a.pdf):
        sys.exit(f"File not found: {a.pdf}")
    try:
        pytesseract.get_tesseract_version()
    except pytesseract.TesseractNotFoundError:
        sys.exit("Tesseract is not installed or not on PATH.")
    installed = set(pytesseract.get_languages(config=""))
    missing = [l for l in a.lang.split("+") if l not in installed]
    if missing:
        sys.exit(f"Tesseract language pack(s) not installed: {', '.join(missing)}")

    opts = dict(lang=a.lang, dpi=a.dpi, force_ocr=a.force_ocr, psm=a.psm,
                preprocess=not a.no_preprocess, auto_rotate=not a.no_rotate,
                searchable=bool(a.searchable))

    print(f"Reading {a.pdf} ...", file=sys.stderr)
    t0 = time.time()
    results = run(a.pdf, opts, a.pages, max(1, a.jobs), a.password)
    print(f"Done in {time.time() - t0:.1f}s", file=sys.stderr)

    if a.searchable:
        write_searchable(a.pdf, results, a.searchable)
        print(f"Searchable PDF written to {a.searchable}", file=sys.stderr)

    if a.output and a.output.lower().endswith(".json"):
        payload = {
            "file": os.path.basename(a.pdf),
            "language": a.lang,
            "pages": [{k: v for k, v in asdict(r).items() if k != "pdf_bytes"} for r in results],
        }
        with open(a.output, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    else:
        text = "\n\n".join(f"===== Page {r.page} =====\n{r.text}" for r in results)
        if a.output:
            with open(a.output, "w", encoding="utf-8") as f:
                f.write(text + "\n")
        else:
            print(text)
    if a.output:
        print(f"Text written to {a.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
