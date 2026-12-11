# pdf_ocr

Reads text from any PDF, whether it is digital or scanned.

- **Digital pages:** the text is taken straight from the PDF's text layer, which is fast and exact.
- **Scanned pages:** the page is rendered at 300 DPI and cleaned up (deskewed, denoised, with adaptive thresholding). Sideways or upside-down pages are rotated automatically. Then Tesseract reads the page.
- **Outputs:** plain text, JSON with a confidence score for each page, or a **searchable PDF** that looks like the original but has text you can select.

## Install

1. Install Tesseract.
   - macOS: `brew install tesseract tesseract-lang`
   - Ubuntu/Debian: `sudo apt install tesseract-ocr tesseract-ocr-eng` (add `tesseract-ocr-afr` and so on for other languages)
   - Windows: use the installer from https://github.com/UB-Mannheim/tesseract/wiki, then add it to PATH.
2. Install the Python packages: `pip install -r requirements.txt`

## Use

```bash
python pdf_ocr.py file.pdf                          # print text
python pdf_ocr.py file.pdf -o file.txt              # save text
python pdf_ocr.py file.pdf -o file.json             # per-page text + confidence
python pdf_ocr.py file.pdf --searchable out.pdf     # make a searchable PDF
python pdf_ocr.py file.pdf --lang eng+afr           # several languages
python pdf_ocr.py file.pdf --pages 1-3,7 --dpi 400  # some pages, higher quality
python pdf_ocr.py file.pdf --force-ocr              # ignore existing text layer
```

## Options

| Option | Default | What it does |
|---|---|---|
| `-l, --lang` | `eng` | Tesseract languages, joined with `+` |
| `--dpi` | 300 | Render resolution. Try 400 for small print. |
| `--psm` | 3 | Layout mode: 3 = auto, 4 = columns, 6 = a single block of text |
| `--pages` | all | For example, `1-3,7` |
| `--force-ocr` | off | Runs OCR on every page, even pages that already have text |
| `--no-preprocess` | off | Skips the image clean-up. Try this if the clean-up makes results worse, for example on photos or coloured backgrounds. |
| `--no-rotate` | off | Skips automatic rotation |
| `-j, --jobs` | CPU count | Number of pages processed in parallel |
| `--password` | none | Password for encrypted PDFs |

Progress and the confidence for each page are printed to stderr. A confidence below about 70 usually means the scan is poor. Try a higher `--dpi`, or try `--no-preprocess`.
