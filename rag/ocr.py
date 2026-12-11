"""STEP 1 - Load & Extract: image -> text with OCR, keeping the page number."""
import io

import pymupdf
import pytesseract
from PIL import Image

import config


def load_and_extract(pdf_path=config.PDF_PATH):
    """Returns a list of dicts: {page, text, text_layer_chars, images, ocr_chars, method}.

    For every page:
      1. check if the PDF already has a text layer (a scanned PDF has none)
      2. render the page as an image at OCR_DPI
      3. run Tesseract OCR on that image
    The page number travels with the text so we can cite it later.
    """
    doc = pymupdf.open(pdf_path)
    pages = []
    for page in doc:
        page_no = page.number + 1
        text_layer = page.get_text().strip()
        n_images = len(page.get_images())

        pix = page.get_pixmap(dpi=config.OCR_DPI)
        image = Image.open(io.BytesIO(pix.tobytes("png")))
        ocr_text = pytesseract.image_to_string(image, lang=config.OCR_LANG)

        pages.append({
            "page": page_no,
            "text": ocr_text,
            "text_layer_chars": len(text_layer),
            "images": n_images,
            "ocr_chars": len(ocr_text),
            "method": f"OCR (Tesseract, {config.OCR_DPI} dpi)",
        })
    doc.close()
    return pages


def tesseract_version():
    try:
        return str(pytesseract.get_tesseract_version()).split()[0]
    except Exception:
        return "not found"
