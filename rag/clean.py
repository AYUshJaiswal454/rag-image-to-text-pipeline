"""STEP 2 - Clean the OCR text.

Five methods, each one counted so STEP 2 can print how much it did:
  1. Text Normalization      - unicode NFKC, curly quotes, dashes, broken hyphens
  2. Page Number Removal     - lines like "Page 3 of 5", "- 3 -", "3"
  3. Header and Footer Removal - lines repeated at the top/bottom of most pages
  4. Duplicate Text Removal  - a paragraph that already appeared earlier
  5. Whitespace Removal      - join broken lines, extra spaces, empty lines
"""
import re
import unicodedata
from collections import Counter

import config

PAGE_NUM_RE = re.compile(r"^\s*(page\s*\d+(\s*(of|/)\s*\d+)?|-?\s*\d{1,3}\s*-?)\s*$", re.I)

REPLACEMENTS = {
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", " ": " ", "­": "",
}


def _normalize(text, counts):
    new = unicodedata.normalize("NFKC", text)
    for bad, good in REPLACEMENTS.items():
        counts["Text Normalization"] += new.count(bad)
        new = new.replace(bad, good)
    # "connec-\ntion" -> "connection" (word broken across two lines)
    new, n = re.subn(r"(\w)-\n(\w)", r"\1\2", new)
    counts["Text Normalization"] += n
    # count NFKC changes such as ligatures (fi, fl) by length difference
    counts["Text Normalization"] += abs(len(unicodedata.normalize("NFKC", text)) - len(text))
    return new


def _line_key(line):
    """Same line on different pages may differ only by numbers -> mask digits."""
    return re.sub(r"\d+", "#", line.strip().lower())


def _find_headers_footers(pages_lines):
    n_pages = len(pages_lines)
    edge_counter = Counter()
    for lines in pages_lines:
        non_empty = [l for l in lines if l.strip()]
        edge = non_empty[:config.HEADER_FOOTER_LINES] + non_empty[-config.HEADER_FOOTER_LINES:]
        for key in {_line_key(l) for l in edge}:
            edge_counter[key] += 1
    need = max(2, int(round(config.HEADER_FOOTER_MIN_SHARE * n_pages)))
    return {k for k, c in edge_counter.items() if c >= need}


def clean_pages(pages):
    """pages: output of STEP 1. Returns (cleaned_pages, counts)."""
    counts = Counter({m: 0 for m in ["Whitespace Removal", "Header and Footer Removal",
                                     "Page Number Removal", "Duplicate Text Removal",
                                     "Text Normalization"]})

    # 1. normalization
    norm = [_normalize(p["text"], counts) for p in pages]
    pages_lines = [t.split("\n") for t in norm]

    # 2 + 3. page numbers, then repeated headers / footers
    repeated = _find_headers_footers(pages_lines)
    kept_lines = []
    for lines in pages_lines:
        keep = []
        for line in lines:
            if line.strip() and PAGE_NUM_RE.match(line):
                counts["Page Number Removal"] += 1
            elif line.strip() and _line_key(line) in repeated:
                counts["Header and Footer Removal"] += 1
            else:
                keep.append(line)
        kept_lines.append(keep)

    # 5. whitespace: rebuild paragraphs (blank line = paragraph break)
    paragraphs_per_page = []
    for lines in kept_lines:
        paras, cur = [], []
        for line in lines:
            if line.strip():
                if line != line.strip() or "  " in line:
                    counts["Whitespace Removal"] += 1
                cur.append(re.sub(r"\s+", " ", line.strip()))
            elif cur:
                paras.append(cur)
                cur = []
        if cur:
            paras.append(cur)
        joined = []
        for p in paras:
            counts["Whitespace Removal"] += len(p) - 1   # line breaks inside a paragraph
            joined.append(" ".join(p))
        paragraphs_per_page.append(joined)

    # 4. duplicates across the whole document (keep first appearance)
    seen = set()
    cleaned = []
    for page, paras in zip(pages, paragraphs_per_page):
        unique = []
        for para in paras:
            key = re.sub(r"\W+", " ", para.lower()).strip()
            if len(key) > 40 and key in seen:
                counts["Duplicate Text Removal"] += 1
                continue
            seen.add(key)
            unique.append(para)
        cleaned.append({"page": page["page"], "text": "\n\n".join(unique)})

    return cleaned, counts
