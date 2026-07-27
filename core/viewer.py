"""
Helpers for the "Document Viewer" pane: embedding a PDF with a page-jump,
and locating the right text block for DOCX (which has no true pages).
"""

import base64
from typing import List, Optional

from core.models import PageBlock


def pdf_data_uri(pdf_bytes: bytes) -> str:
    b64 = base64.b64encode(pdf_bytes).decode("utf-8")
    return f"data:application/pdf;base64,{b64}"


def pdf_iframe_html(pdf_bytes: bytes, page: int, height: int = 720) -> str:
    """Returns an <iframe> that opens the PDF at the given page using the
    browser's native PDF viewer (#page=N). Works in Chrome/Edge/Firefox's
    built-in viewer; falls back to page 1 if the browser ignores the anchor."""
    uri = pdf_data_uri(pdf_bytes)
    src = f"{uri}#page={page}&view=FitH"
    return f"""
    <div style="border:1px solid var(--border-color, #333); border-radius:8px; overflow:hidden;">
        <iframe src="{src}" width="100%" height="{height}" style="border:none;"></iframe>
    </div>
    """


def pdf_open_new_tab_link(pdf_bytes: bytes, page: int, label: str) -> str:
    uri = pdf_data_uri(pdf_bytes)
    href = f"{uri}#page={page}"
    return f'<a href="{href}" target="_blank" rel="noopener">{label} ↗</a>'


import re


def split_page_labels(label: str) -> List[str]:
    """Splits a page label string that might contain multiple pages 
    (e.g., 'Page 1, Page 2', 'Page 1 - Page 3', 'Page 2, 5') into individual 
    single-page labels e.g. ['Page 1', 'Page 2']."""
    if not label:
        return []
    
    raw = str(label).strip()
    if not raw:
        return []
        
    range_match = re.search(r'(?:page|pages|sec|section)?\s*(\d+)\s*[-–—to]+\s*(\d+)', raw, re.IGNORECASE)
    if range_match:
        start_p, end_p = int(range_match.group(1)), int(range_match.group(2))
        if 1 <= start_p <= end_p <= start_p + 50:
            return [f"Page {p}" for p in range(start_p, end_p + 1)]

    digits = re.findall(r'\d+', raw)
    if digits and ("page" in raw.lower() or "pages" in raw.lower() or "," in raw or "&" in raw or "and" in raw.lower()):
        seen = set()
        result = []
        for d in digits:
            p_label = f"Page {d}"
            if p_label not in seen:
                seen.add(p_label)
                result.append(p_label)
        if result:
            return result

    return [raw]


def find_page_block(pages: List[PageBlock], label: str) -> Optional[PageBlock]:
    if not label or not pages:
        return None
    for p in pages:
        if p.label == label:
            return p
    digits = re.findall(r'\d+', str(label))
    if digits:
        target_num = int(digits[0])
        for p in pages:
            if p.page_number == target_num or p.index == target_num:
                return p
    return None

