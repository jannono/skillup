"""Read the text of a student's CV or certificate so its skills can be extracted.

The file is only read in memory: nothing is written to disk or the database.
Supported: PDF (with selectable text), Word .docx and plain .txt. Scanned
images need OCR, which is out of scope (listed as future work).
"""

import io
from pathlib import PurePath

MAX_BYTES = 5 * 1024 * 1024     # 5 MB per file
MAX_PDF_PAGES = 30
MAX_CHARS = 200_000
SUPPORTED = {".pdf", ".docx", ".txt"}


class DocumentError(ValueError):
    """A file the website can't read; the message is shown to the student."""


def read_document(filename: str, data: bytes) -> str:
    ext = PurePath(filename or "").suffix.lower()
    if ext not in SUPPORTED:
        raise DocumentError("Upload a PDF, Word (.docx) or text file.")
    if len(data) > MAX_BYTES:
        raise DocumentError("That file is over 5 MB. Try a smaller copy.")
    try:
        text = {".pdf": _pdf, ".docx": _docx, ".txt": _txt}[ext](data)
    except DocumentError:
        raise
    except Exception:   # corrupt or password-protected files raise many different errors
        raise DocumentError("That file couldn't be opened. Check it isn't damaged or password-protected.")
    text = text[:MAX_CHARS].strip()
    if not text:
        raise DocumentError("No text found in that file. If it's a scanned photo, "
                            "save it as a PDF with selectable text, or type your skills instead.")
    return text


def _pdf(data: bytes) -> str:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        raise DocumentError("That PDF is password-protected. Upload an unlocked copy.")
    return "\n".join((page.extract_text() or "") for page in reader.pages[:MAX_PDF_PAGES])


def _docx(data: bytes) -> str:
    from docx import Document
    doc = Document(io.BytesIO(data))
    parts = [p.text for p in doc.paragraphs]
    for table in doc.tables:            # many CV templates put skills in tables
        for row in table.rows:
            parts.extend(cell.text for cell in row.cells)
    return "\n".join(parts)


def _txt(data: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore")
