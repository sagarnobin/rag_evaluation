"""Corpus helpers: document list, remote ZIP access (range requests), per-page text extraction."""
from __future__ import annotations

import io
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import httpx
import pandas as pd

from .config import ROOT, get_settings
from .io_utils import write_jsonl

log = logging.getLogger(__name__)

CORPUS = ROOT / "data/corpus"
DOC_LIST = CORPUS / "document_list.csv"
PAPERS = CORPUS / "papers"
PAGES = CORPUS / "pages"
ZIP_INDEX = CORPUS / "zip_index.json"

_ARXIV_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{2})(\d{2})\.\d{4,5}", re.I)
_YEAR_RE = re.compile(r"(?<!\d)(19[89]\d|20[0-2]\d)(?!\d)")


# ------------------------------------------------------------------ document list
def download_document_list(force: bool = False) -> Path:
    if DOC_LIST.exists() and not force:
        return DOC_LIST
    get_settings()  # loads .env
    url = os.environ["CORPUS_SHEET_CSV_URL"]
    r = httpx.get(url, follow_redirects=True, timeout=60)
    r.raise_for_status()
    DOC_LIST.parent.mkdir(parents=True, exist_ok=True)
    DOC_LIST.write_bytes(r.content)
    return DOC_LIST


def _norm(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def title_match(title: str, pdf_name: str) -> float:
    """Similarity of a list title and a PDF file name (file names drop ':' '?' etc.)."""
    from difflib import SequenceMatcher
    stem = re.sub(r"^\d{3} - ", "", Path(pdf_name).stem)
    a, b = _norm(title), _norm(stem)
    if b and (a.startswith(b) or b.startswith(a)):   # long titles are truncated in file names
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


def load_document_list() -> pd.DataFrame:
    """Clean document list: num, title, url, category, plus

    - ``pdf_num`` / ``pdf_name``: the ZIP file (= endpoint ``source``). The sheet's ``Num`` column
      repeats 92, so the file number is the 1-based *row position*, verified by title match;
    - ``year`` / ``month`` from the arXiv id where the URL has one;
    - ``dup_of``: pdf_num of the first row with the same title (duplicate documents).
    """
    raw = pd.read_csv(DOC_LIST, header=None, dtype=str)
    hdr_row = raw.index[raw.iloc[:, 0].str.strip().str.lower() == "num"][0]
    df = raw.iloc[hdr_row + 1:].copy()
    df.columns = ["num", "title", "url", "category"]
    df = df.dropna(subset=["num"])
    df["num"] = df["num"].astype(int)
    for c in ("title", "url", "category"):
        df[c] = df[c].fillna("").str.strip()
    ym = df["url"].map(_arxiv_year_month)
    df["year"] = [y for y, _ in ym]
    df["month"] = [m for _, m in ym]
    df["date_source"] = ["arxiv_id" if y else "" for y, _ in ym]
    df = df.reset_index(drop=True)
    df["pdf_num"] = df.index + 1
    names = pdf_name_map() if ZIP_INDEX.exists() else {}
    df["pdf_name"] = df["pdf_num"].map(lambda n: names.get(n, ""))
    if names:
        df["title_match"] = [round(title_match(t, n), 3) for t, n in zip(df.title, df.pdf_name)]
        bad = df[df.title_match < 0.8]
        if len(bad):
            log.warning("rows whose PDF name does not match the title: %s",
                        bad[["pdf_num", "title", "pdf_name"]].to_dict("records"))
    first = df.drop_duplicates("title").set_index("title")["pdf_num"]
    df["dup_of"] = [first[t] if first[t] != n else pd.NA for t, n in zip(df.title, df.pdf_num)]
    return df


def _arxiv_year_month(url: str) -> tuple[int | None, int | None]:
    m = _ARXIV_RE.search(url or "")
    if not m:
        return None, None
    return 2000 + int(m.group(1)), int(m.group(2))


# ------------------------------------------------------------------ remote zip
def _zip_url() -> str:
    get_settings()
    return os.environ["CORPUS_ZIP_URL"]


def zip_index(refresh: bool = False) -> list[dict[str, Any]]:
    """Name and sizes of all ZIP members (cached in data/corpus/zip_index.json)."""
    if ZIP_INDEX.exists() and not refresh:
        return json.loads(ZIP_INDEX.read_text(encoding="utf-8"))
    from remotezip import RemoteZip
    with RemoteZip(_zip_url()) as z:
        idx = [{"filename": i.filename, "size": i.file_size, "csize": i.compress_size}
               for i in z.infolist()]
    ZIP_INDEX.write_text(json.dumps(idx, indent=0), encoding="utf-8")
    return idx


def pdf_name_map() -> dict[int, str]:
    """num -> PDF base name as served by the endpoint (e.g. '175 - WOLF.pdf')."""
    out: dict[int, str] = {}
    for e in zip_index():
        base = Path(e["filename"]).name
        m = re.match(r"(\d{3}) - ", base)
        if m and base.lower().endswith(".pdf"):
            num = int(m.group(1))
            if num in out:
                log.warning("two PDFs for num %d: %s | %s", num, out[num], base)
            out.setdefault(num, base)
    return out


_WIN_BAD = re.compile(r'[<>:"/\|?*]')


def local_name(pdf_name: str) -> str:
    """File-system-safe local name. ZIP/endpoint names may contain ':' (invalid on Windows, and
    silently creates an NTFS alternate data stream). ``pdf_name`` stays the join key."""
    return _WIN_BAD.sub("_", pdf_name)


def local_pdf(pdf_name: str) -> Path:
    return PAPERS / local_name(pdf_name)


def fetch_pdfs(names: Iterable[str]) -> list[Path]:
    """Extract only the named PDFs from the remote ZIP (HTTP range requests). Idempotent."""
    from remotezip import RemoteZip
    PAPERS.mkdir(parents=True, exist_ok=True)
    names = list(names)
    want = [n for n in names if not local_pdf(n).exists()]
    if want:
        members = {Path(e["filename"]).name: e["filename"] for e in zip_index()}
        with RemoteZip(_zip_url()) as z:
            for n in want:
                data = z.read(members[n])
                tmp = PAPERS / (local_name(n) + ".part")
                tmp.write_bytes(data)
                tmp.replace(local_pdf(n))
                log.info("fetched %s (%.1f MB)", n, len(data) / 1e6)
    return [local_pdf(n) for n in names]


# ------------------------------------------------------------------ page text
@dataclass
class PageText:
    page: int          # 1-based physical page index
    text: str
    n_chars: int
    n_words: int
    n_images: int
    low_text: bool


LOW_TEXT_CHARS = 200


def extract_pages(pdf_path: Path) -> list[PageText]:
    import pymupdf
    pages: list[PageText] = []
    with pymupdf.open(pdf_path) as doc:
        for i, pg in enumerate(doc, start=1):
            text = pg.get_text("text")
            n_chars = len(text.strip())
            pages.append(PageText(page=i, text=text, n_chars=n_chars, n_words=len(text.split()),
                                  n_images=len(pg.get_images(full=False)),
                                  low_text=n_chars < LOW_TEXT_CHARS))
    return pages


def pages_path(pdf_name: str) -> Path:
    return PAGES / (Path(local_name(pdf_name)).stem + ".jsonl")


def write_pages(pdf_name: str, pages: list[PageText]) -> Path:
    out = pages_path(pdf_name)
    write_jsonl(out, ({"source": pdf_name, **p.__dict__} for p in pages))
    return out


def load_pages(pdf_name: str) -> list[dict[str, Any]]:
    with open(pages_path(pdf_name), encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ------------------------------------------------------------------ body pages / chunking
_REF_HEADING = re.compile(r"^\s*(?:\d+\.?\s*)?(references|bibliography|works cited)\s*$",
                          re.I | re.M)
_CITE_PAT = re.compile(r"\[\d+(?:,\s*\d+)*\]|et al\.|arXiv|doi\.org|\(\d{4}[a-z]?\)|\b(?:19|20)\d{2}\.")


def citation_density(text: str) -> float:
    """Citation-like patterns per 100 words (reference lists score high)."""
    words = max(len(text.split()), 1)
    return 100 * len(_CITE_PAT.findall(text)) / words


def body_pages(pdf_name: str, max_cite_density: float = 6.0) -> list[dict[str, Any]]:
    """Main-body pages: before the first 'References' heading, no low-text pages, and no pages
    that look like reference lists. Falls back to all non-low-text pages."""
    pages = load_pages(pdf_name)
    # first References heading that is not on a table-of-contents page (dot leaders)
    cut = next((p["page"] for p in pages if _REF_HEADING.search(p["text"])
                and p["text"].count(". .") < 20), None)
    body = [p for p in pages if (cut is None or p["page"] < cut) and not p["low_text"]
            and citation_density(p["text"]) <= max_cite_density]
    return body or [p for p in pages if not p["low_text"]]


def dehyphenate(text: str) -> str:
    """Join words split by end-of-line hyphenation ('misclassi-\nfied' -> 'misclassified')."""
    return re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)


def clean_page_text(text: str) -> str:
    return re.sub(r"\s+", " ", dehyphenate(text)).strip()


def chunk_words(text: str, max_words: int = 150, min_words: int = 60) -> list[str]:
    """Split cleaned text into chunks of <= max_words at sentence boundaries."""
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z(\[])", text)
    chunks, cur = [], []
    for s in sents:
        w = s.split()
        if cur and len(cur) + len(w) > max_words:
            chunks.append(" ".join(cur))
            cur = []
        cur.extend(w[:max_words])
    if cur:
        chunks.append(" ".join(cur))
    return [c for c in chunks if len(c.split()) >= min_words]
