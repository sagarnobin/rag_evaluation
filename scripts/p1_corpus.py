"""Phase 1: document list, paper sampling, selective PDF fetch, per-page text extraction.

Steps (run all by default, or pick with --step):
  list     download the document list (Google Sheet CSV) and the ZIP index (range requests)
  sample   stratified sample of papers -> data/corpus/sample.csv (+ data/corpus/documents.csv)
  fetch    extract only the needed PDFs from the remote ZIP (HTTP range requests)
  extract  per-page text with PyMuPDF -> data/corpus/pages/<pdf stem>.jsonl, page stats
  coverage add papers that fail the coverage probes (results/title_probe.csv,
           results/content_probe.csv from scripts/p4_system_tests.py) to the sample as
           purposive, then fetch + extract them. Idempotent. (D13)
  verify   check that the endpoint's `page` field is the 1-based physical page (uses cached
           recon responses; fetches the PDFs they cite)

No endpoint requests are made in this phase.

Usage (PowerShell):
    .venv\\Scripts\\python scripts\\p1_corpus.py --dry-run
    .venv\\Scripts\\python scripts\\p1_corpus.py
    .venv\\Scripts\\python scripts\\p1_corpus.py --step verify
"""
from __future__ import annotations

import argparse
import json
import logging
import re

import numpy as np
import pandas as pd

from _bootstrap import ROOT, setup_logging

from leval.config import get_settings
from leval.corpus import (CORPUS, ZIP_INDEX, download_document_list, extract_pages, fetch_pdfs, local_pdf,
                          load_document_list, pages_path, write_pages, zip_index)
from leval.io_utils import read_jsonl

log = logging.getLogger("p1_corpus")

SAMPLE_CSV = CORPUS / "sample.csv"
DOCS_CSV = CORPUS / "documents.csv"
PAGE_STATS = CORPUS / "page_stats.csv"
PAGE_VERIFY = CORPUS / "page_verification.csv"

# 28 sheet categories -> 8 topic groups (small categories merged with their nearest neighbour)
TOPIC_GROUPS = {
    "Fundamentals": "Foundations",
    "Emergent Abilities and World Models": "Foundations",
    "Self-improvement/Evolution": "Foundations",
    "Prompt Engineering/Context Engineering": "Prompting & RAG",
    "Retrieval-Augmented Generation": "Prompting & RAG",
    "Building Agents": "Building agents",
    "AI Agent Frameworks": "Building agents",
    "Evaluating Agents": "Evaluating agents",
    "Challenges: Safety and Security": "Risks & ethics",
    "Challenges: Other": "Risks & ethics",
    "Ethics": "Risks & ethics",
    "(Design for) Human-AI Interaction": "Human-AI interaction",
    "Applications: Science": "Applications: science",
}
DEFAULT_GROUP = "Applications: other"

# papers per group: proportional to group size (~24 / 180), minimum 2
ALLOCATION = {
    "Foundations": 3, "Prompting & RAG": 2, "Building agents": 4, "Evaluating agents": 3,
    "Risks & ethics": 3, "Human-AI interaction": 2, "Applications: science": 3,
    "Applications: other": 4,
}

_YEAR_RE = re.compile(r"(?<!\d)(20[0-2]\d)(?!\d)")
LARGE_PDF_MB = 30


# ------------------------------------------------------------------ frame
def source_type(url: str) -> str:
    u = url.lower()
    if "arxiv.org" in u:
        return "arxiv"
    if any(k in u for k in ("doi.org", "neurips.cc", "aclanthology", "sciencedirect", "nature.com",
                            "frontiersin", "springer", "acm.org", "ieee", "openreview",
                            "preprints.org", "iza.org", "science.org", "pnas")):
        return "journal/conference/preprint"
    return "web/blog/other"


def era(year: float | None) -> str:
    if year is None or pd.isna(year):
        return "unknown"
    if year <= 2023:
        return "<=2023"
    return "2024-2025" if year <= 2025 else "2026"


def build_frame() -> pd.DataFrame:
    df = load_document_list()
    sizes = {e["filename"].split("/")[-1]: e["size"] for e in zip_index()}
    df["pdf_mb"] = df.pdf_name.map(lambda n: round(sizes.get(n, 0) / 1e6, 2))
    # fallback year from the URL (e.g. neurips .../2017/..., feduc.2024.xxx)
    fallback = df.url.map(lambda u: int(m.group(1)) if (m := _YEAR_RE.search(u)) else None)
    df["year"] = df.year.fillna(fallback)
    df.loc[df.date_source.eq("") & df.year.notna(), "date_source"] = "url"
    df["era"] = df.year.map(era)
    df["topic_group"] = df.category.map(lambda c: TOPIC_GROUPS.get(c, DEFAULT_GROUP))
    df["source_type"] = df.url.map(source_type)
    df.to_csv(DOCS_CSV, index=False)
    return df


# ------------------------------------------------------------------ sampling
def systematic_pick(g: pd.DataFrame, k: int, rng: np.random.Generator) -> pd.DataFrame:
    """Sort by era (random tie-break) and take k evenly spaced rows from a random start,
    so each group's era mix is represented proportionally."""
    era_order = {"<=2023": 0, "2024-2025": 1, "2026": 2, "unknown": 3}
    g = g.assign(_e=g.era.map(era_order), _r=rng.random(len(g))).sort_values(["_e", "_r"])
    step = len(g) / k
    start = rng.random() * step
    idx = [int(start + i * step) for i in range(k)]
    return g.iloc[idx].drop(columns=["_e", "_r"])


def purposive_rules(df: pd.DataFrame, frame: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    """(reason, mask) for properties the sample must contain; one doc is swapped in per unmet rule."""
    dup_titles = set(df.loc[df.dup_of.notna(), "title"])
    return [
        ("document duplicated in the corpus (indexed twice?)", frame.title.isin(dup_titles)),
        ("non-academic web/blog format", frame.source_type.eq("web/blog/other")),
        (f"very large, figure-heavy PDF (>= {LARGE_PDF_MB} MB)", frame.pdf_mb >= LARGE_PDF_MB),
    ]


def sample_papers(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = df[df.dup_of.isna()].copy()          # second copies of duplicates are not sampled
    picks = []
    for grp, k in ALLOCATION.items():
        g = frame[frame.topic_group == grp]
        p = systematic_pick(g, k, rng)
        p["selection"] = "stratified"
        p["rationale"] = f"topic group '{grp}' ({len(g)} docs, {k} drawn); era-spread systematic draw"
        picks.append(p)
    sample = pd.concat(picks)
    for reason, mask in purposive_rules(df, frame):
        if mask.loc[mask.index.isin(sample.index)].any():
            continue
        cands = frame[mask & ~frame.index.isin(sample.index)]
        chosen = cands.sample(1, random_state=int(rng.integers(1 << 31))).iloc[0]
        # swap out a stratified pick from the same group, preferring the same era
        same_grp = sample[(sample.topic_group == chosen.topic_group) &
                          (sample.selection == "stratified")]
        same_era = same_grp[same_grp.era == chosen.era]
        out_idx = (same_era if len(same_era) else same_grp).index[-1]
        log.info("purposive: '%s' -> swap in %s, swap out %s", reason, chosen.pdf_name,
                 sample.loc[out_idx, "pdf_name"])
        sample = sample.drop(out_idx)
        row = chosen.to_frame().T
        row["selection"] = "purposive"
        row["rationale"] = (f"purposive: {reason}; replaces {df.loc[out_idx, 'pdf_name']} in "
                            f"group '{chosen.topic_group}'")
        sample = pd.concat([sample, row])
    cols = ["pdf_num", "pdf_name", "title", "category", "topic_group", "year", "era",
            "source_type", "pdf_mb", "url", "selection", "rationale"]
    return sample[cols].sort_values("pdf_num").reset_index(drop=True)


def report_balance(df: pd.DataFrame, sample: pd.DataFrame) -> None:
    frame = df[df.dup_of.isna()]
    for col in ("topic_group", "era", "source_type"):
        comp = pd.DataFrame({"corpus_%": (frame[col].value_counts(normalize=True) * 100).round(0),
                             "sample_n": sample[col].value_counts()}).fillna(0)
        log.info("balance by %s:\n%s", col, comp.to_string())


# ------------------------------------------------------------------ extract
def extract_all(names: list[str]) -> pd.DataFrame:
    rows = []
    for n in names:
        pp = pages_path(n)
        if pp.exists():
            pages = list(read_jsonl(pp))
        else:
            extracted = extract_pages(local_pdf(n))
            write_pages(n, extracted)
            pages = [p.__dict__ for p in extracted]
        n_pages = len(pages)
        low = [p["page"] for p in pages if p["low_text"]]
        words = sum(p["n_words"] for p in pages)
        hyph = sum(len(re.findall(r"[a-z]-\n[a-z]", p["text"])) for p in pages)
        rows.append({"pdf_name": n, "n_pages": n_pages, "n_words": words,
                     "words_per_page": round(words / max(n_pages, 1)),
                     "low_text_pages": len(low), "low_text_page_list": low[:20],
                     "hyphen_linebreaks": hyph,
                     "scanned_suspect": n_pages > 0 and len(low) / n_pages > 0.5})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ verify page numbering
def _shingles(text: str, n: int = 6) -> set[tuple[str, ...]]:
    w = re.sub(r"[^a-z0-9]+", " ", text.lower()).split()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def recon_chunks() -> list[dict]:
    out, seen = [], set()
    for d in read_jsonl(ROOT / "data/raw/recon.jsonl"):
        j = d["result"].get("response_json") if d["kind"] == "http" else None
        if isinstance(j, dict):
            for c in j.get("contexts") or []:
                if c["text"] not in seen:
                    seen.add(c["text"])
                    out.append(c)
    return out


def verify_pages(max_pdfs: int) -> pd.DataFrame:
    chunks = recon_chunks()
    counts = pd.Series([c["source"] for c in chunks]).value_counts()
    sources = sorted(counts.index, key=lambda s: (-counts[s], s))[:max_pdfs]
    fetch_pdfs(sources)
    rows = []
    for src in sources:
        if not pages_path(src).exists():
            write_pages(src, extract_pages(local_pdf(src)))
        pages = list(read_jsonl(pages_path(src)))
        psh = {p["page"]: _shingles(p["text"]) for p in pages}
        for c in (c for c in chunks if c["source"] == src):
            cs = _shingles(c["text"])
            if not cs:
                continue
            cont = {pg: len(cs & s) / len(cs) for pg, s in psh.items()}
            best = max(cont, key=cont.get)
            # a chunk can straddle two pages: also record the share on the reported page
            rows.append({"source": src, "reported_page": c["page"], "best_page": best,
                         "best_containment": round(cont[best], 3),
                         "containment_on_reported": round(cont.get(c["page"], 0.0), 3),
                         "containment_on_next": round(cont.get(c["page"] + 1, 0.0), 3),
                         "offset": best - c["page"], "chunk_words": len(c["text"].split())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ coverage failures
def add_coverage_failures(df: pd.DataFrame) -> pd.DataFrame:
    """Add title-probe misses to the sample (purposive), classified with the content probe."""
    tp = pd.read_csv(ROOT / "results/title_probe.csv")
    cp_path = ROOT / "results/content_probe.csv"
    cp = pd.read_csv(cp_path) if cp_path.exists() else pd.DataFrame(columns=["pdf_num", "hit_at_5"])
    sample = pd.read_csv(SAMPLE_CSV)
    if "coverage_status" not in sample:
        sample["coverage_status"] = "retrieved_by_title"
    misses = tp.loc[~tp.hit_at_5, "pdf_num"].tolist()
    for num in misses:
        hits = cp.loc[cp.pdf_num == num, "hit_at_5"]
        status = ("indexed_but_title_query_fails" if hits.any() else
                  "not_retrievable_likely_not_indexed" if len(hits) else "title_probe_miss")
        if num == 12:   # manual check (D14): PDF content is a different document than the title
            status = "indexed_but_wrong_document"
        reason = f"purposive: coverage failure ({status})"
        if num in sample.pdf_num.values:
            i = sample.index[sample.pdf_num == num][0]
            sample.loc[i, "coverage_status"] = status
            if reason not in str(sample.loc[i, "rationale"]):
                sample.loc[i, "rationale"] = f"{sample.loc[i, 'rationale']}; also {reason}"
            continue
        row = df[df.pdf_num == num].iloc[0]
        new = {c: row[c] for c in ["pdf_num", "pdf_name", "title", "category", "topic_group",
                                   "year", "era", "source_type", "pdf_mb", "url"]}
        new.update(selection="purposive", rationale=reason, coverage_status=status)
        sample = pd.concat([sample, pd.DataFrame([new])], ignore_index=True)
        log.info("added %s (%s)", row.pdf_name, status)
    sample = sample.sort_values("pdf_num").reset_index(drop=True)
    sample.to_csv(SAMPLE_CSV, index=False)
    return sample


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--step", choices=["list", "sample", "coverage", "fetch", "extract", "verify",
                                       "all"],
                    default="all")
    ap.add_argument("--dry-run", action="store_true",
                    help="no downloads; uses cached list/index, prints the sample only")
    ap.add_argument("--limit", type=int, default=None, help="fetch/extract only the first N papers")
    ap.add_argument("--verify-pdfs", type=int, default=6,
                    help="number of recon-cited PDFs to fetch for page verification")
    ap.add_argument("--force-sample", action="store_true", help="redraw even if sample.csv exists")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    setup_logging(args.verbose)
    seed = int(get_settings(require_env=not args.dry_run).cfg["seed"])
    steps = (["list", "sample", "coverage", "fetch", "extract", "verify"] if args.step == "all"
             else [args.step])
    if "coverage" in steps and not (ROOT / "results/title_probe.csv").exists():
        log.info("no results/title_probe.csv yet: skipping coverage step")
        steps.remove("coverage")

    if "list" in steps and not args.dry_run:
        download_document_list()
        if not ZIP_INDEX.exists():
            zip_index(refresh=True)
    df = build_frame()
    log.info("document list: %d rows, %d unique titles, %d PDFs in ZIP index", len(df),
             df.title.nunique(), len([e for e in zip_index() if e["filename"].endswith(".pdf")]))

    if "sample" in steps:
        if SAMPLE_CSV.exists() and not args.force_sample:
            sample = pd.read_csv(SAMPLE_CSV)
            log.info("sample.csv exists (%d papers); use --force-sample to redraw", len(sample))
        else:
            sample = sample_papers(df, seed)
            if not args.dry_run:
                sample.to_csv(SAMPLE_CSV, index=False)
        report_balance(df, sample)
        log.info("sample:\n%s", sample[["pdf_num", "topic_group", "era", "source_type", "pdf_mb",
                                        "selection", "title"]].to_string())
    if args.dry_run:
        return

    if "coverage" in steps:
        sample = add_coverage_failures(df)
        log.info("sample now %d papers; coverage status: %s", len(sample),
                 sample.coverage_status.value_counts().to_dict())
        steps += [s for s in ("fetch", "extract") if s not in steps]
    sample = pd.read_csv(SAMPLE_CSV)
    names = sample.pdf_name.tolist()[: args.limit]
    if "fetch" in steps:
        fetch_pdfs(names)
    if "extract" in steps:
        stats = extract_all(names)
        stats.to_csv(PAGE_STATS, index=False)
        log.info("page stats:\n%s", stats.drop(columns=["low_text_page_list"]).to_string())
    if "verify" in steps:
        v = verify_pages(args.verify_pdfs)
        v.to_csv(PAGE_VERIFY, index=False)
        log.info("page verification (%d chunks):\n%s", len(v), v.to_string())
        log.info("offset counts: %s", v.offset.value_counts().to_dict())


if __name__ == "__main__":
    main()
