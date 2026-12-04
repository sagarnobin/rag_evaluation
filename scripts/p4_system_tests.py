"""Phase 4: system tests (functional / nonfunctional / component diagnostics).

Implemented so far:
  content-probe follow-up for title-probe misses: query a 40-word passage from the paper's own
                text (after "Abstract", else from ~1500 chars into pages 1-3). If the paper is
                retrieved now, it is indexed and the title query was the problem; if not, the
                paper is likely not (properly) indexed.
  title-probe   coverage test: query every unique document title on /v1/context and record
                whether (and at which rank) that document is retrieved. Catches failed ingestion
                (e.g. scanned or unparseable PDFs) and duplicate indexing. Run before Phase 2 (D13).

  latency       10 test questions per route, sequential vs 2-parallel (40 requests, fresh
                repeat indices so the cache does not serve them) -> results/latency.csv
  analyze       offline component diagnostics from raw_responses.jsonl / recon.jsonl (no
                requests): route consistency, determinism, duplicate/overlapping chunks,
                extraction artefacts, score distributions (threshold feasibility), UX proxies,
                tokens + cost -> results/system_tests.csv, results/component_diagnostics.csv

Outputs: data/raw/system_tests.jsonl (one record per endpoint call, schema of raw_responses),
         results/title_probe.csv (one row per unique title).

Usage (PowerShell):
    .venv\\Scripts\\python scripts\\p4_system_tests.py title-probe --dry-run
    .venv\\Scripts\\python scripts\\p4_system_tests.py title-probe --limit 5
    .venv\\Scripts\\python scripts\\p4_system_tests.py title-probe
"""
from __future__ import annotations

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pandas as pd

from _bootstrap import ROOT, setup_logging

from leval.config import get_settings
from leval.corpus import load_document_list
from leval.endpoint_client import EndpointClient, EndpointResult
from leval.io_utils import read_jsonl, write_jsonl

log = logging.getLogger("p4_system_tests")

SYSTEM_TESTS = ROOT / "data/raw/system_tests.jsonl"
RESULTS = ROOT / "results"


def raw_record(test_id: str, r: EndpointResult) -> dict[str, Any]:
    """Same schema as raw_responses.jsonl."""
    return {"call_id": r.call_id, "test_id": test_id, "route": r.route, "repeat": r.repeat,
            "request_body": r.request_body, "status_code": r.status_code,
            "response_json": r.response_json, "latency_ms": r.latency_ms,
            "timestamp_utc": r.timestamp_utc, "error": r.error, "cached": r.cached}


def merge_system_tests(new: list[dict[str, Any]]) -> None:
    """Upsert records by test_id so re-runs do not duplicate lines."""
    existing: dict[str, dict[str, Any]] = {}
    # read_jsonl splits on newline only; str.splitlines() would also split on U+2028 in strings
    for d in read_jsonl(SYSTEM_TESTS):
        existing[d["test_id"]] = d
    for d in new:
        existing[d["test_id"]] = d
    write_jsonl(SYSTEM_TESTS, existing.values())


# ------------------------------------------------------------------ title probe
def title_probe(ec: EndpointClient, limit: int | None, dry_run: bool) -> pd.DataFrame:
    df = load_document_list()
    # one query per unique title; all PDFs sharing the title count as "the paper"
    groups = df.groupby("title", sort=False)["pdf_name"].apply(list).reset_index()
    groups = groups.merge(df.drop_duplicates("title")[["title", "pdf_num", "category"]], on="title")
    if limit:
        groups = groups.head(limit)
    log.info("title probe: %d unique titles (%d requests unless cached); ledger at %d",
             len(groups), len(groups), ec.requests_used)
    if dry_run:
        for _, g in groups.head(10).iterrows():
            log.info("[dry-run] %03d %s", g.pdf_num, g.title[:80])
        return pd.DataFrame()

    def run(row) -> tuple[Any, EndpointResult]:
        return row, ec.context(row.title, tag=f"p4:title_probe:{row.pdf_num:03d}")

    rows, raws = [], []
    with ThreadPoolExecutor(max_workers=2) as pool:      # client also caps at 2 in flight
        for row, r in pool.map(run, [g for _, g in groups.iterrows()]):
            test_id = f"title_probe_{row.pdf_num:03d}"
            raws.append(raw_record(test_id, r))
            ctxs = (r.response_json or {}).get("contexts") or [] if r.status_code == 200 else []
            srcs = [c["source"] for c in ctxs]
            own = set(row.pdf_name)
            ranks = [i + 1 for i, s in enumerate(srcs) if s in own]
            rows.append({
                "pdf_num": row.pdf_num, "title": row.title, "category": row.category,
                "pdf_names": " | ".join(row.pdf_name), "n_copies": len(row.pdf_name),
                "status": r.status_code, "n_contexts": len(ctxs),
                "hit_at_1": bool(ranks and ranks[0] == 1), "hit_at_5": bool(ranks),
                "first_rank": ranks[0] if ranks else None, "n_own_chunks": len(ranks),
                "copies_retrieved": len({s for s in srcs if s in own}),
                "top_score": ctxs[0]["score"] if ctxs else None,
                "own_top_score": max((c["score"] for c in ctxs if c["source"] in own),
                                     default=None),
                "top_source": srcs[0] if srcs else None,
                "pages_retrieved": ";".join(str(c["page"]) for c in ctxs if c["source"] in own),
                "latency_ms": round(r.latency_ms, 1) if r.latency_ms else None,
                "cached": r.cached,
            })
    merge_system_tests(raws)
    out = pd.DataFrame(rows).sort_values("pdf_num")
    RESULTS.mkdir(exist_ok=True)
    out.to_csv(RESULTS / "title_probe.csv", index=False)
    n = len(out)
    log.info("hit@1 %d/%d (%.1f%%), hit@5 %d/%d (%.1f%%), ledger now %d",
             out.hit_at_1.sum(), n, 100 * out.hit_at_1.mean(), out.hit_at_5.sum(), n,
             100 * out.hit_at_5.mean(), ec.requests_used)
    return out


# ------------------------------------------------------------------ content probe
def passage_query(pdf_name: str, n_words: int = 40, where: str = "front") -> str:
    import re
    from leval.corpus import load_pages
    pages = load_pages(pdf_name)
    if where == "middle":
        # first page from the middle on whose 40-word window (after skipping 20 words) is mostly
        # prose (>= 80% purely alphabetic tokens): avoids code listings and number tables
        for pg in pages[len(pages) // 2:] + pages[:len(pages) // 2]:
            text = re.sub(r"(\w)- (\w)", r"\1\2", " ".join(pg["text"].split()))
            window = text.split()[20:20 + n_words]
            alpha = sum(w.strip(".,;:()").isalpha() for w in window)
            if len(window) == n_words and alpha / n_words >= 0.8:
                return " ".join(window)
        raise ValueError(f"no prose window found in {pdf_name}")
    txt = " ".join(" ".join(p["text"].split()) for p in pages[:3])
    txt = re.sub(r"(\w)- (\w)", r"\1\2", txt)          # re-join hyphenated line breaks
    i = txt.lower().find("abstract")
    start = i + len("abstract") if i >= 0 else 1500
    words = txt[start:].split()
    if i < 0:
        words = words[1:]                                  # drop a possibly cut first word
    return " ".join(words[:n_words])


def content_probe(ec: EndpointClient, nums: list[int] | None, dry_run: bool,
                  where: str = "front") -> pd.DataFrame:
    from leval.corpus import fetch_pdfs, local_pdf, extract_pages, pages_path, write_pages
    df = load_document_list()
    if nums is None:
        tp = pd.read_csv(RESULTS / "title_probe.csv")
        nums = tp.loc[~tp.hit_at_5, "pdf_num"].tolist()
    sub = df[df.pdf_num.isin(nums)]
    if not dry_run:
        fetch_pdfs(sub.pdf_name)
    rows, raws = [], []
    for _, d in sub.iterrows():
        if not pages_path(d.pdf_name).exists():
            write_pages(d.pdf_name, extract_pages(local_pdf(d.pdf_name)))
        q = passage_query(d.pdf_name, where=where)
        if dry_run:
            log.info("[dry-run] %03d %s", d.pdf_num, q[:120])
            continue
        sfx = "" if where == "front" else f"_{where}"
        r = ec.context(q, tag=f"p4:content_probe{sfx}:{d.pdf_num:03d}")
        raws.append(raw_record(f"content_probe{sfx}_{d.pdf_num:03d}", r))
        ctxs = (r.response_json or {}).get("contexts") or []
        srcs = [c["source"] for c in ctxs]
        ranks = [i + 1 for i, src in enumerate(srcs) if src == d.pdf_name]
        rows.append({"pdf_num": d.pdf_num, "title": d.title, "passage": where, "query": q,
                     "hit_at_5": bool(ranks), "first_rank": ranks[0] if ranks else None,
                     "n_own_chunks": len(ranks),
                     "top_score": ctxs[0]["score"] if ctxs else None,
                     "top_source": srcs[0] if srcs else None,
                     "pages_retrieved": ";".join(str(c["page"]) for c in ctxs
                                                 if c["source"] == d.pdf_name)})
    if dry_run:
        return pd.DataFrame()
    merge_system_tests(raws)
    out = pd.DataFrame(rows)
    path = RESULTS / "content_probe.csv"
    if path.exists():                      # upsert by (pdf_num, passage)
        old = pd.read_csv(path)
        if "passage" not in old:
            old["passage"] = "front"
        old = old[~old.set_index(["pdf_num", "passage"]).index.isin(
            out.set_index(["pdf_num", "passage"]).index)]
        out = pd.concat([old, out]).sort_values(["pdf_num", "passage"])
    out.to_csv(path, index=False)
    log.info("content probe: hit@5 %d/%d; ledger now %d", out.hit_at_5.sum(), len(out),
             ec.requests_used)
    return out


# ------------------------------------------------------------------ latency
LAT_REPEAT = {"sequential": 101, "parallel": 102}
N_LAT = 10


def latency_test(ec: EndpointClient, dry_run: bool) -> pd.DataFrame:
    import random
    import time
    ts = pd.read_csv(ROOT / "data/testset/testset.csv", keep_default_na=False)
    ans = ts[ts.question_type.isin(["single_hop_specific", "multi_hop", "paraphrased_abstract",
                                    "table_figure_equation"])]
    qs = random.Random(7).sample(list(zip(ans.id, ans.question)), N_LAT)
    if dry_run:
        log.info("[dry-run] latency on %d questions x 2 routes x 2 modes", len(qs))
        return pd.DataFrame()
    rows, raws = [], []

    def call(args):
        (tid, q), route, mode = args
        rep = LAT_REPEAT[mode]
        r = (ec.chat([{"role": "user", "content": q}], repeat=rep, tag=f"p4:lat:{mode}")
             if route == "chat" else ec.context(q, repeat=rep, tag=f"p4:lat:{mode}"))
        return tid, route, mode, r

    for mode in ("sequential", "parallel"):
        for route in ("context", "chat"):
            jobs = [(q, route, mode) for q in qs]
            t0 = time.perf_counter()
            if mode == "sequential":
                res = [call(j) for j in jobs]
            else:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    res = list(pool.map(call, jobs))
            wall = time.perf_counter() - t0
            for tid, rt, md, r in res:
                raws.append(raw_record(f"latency_{md}_{rt}_{tid}", r))
                usage = (r.response_json or {}).get("usage") or {}
                rows.append({"test_id": tid, "route": rt, "mode": md, "status": r.status_code,
                             "latency_ms": r.latency_ms, "ttfb_ms": r.ttfb_ms,
                             "response_bytes": r.response_bytes, "cached": r.cached,
                             "batch_wall_s": round(wall, 2),
                             "prompt_tokens": usage.get("prompt_tokens"),
                             "completion_tokens": usage.get("completion_tokens")})
    merge_system_tests(raws)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "latency.csv", index=False)
    summ = out.groupby(["route", "mode"]).latency_ms.describe(percentiles=[.25, .5, .75, .9, .95])
    log.info("latency (ms):\n%s\nledger now %d", summ.round(0).to_string(), ec.requests_used)
    return out


# ------------------------------------------------------------------ offline analysis
NOVA_LITE_PRICE = {"input_per_1k": 0.00006, "output_per_1k": 0.00024}   # USD, see README


def _shingles(t: str, n: int = 5) -> set:
    w = t.lower().split()
    return {tuple(w[i:i + n]) for i in range(max(len(w) - n + 1, 0))}


def chunk_pair_stats(ctxs: list[dict]) -> dict[str, Any]:
    texts = [c["text"] for c in ctxs]
    exact = near = 0
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if texts[i] == texts[j]:
                exact += 1
                continue
            a, b = _shingles(texts[i]), _shingles(texts[j])
            if a and b and len(a & b) / min(len(a), len(b)) >= 0.5:
                near += 1
    return {"exact_dup_pairs": exact, "near_dup_pairs": near,
            "has_dup": exact + near > 0}


def artefacts(text: str) -> dict[str, Any]:
    import re
    from leval.corpus import citation_density
    return {"hyphen_breaks": len(re.findall(r"[a-z]- [a-z]", text)),
            "reference_list_like": citation_density(text) > 6.0}


def analyze() -> pd.DataFrame:
    import re
    from difflib import SequenceMatcher
    from leval.io_utils import read_jsonl
    ts = pd.read_csv(ROOT / "data/testset/testset.csv", keep_default_na=False)
    qtype = dict(zip(ts.id, ts.question_type))
    raw = list(read_jsonl(ROOT / "data/raw/raw_responses.jsonl"))
    chat0 = {r["test_id"]: r for r in raw if r["route"].endswith("completions") and
             r["repeat"] == 0 and "#" not in r["test_id"]}
    ctx0 = {r["test_id"]: r for r in raw if r["route"] == "/v1/context"}
    reps: dict[str, list] = {}
    for r in raw:
        if r["route"].endswith("completions") and "#" not in r["test_id"]:
            reps.setdefault(r["test_id"], []).append(r)

    rows = []
    for tid, r in chat0.items():
        j = r.get("response_json") or {}
        ctxs = j.get("contexts") or []
        ans = (j.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        cj = (ctx0.get(tid) or {}).get("response_json") or {}
        usage = j.get("usage") or {}
        d = {"id": tid, "question_type": qtype.get(tid), "status": r["status_code"],
             "latency_ms": r["latency_ms"], "n_contexts": len(ctxs),
             "top_score": ctxs[0]["score"] if ctxs else None,
             "mean_score": sum(c["score"] for c in ctxs) / len(ctxs) if ctxs else None,
             "routes_identical": [c["text"] for c in ctxs] == [c["text"] for c in
                                                               cj.get("contexts") or []],
             "n_distinct_sources": len({c["source"] for c in ctxs}),
             "answer_words": len(ans.split()),
             "inline_citation": bool(re.search(r"\.pdf|\[\d+\]|\bpage \d+|\(\w+ et al\.",
                                               ans, re.I)),
             "names_a_source_title": any(c["source"][6:-4].lower()[:25] in ans.lower()
                                         for c in ctxs),
             "refusal": bool(re.search(r"i don'?t know|not (?:mentioned|provided|available|"
                                       r"contain|included)|no information|cannot (?:find|answer)|"
                                       r"does not (?:provide|contain|mention)", ans, re.I)),
             "bare_idk": ans.strip().lower().rstrip(".") in ("i don't know", "i do not know"),
             "prompt_tokens": usage.get("prompt_tokens"),
             "completion_tokens": usage.get("completion_tokens"),
             **chunk_pair_stats(ctxs)}
        arts = [artefacts(c["text"]) for c in ctxs]
        d["chunks_with_hyphen_breaks"] = sum(a["hyphen_breaks"] > 0 for a in arts)
        d["chunks_reference_list_like"] = sum(a["reference_list_like"] for a in arts)
        rr = sorted(reps.get(tid, []), key=lambda x: x["repeat"])
        if len(rr) >= 3:
            texts = [((x["response_json"] or {}).get("choices") or [{}])[0]
                     .get("message", {}).get("content") or "" for x in rr]
            chunks = [[c["text"] for c in (x["response_json"] or {}).get("contexts") or []]
                      for x in rr]
            d["det_same_chunks"] = all(c == chunks[0] for c in chunks)
            d["det_identical_answers"] = all(t == texts[0] for t in texts)
            d["det_answer_similarity"] = min(SequenceMatcher(None, texts[0], t).ratio()
                                             for t in texts[1:])
        rows.append(d)
    df = pd.DataFrame(rows)
    p_in, p_out = NOVA_LITE_PRICE["input_per_1k"], NOVA_LITE_PRICE["output_per_1k"]
    df["cost_usd"] = df.prompt_tokens / 1000 * p_in + df.completion_tokens / 1000 * p_out
    df.to_csv(RESULTS / "system_tests.csv", index=False)

    # threshold feasibility: top score in-domain answerable vs out_of_scope / uncovered
    ans_t = ["single_hop_specific", "multi_hop", "paraphrased_abstract",
             "table_figure_equation", "noisy", "multi_turn"]
    a = df[df.question_type.isin(ans_t)].top_score.dropna()
    o = df[df.question_type.isin(["out_of_scope", "uncovered_in_domain"])].top_score.dropna()
    auc = float(((a.to_numpy()[:, None] > o.to_numpy()[None, :]).mean())) if len(a) and len(o) \
        else float("nan")
    best = max(((t, (a >= t).mean() - (o >= t).mean()) for t in sorted(set(a) | set(o))),
               key=lambda x: x[1], default=(None, None))
    summ = {
        "n_questions": len(df),
        "status_200_rate": (df.status == 200).mean(),
        "routes_identical_rate": df.routes_identical.mean(),
        "questions_with_dup_chunks_rate": df.has_dup.mean(),
        "exact_dup_pairs_total": int(df.exact_dup_pairs.sum()),
        "near_dup_pairs_total": int(df.near_dup_pairs.sum()),
        "chunks_with_hyphen_breaks_rate": df.chunks_with_hyphen_breaks.sum() / df.n_contexts.sum(),
        "chunks_reference_list_like_rate": df.chunks_reference_list_like.sum() / df.n_contexts.sum(),
        "top_score_answerable_median": a.median(), "top_score_unanswerable_median": o.median(),
        "top_score_auc_answerable_vs_unanswerable": auc,
        "best_threshold": best[0], "best_threshold_youden_j": best[1],
        "answer_words_median": df.answer_words.median(),
        "inline_citation_rate": df.inline_citation.mean(),
        "refusal_rate_answerable": df[df.question_type.isin(ans_t)].refusal.mean(),
        "refusal_rate_oos_uncovered": df[df.question_type.isin(
            ["out_of_scope", "uncovered_in_domain"])].refusal.mean(),
        "bare_idk_count": int(df.bare_idk.sum()),
        "prompt_tokens_median": df.prompt_tokens.median(),
        "completion_tokens_median": df.completion_tokens.median(),
        "cost_usd_per_query_mean": df.cost_usd.mean(),
        "cost_usd_per_1000_queries": df.cost_usd.mean() * 1000,
        "determinism_n": int(df.det_same_chunks.notna().sum()) if "det_same_chunks" in df else 0,
        "determinism_same_chunks_rate": df.det_same_chunks.mean() if "det_same_chunks" in df
        else None,
        "determinism_identical_answer_rate": df.det_identical_answers.mean()
        if "det_identical_answers" in df else None,
        "determinism_min_similarity_median": df.det_answer_similarity.median()
        if "det_answer_similarity" in df else None,
        "chat_latency_ms_median": df.latency_ms.median(),
    }
    pd.DataFrame([summ]).T.rename(columns={0: "value"}).to_csv(
        RESULTS / "component_diagnostics.csv")
    log.info("component diagnostics:\n%s", pd.Series(summ).to_string())
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("test", choices=["title-probe", "content-probe", "latency", "analyze"])
    ap.add_argument("--nums", type=str, default=None,
                    help="content-probe: comma-separated pdf_nums (default: title-probe misses)")
    ap.add_argument("--dry-run", action="store_true", help="no network")
    ap.add_argument("--limit", type=int, default=None, help="only the first N items")
    ap.add_argument("--passage", choices=["front", "middle"], default="front",
                    help="content-probe: passage from the abstract/front or the middle page")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    setup_logging(args.verbose)
    offline = args.dry_run or args.test == "analyze"   # analyze makes no requests
    ec = EndpointClient(get_settings(require_env=not offline), dry_run=offline)
    if args.test == "title-probe":
        title_probe(ec, args.limit, args.dry_run)
    elif args.test == "content-probe":
        nums = [int(x) for x in args.nums.split(",")] if args.nums else None
        content_probe(ec, nums, args.dry_run, args.passage)
    elif args.test == "latency":
        latency_test(ec, args.dry_run)
    elif args.test == "analyze":
        analyze()
    ec.close()


if __name__ == "__main__":
    main()
