"""Phase 3: collect endpoint responses for the frozen test set.

For every question: one chat call (its `contexts` are what the generator saw) and one
/v1/context call (route-consistency check). Multi-turn rows: turn 1 is sent first; its real
answer becomes the assistant message, then the full history is sent. Determinism subset:
10 questions x 2 extra chat calls (repeat=1,2). Everything goes to data/raw/raw_responses.jsonl
(rebuilt from the cache on re-runs: no repeated requests).

Usage (PowerShell):
    .venv\\Scripts\\python scripts\\p3_collect.py --dry-run
    .venv\\Scripts\\python scripts\\p3_collect.py --limit 3
    .venv\\Scripts\\python scripts\\p3_collect.py
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pandas as pd

from _bootstrap import ROOT, setup_logging

from leval.config import get_settings
from leval.endpoint_client import EndpointClient, EndpointResult
from leval.io_utils import write_jsonl

log = logging.getLogger("p3_collect")
TESTSET = ROOT / "data/testset/testset.csv"
RAW = ROOT / "data/raw/raw_responses.jsonl"
N_DETERMINISM = 10


def record(test_id: str, r: EndpointResult) -> dict[str, Any]:
    return {"call_id": r.call_id, "test_id": test_id, "route": r.route, "repeat": r.repeat,
            "request_body": r.request_body, "status_code": r.status_code,
            "response_json": r.response_json, "latency_ms": r.latency_ms,
            "timestamp_utc": r.timestamp_utc, "error": r.error}


def answer_of(r: EndpointResult) -> str:
    try:
        return r.response_json["choices"][0]["message"]["content"] or ""
    except (TypeError, KeyError, IndexError):
        return ""


def calls_for(row: pd.Series, ec: EndpointClient) -> list[dict[str, Any]]:
    out = []
    tid = row.id
    if row.question_type == "multi_turn":
        turns = json.loads(row.turns_json)
        t1 = [turns[0]]
        r1 = ec.chat(t1, tag=f"p3:{tid}:turn1")
        out.append(record(f"{tid}#turn1", r1))
        hist = [turns[0], {"role": "assistant", "content": answer_of(r1)}, turns[2]]
        r = ec.chat(hist, tag=f"p3:{tid}")
    else:
        r = ec.chat([{"role": "user", "content": row.question}], tag=f"p3:{tid}")
    out.append(record(tid, r))
    rc = ec.context(row.question, tag=f"p3:{tid}:ctx")
    out.append(record(tid, rc))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    setup_logging(args.verbose)
    s = get_settings(require_env=not args.dry_run)
    ts = pd.read_csv(TESTSET, keep_default_na=False)
    if args.limit:
        ts = ts.head(args.limit)
    rng = random.Random(int(s.cfg["seed"]))
    answerable = ts[ts.question_type.isin(["single_hop_specific", "multi_hop",
                                           "paraphrased_abstract", "table_figure_equation"])]
    det_ids = sorted(rng.sample(list(answerable.id), min(N_DETERMINISM, len(answerable))))
    n_req = len(ts) * 2 + (ts.question_type == "multi_turn").sum() + 2 * len(det_ids)
    ec = EndpointClient(s, dry_run=args.dry_run)
    log.info("%d questions, determinism subset %s; up to %d requests (ledger %d)", len(ts),
             det_ids, n_req, ec.requests_used)
    if args.dry_run:
        return
    with ThreadPoolExecutor(max_workers=2) as pool:
        recs = [r for rs in pool.map(lambda row: calls_for(row, ec),
                                     [r for _, r in ts.iterrows()]) for r in rs]
        q = dict(zip(ts.id, ts.question))
        det = list(pool.map(
            lambda a: record(a[0], ec.chat([{"role": "user", "content": q[a[0]]}],
                                           repeat=a[1], tag=f"p3:{a[0]}:rep{a[1]}")),
            [(i, k) for i in det_ids for k in (1, 2)]))
    write_jsonl(RAW, recs + det)
    bad = [r for r in recs + det if r["status_code"] != 200]
    log.info("wrote %d records; non-200: %d; ledger now %d", len(recs) + len(det), len(bad),
             ec.requests_used)


if __name__ == "__main__":
    main()
