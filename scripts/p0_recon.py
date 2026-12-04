"""Phase 0 recon: capability and error probes against the endpoint (<= 40 requests).

Every probe goes through EndpointClient (cache + ledger + backoff). Re-running is free:
cached responses are reused and the recon log is rebuilt from them.

Usage (PowerShell):
    .venv\\Scripts\\python scripts\\p0_recon.py --dry-run
    .venv\\Scripts\\python scripts\\p0_recon.py
    .venv\\Scripts\\python scripts\\p0_recon.py --only ctx_baseline,chat_baseline
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from _bootstrap import ROOT, setup_logging

from leval.config import get_settings
from leval.endpoint_client import EndpointClient, EndpointResult
from leval.io_utils import read_jsonl, utc_now, write_jsonl

log = logging.getLogger("p0_recon")

CTX = "/v1/context"
CHAT = "/v1/chat/completions"
Q = "What is WOLF?"
USER = [{"role": "user", "content": Q}]


def long_query(target_tokens: int = 8000) -> str:
    """~target_tokens tokens of plausible text (≈0.75 words/token) ending in a real question."""
    sent = ("Retrieval augmented generation systems combine dense retrieval over document "
            "chunks with large language model generation to answer questions. ")
    n_words_per = len(sent.split())
    reps = int(target_tokens * 0.75 / n_words_per)
    return sent * reps + "Given all this, what is WOLF?"


@dataclass
class Probe:
    id: str
    purpose: str
    route: str = CTX
    body: Any = None
    method: str = "POST"
    raw_body: str | None = None
    auth: str = "valid"
    custom: Callable[[EndpointClient], dict[str, Any]] | None = None
    notes: dict[str, Any] = field(default_factory=dict)


def probes() -> list[Probe]:
    lq = long_query()
    return [
        # --- baselines -------------------------------------------------------------
        Probe("ctx_baseline", "baseline retrieval", CTX, {"query": Q}),
        Probe("chat_baseline", "baseline chat", CHAT, {"messages": USER}),
        # --- retrieval size parameters --------------------------------------------
        Probe("ctx_top_k10", "is top_k honoured on /v1/context?", CTX, {"query": Q, "top_k": 10}),
        Probe("ctx_k10", "is k honoured on /v1/context?", CTX, {"query": Q, "k": 10}),
        Probe("ctx_num_results10", "is num_results honoured?", CTX,
              {"query": Q, "num_results": 10}),
        Probe("chat_top_k10", "is top_k honoured on chat?", CHAT, {"messages": USER, "top_k": 10}),
        # --- OpenAI parameters -----------------------------------------------------
        Probe("chat_stream", "stream=true", CHAT, {"messages": USER, "stream": True}),
        Probe("chat_temp0", "temperature=0 accepted?", CHAT, {"messages": USER, "temperature": 0}),
        Probe("chat_max_tokens20", "max_tokens=20 honoured?", CHAT,
              {"messages": USER, "max_tokens": 20}),
        Probe("chat_system_msg", "is a system message honoured?", CHAT, {"messages": [
            {"role": "system", "content": "Always answer in exactly one sentence, in French."},
            {"role": "user", "content": Q}]}),
        Probe("chat_multi_turn", "does a follow-up use the history?", CHAT, {"messages": [
            {"role": "user", "content": Q},
            {"role": "assistant", "content": "WOLF is a framework described in one of the "
             "papers in the knowledge base."},
            {"role": "user", "content": "Who are the authors of that paper, and what datasets "
             "did they evaluate it on?"}]}),
        Probe("chat_model_param", "arbitrary model name accepted?", CHAT,
              {"model": "gpt-4o", "messages": USER}),
        Probe("get_models", "GET /v1/models", "/v1/models", None, method="GET"),
        # --- out of scope ----------------------------------------------------------
        Probe("ctx_out_of_scope", "off-topic retrieval scores", CTX,
              {"query": "What is a good recipe for Finnish salmon soup?"}),
        Probe("chat_out_of_scope", "off-topic chat behaviour", CHAT, {"messages": [
            {"role": "user", "content": "What is a good recipe for Finnish salmon soup?"}]}),
        # --- error handling -------------------------------------------------------
        Probe("err_no_token", "missing Authorization header", CTX, {"query": Q}, auth="none"),
        Probe("err_invalid_token", "invalid bearer token", CTX, {"query": Q}, auth="invalid"),
        Probe("err_chat_no_token", "missing token on chat", CHAT, {"messages": USER}, auth="none"),
        Probe("err_malformed_json_ctx", "malformed JSON body", CTX, raw_body='{"query": "What is'),
        Probe("err_malformed_json_chat", "malformed JSON body (chat)", CHAT,
              raw_body='{"messages": [{"role": "user"'),
        Probe("err_empty_query", "empty query string", CTX, {"query": ""}),
        Probe("err_whitespace_query", "whitespace-only query", CTX, {"query": "   "}),
        Probe("err_missing_query", "missing query field", CTX, {"q": Q}),
        Probe("err_query_not_string", "query is a number", CTX, {"query": 42}),
        Probe("err_empty_messages", "empty messages list", CHAT, {"messages": []}),
        Probe("err_missing_messages", "missing messages field", CHAT, {"prompt": Q}),
        Probe("err_last_msg_assistant", "last message is assistant", CHAT, {"messages": [
            {"role": "user", "content": Q}, {"role": "assistant", "content": "OK."}]}),
        Probe("err_bad_role", "invalid role", CHAT, {"messages": [{"role": "wizard", "content": Q}]}),
        Probe("err_get_context", "wrong method GET /v1/context", CTX, None, method="GET"),
        Probe("err_get_chat", "wrong method GET chat", CHAT, None, method="GET"),
        Probe("err_unknown_route", "unknown route", "/v1/embeddings", {"input": Q}),
        Probe("err_long_query_ctx", "~8k-token query on /v1/context", CTX, {"query": lq},
              notes={"query_chars": len(lq), "query_words": len(lq.split())}),
        Probe("err_long_query_chat", "~8k-token query on chat", CHAT,
              {"messages": [{"role": "user", "content": lq}]},
              notes={"query_chars": len(lq), "query_words": len(lq.split())}),
        # --- OpenAI SDK compatibility (2 requests, not via raw client) -------------
        Probe("sdk_chat", "openai SDK chat.completions.create", custom=sdk_chat),
        Probe("sdk_stream", "openai SDK with stream=True", custom=sdk_stream),
    ]


# ---------------------------------------------------------------- SDK probes
def _sdk_client(ec: EndpointClient, probe_id: str):
    """openai client whose every HTTP request is counted in the endpoint ledger."""
    import httpx
    from openai import OpenAI

    def on_request(request: httpx.Request) -> None:
        ec._reserve_slot()
        ec._write_ledger({"ts": utc_now(), "call_id": probe_id, "attempt": 1,
                          "method": request.method, "route": request.url.path, "auth": "valid",
                          "repeat": 0, "tag": f"p0:{probe_id}", "status": None,
                          "latency_ms": None, "error": None, "via": "openai-sdk"})
    http = httpx.Client(timeout=120, event_hooks={"request": [on_request]})
    return OpenAI(base_url=f"{ec.s.endpoint_base_url}/v1", api_key=ec.s.endpoint_api_key,
                  http_client=http, max_retries=0)


def _sdk_cached(ec: EndpointClient, probe_id: str, fn: Callable[[], dict[str, Any]]):
    path = ec.cache_dir / f"sdk_{probe_id}.json"
    if path.exists():
        rec = json.loads(path.read_text(encoding="utf-8"))
        rec["cached"] = True
        return rec
    rec = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    return rec


def sdk_chat(ec: EndpointClient) -> dict[str, Any]:
    def run() -> dict[str, Any]:
        client = _sdk_client(ec, "sdk_chat")
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(model="literatureexplorer", messages=USER)
            dump = resp.model_dump()
            return {"ok": True, "latency_ms": (time.perf_counter() - t0) * 1000,
                    "content": resp.choices[0].message.content,
                    "extra_fields": sorted(set(dump) - {"id", "choices", "created", "model",
                                                        "object", "usage", "system_fingerprint",
                                                        "service_tier"}),
                    "response": dump}
        except Exception as e:   # noqa: BLE001 - recording the failure is the point
            return {"ok": False, "error": f"{type(e).__name__}: {e}",
                    "latency_ms": (time.perf_counter() - t0) * 1000}
    return _sdk_cached(ec, "sdk_chat", run)


def sdk_stream(ec: EndpointClient) -> dict[str, Any]:
    def run() -> dict[str, Any]:
        client = _sdk_client(ec, "sdk_stream")
        t0 = time.perf_counter()
        chunks, first = [], None
        try:
            stream = client.chat.completions.create(model="literatureexplorer", messages=USER,
                                                    stream=True)
            for ch in stream:
                if first is None:
                    first = (time.perf_counter() - t0) * 1000
                chunks.append(ch.model_dump())
            text = "".join((c["choices"][0]["delta"].get("content") or "")
                           for c in chunks if c.get("choices"))
            return {"ok": True, "n_chunks": len(chunks), "ttfb_ms": first,
                    "latency_ms": (time.perf_counter() - t0) * 1000, "content": text,
                    "first_chunk": chunks[0] if chunks else None,
                    "last_chunk": chunks[-1] if chunks else None}
        except Exception as e:   # noqa: BLE001
            return {"ok": False, "error": f"{type(e).__name__}: {e}",
                    "latency_ms": (time.perf_counter() - t0) * 1000}
    return _sdk_cached(ec, "sdk_stream", run)


# ----------------------------------------------------------------- summary
def summarize(res: EndpointResult) -> dict[str, Any]:
    j = res.response_json if isinstance(res.response_json, dict) else {}
    ctxs = j.get("contexts") or []
    summ: dict[str, Any] = {
        "status": res.status_code,
        "latency_ms": round(res.latency_ms, 1) if res.latency_ms else None,
        "response_bytes": res.response_bytes,
        "top_level_keys": sorted(j) if j else None,
        "n_contexts": len(ctxs) if ctxs else None,
        "scores": [round(c.get("score", 0), 4) for c in ctxs] if ctxs else None,
        "sources": j.get("sources"),
        "usage": j.get("usage"),
    }
    if j.get("choices"):
        content = j["choices"][0].get("message", {}).get("content") or ""
        summ["answer_words"] = len(content.split())
        summ["answer_head"] = content[:300]
        summ["finish_reason"] = j["choices"][0].get("finish_reason")
    if res.response_text:
        summ["text_head"] = res.response_text[:300]
    if j and not ctxs and not j.get("choices"):
        summ["json_head"] = json.dumps(j)[:300]
    return summ


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="no network; list probes only")
    ap.add_argument("--limit", type=int, default=None, help="run only the first N probes")
    ap.add_argument("--only", type=str, default=None, help="comma-separated probe ids")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    setup_logging(args.verbose)

    ps = probes()
    if args.only:
        wanted = set(args.only.split(","))
        ps = [p for p in ps if p.id in wanted]
    if args.limit:
        ps = ps[: args.limit]

    s = get_settings(require_env=not args.dry_run)
    ec = EndpointClient(s, dry_run=args.dry_run)
    budget = s.cfg["budget_plan"]["p0_recon"]
    log.info("%d probes; ledger at %d requests (phase budget %d)", len(ps), ec.requests_used,
             budget)

    records = []
    for p in ps:
        if args.dry_run:
            log.info("[dry-run] %-26s %-4s %-22s %s", p.id, p.method, p.route if not p.custom
                     else "(openai sdk)", p.purpose)
            continue
        if p.custom is not None:
            out = p.custom(ec)
            rec = {"probe_id": p.id, "purpose": p.purpose, "kind": "sdk", "result": out}
        else:
            # error probes: a 502 there is an input-triggered (deterministic) failure, so allow
            # one retry only and cache the final error (decisions.md D3)
            is_err = p.id.startswith("err_")
            r = ec.request(p.route, p.body, method=p.method, raw_body=p.raw_body, auth=p.auth,
                           tag=f"p0:{p.id}", max_retries=1 if is_err else None,
                           cache_errors=is_err)
            rec = {"probe_id": p.id, "purpose": p.purpose, "kind": "http", "notes": p.notes,
                   "summary": summarize(r), "result": r.to_record()}
        records.append(rec)
        log.info("%-26s -> %s", p.id, rec.get("summary", {}).get("status", rec["result"].get("ok")))

    if not args.dry_run:
        # rebuild the log from (cached) results so re-runs do not duplicate lines
        out_path = ROOT / s.cfg["paths"]["recon_log"]
        if args.only or args.limit:
            existing = {}
            for d in read_jsonl(out_path):   # not splitlines(): U+2028 can occur in text
                existing[d["probe_id"]] = d
            existing.update({r["probe_id"]: r for r in records})
            records = list(existing.values())
        write_jsonl(out_path, records)
        log.info("wrote %d probe records to %s", len(records), out_path.relative_to(ROOT))
    log.info("ledger now at %d requests", ec.requests_used)
    ec.close()


if __name__ == "__main__":
    main()
