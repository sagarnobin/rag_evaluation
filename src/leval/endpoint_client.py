"""Client for the LiteratureExplorer endpoint (system under test).

Guarantees:
- at most ``max_concurrency`` (=2) requests in flight, process-wide;
- every response is cached on disk, keyed by method + route + body + auth variant + repeat;
- every real HTTP attempt is appended to a persistent ledger; a hard stop is enforced at
  ``budget_hard_stop`` (=950) attempts;
- HTTP 429/502 (and transport errors) are retried with exponential backoff (5 s, 10 s, 20 s),
  at most ``max_retries`` times;
- latency (total and time-to-first-byte) is measured per attempt;
- the API key is never written to logs, cache or ledger.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx

from .config import Settings, get_settings
from .io_utils import append_jsonl, canonical_json, sha256, utc_now

log = logging.getLogger(__name__)

AuthMode = Literal["valid", "none", "invalid"]
RETRY_STATUSES = {429, 502}


class BudgetExceeded(RuntimeError):
    """Raised when the persistent request ledger reaches the hard stop."""


@dataclass
class EndpointResult:
    call_id: str
    method: str
    route: str
    request_body: Any            # parsed JSON body, or raw string for malformed-body tests
    auth: str
    repeat: int
    status_code: int | None
    response_json: Any | None
    response_text: str | None    # kept only when the body is not JSON (e.g. SSE stream, HTML error)
    response_headers: dict[str, str]
    latency_ms: float | None
    ttfb_ms: float | None
    attempts: int
    timestamp_utc: str
    error: str | None = None
    cached: bool = False
    dry_run: bool = False
    tag: str = ""
    response_bytes: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return asdict(self)


# headers worth keeping (no auth echo); everything else is dropped
_KEEP_HEADERS = {
    "content-type", "content-length", "x-amzn-requestid", "x-amzn-trace-id",
    "x-amzn-errortype", "retry-after", "date", "x-ratelimit-remaining", "x-ratelimit-limit",
}


class EndpointClient:
    def __init__(self, settings: Settings | None = None, *, dry_run: bool = False,
                 transport: httpx.BaseTransport | None = None) -> None:
        self.s = settings or get_settings(require_env=not dry_run)
        ec = self.s.cfg["endpoint"]
        self.dry_run = dry_run
        self.max_retries: int = int(ec["max_retries"])
        self.backoff_initial: float = float(ec["backoff_initial_s"])
        self.hard_stop: int = int(ec["budget_hard_stop"])
        self.cache_dir: Path = self.s.path(ec["cache_dir"])
        self.ledger_path: Path = self.s.path(ec["ledger_path"])
        self._sem = threading.BoundedSemaphore(int(ec["max_concurrency"]))
        self._ledger_lock = threading.Lock()
        self._ledger_count = self._count_ledger()
        self._http = None if dry_run else httpx.Client(
            timeout=float(ec["timeout_s"]), transport=transport)
        self.sleep = time.sleep   # injectable for tests

    # ------------------------------------------------------------------ ledger
    def _count_ledger(self) -> int:
        if not self.ledger_path.exists():
            return 0
        with open(self.ledger_path, encoding="utf-8") as fh:
            return sum(1 for line in fh if line.strip())

    @property
    def requests_used(self) -> int:
        return self._ledger_count

    def _reserve_slot(self) -> None:
        with self._ledger_lock:
            if self._ledger_count >= self.hard_stop:
                raise BudgetExceeded(
                    f"Request ledger at {self._ledger_count} >= hard stop {self.hard_stop}")
            self._ledger_count += 1

    def _write_ledger(self, entry: dict[str, Any]) -> None:
        append_jsonl(self.ledger_path, entry)

    # ------------------------------------------------------------------- cache
    @staticmethod
    def cache_key(method: str, route: str, body: Any, raw_body: str | None,
                  auth: str, repeat: int, extra_headers: dict[str, str] | None) -> str:
        body_repr = raw_body if raw_body is not None else canonical_json(body)
        hdr = canonical_json(extra_headers or {})
        return sha256(f"{method.upper()}|{route}|{body_repr}|{auth}|{repeat}|{hdr}")

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def _cache_get(self, key: str) -> dict[str, Any] | None:
        p = self._cache_path(key)
        if p.exists():
            with open(p, encoding="utf-8") as fh:
                return json.load(fh)
        return None

    def _cache_put(self, key: str, rec: dict[str, Any]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = self._cache_path(key).with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, ensure_ascii=False)
        tmp.replace(self._cache_path(key))

    # ----------------------------------------------------------------- request
    def _headers(self, auth: AuthMode, raw_body: str | None,
                 extra: dict[str, str] | None) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if auth == "valid":
            h["Authorization"] = f"Bearer {self.s.endpoint_api_key}"
        elif auth == "invalid":
            h["Authorization"] = "Bearer invalid-token-for-testing"
        if extra:
            h.update(extra)
        return h

    def request(
        self,
        route: str,
        body: Any = None,
        *,
        method: str = "POST",
        raw_body: str | None = None,
        auth: AuthMode = "valid",
        repeat: int = 0,
        tag: str = "",
        extra_headers: dict[str, str] | None = None,
        use_cache: bool = True,
        max_retries: int | None = None,
        cache_errors: bool = False,
    ) -> EndpointResult:
        """Send one request (or return it from cache).

        ``body`` is JSON-encoded; ``raw_body`` (a string) is sent verbatim instead, for
        malformed-JSON tests. ``repeat`` distinguishes deliberate repeats of the same request.
        """
        method = method.upper()
        key = self.cache_key(method, route, body, raw_body, auth, repeat, extra_headers)
        if use_cache and not self.dry_run:
            hit = self._cache_get(key)
            if hit is not None:
                hit["cached"] = True
                if tag:
                    hit["tag"] = tag
                return EndpointResult(**hit)

        call_id = uuid.uuid4().hex[:12]
        req_body_repr = raw_body if raw_body is not None else body
        if self.dry_run:
            return EndpointResult(
                call_id=call_id, method=method, route=route, request_body=req_body_repr,
                auth=auth, repeat=repeat, status_code=None, response_json=None,
                response_text=None, response_headers={}, latency_ms=None, ttfb_ms=None,
                attempts=0, timestamp_utc=utc_now(), dry_run=True, tag=tag)

        content: bytes | None
        if raw_body is not None:
            content = raw_body.encode("utf-8")
        elif body is None:
            content = None
        else:
            content = json.dumps(body, ensure_ascii=False).encode("utf-8")
        url = f"{self.s.endpoint_base_url}{route}"
        headers = self._headers(auth, raw_body, extra_headers)

        # max_retries overrides the configured count (0/1 for error probes whose 502 is
        # deterministic); cache_errors also caches a final 429/502 so it is not re-requested.
        retries = self.max_retries if max_retries is None else max_retries
        attempts = 0
        result: EndpointResult | None = None
        while True:
            self._reserve_slot()
            attempts += 1
            result = self._send_once(method, url, route, content, headers, call_id,
                                     req_body_repr, auth, repeat, tag, attempts)
            retryable = (result.status_code in RETRY_STATUSES) or (
                result.status_code is None and result.error is not None)
            if not retryable or attempts > retries:
                break
            wait = self.backoff_initial * (2 ** (attempts - 1))
            log.warning("%s %s -> %s; backing off %.0fs (attempt %d)", method, route,
                        result.status_code or result.error, wait, attempts)
            self.sleep(wait)

        assert result is not None
        # cache only responses that came back (any status, incl. 4xx for error tests);
        # do not cache transport failures or exhausted 429/502 so they can be retried later.
        if result.status_code is not None and (
                cache_errors or result.status_code not in RETRY_STATUSES):
            self._cache_put(key, result.to_record())
        return result

    def _send_once(self, method: str, url: str, route: str, content: bytes | None,
                   headers: dict[str, str], call_id: str, req_body_repr: Any, auth: str,
                   repeat: int, tag: str, attempt: int) -> EndpointResult:
        assert self._http is not None
        ts = utc_now()
        status: int | None = None
        text: str | None = None
        rjson: Any = None
        rheaders: dict[str, str] = {}
        err: str | None = None
        ttfb_ms = latency_ms = None
        nbytes = None
        with self._sem:
            t0 = time.perf_counter()
            try:
                req = self._http.build_request(method, url, content=content, headers=headers)
                resp = self._http.send(req, stream=True)
                try:
                    ttfb_ms = (time.perf_counter() - t0) * 1000
                    raw = resp.read()
                finally:
                    resp.close()
                latency_ms = (time.perf_counter() - t0) * 1000
                status = resp.status_code
                nbytes = len(raw)
                rheaders = {k.lower(): v for k, v in resp.headers.items()
                            if k.lower() in _KEEP_HEADERS}
                decoded = raw.decode("utf-8", errors="replace")
                try:
                    rjson = json.loads(decoded) if decoded.strip() else None
                    if rjson is None:
                        text = decoded
                except json.JSONDecodeError:
                    text = decoded
            except httpx.HTTPError as e:   # timeouts, connection errors
                latency_ms = (time.perf_counter() - t0) * 1000
                err = f"{type(e).__name__}: {e}"
        self._write_ledger({
            "ts": ts, "call_id": call_id, "attempt": attempt, "method": method,
            "route": route, "auth": auth, "repeat": repeat, "tag": tag,
            "status": status, "latency_ms": round(latency_ms or 0, 1), "error": err,
        })
        log.info("%s %s [%s] -> %s in %.0f ms", method, route, tag or "-", status or err,
                 latency_ms or 0)
        return EndpointResult(
            call_id=call_id, method=method, route=route, request_body=req_body_repr, auth=auth,
            repeat=repeat, status_code=status, response_json=rjson, response_text=text,
            response_headers=rheaders, latency_ms=latency_ms, ttfb_ms=ttfb_ms, attempts=attempt,
            timestamp_utc=ts, error=err, tag=tag, response_bytes=nbytes)

    # ------------------------------------------------------------- shortcuts
    def context(self, query: str, **kw: Any) -> EndpointResult:
        return self.request("/v1/context", {"query": query}, **kw)

    def chat(self, messages: list[dict[str, str]], **params: Any) -> EndpointResult:
        kw = {k: params.pop(k) for k in ("repeat", "tag", "use_cache", "auth", "max_retries",
                                         "cache_errors") if k in params}
        return self.request("/v1/chat/completions", {"messages": messages, **params}, **kw)

    def close(self) -> None:
        if self._http is not None:
            self._http.close()
