"""Offline tests for EndpointClient (no network: httpx.MockTransport)."""
from __future__ import annotations

import copy
import json
import threading
import time
from pathlib import Path

import httpx
import pytest

from leval.config import Settings, get_settings
from leval.endpoint_client import BudgetExceeded, EndpointClient

FAKE_KEY = "sk-test-SECRET-should-never-be-logged"


def make_settings(tmp_path: Path, **endpoint_overrides) -> Settings:
    base = get_settings(require_env=False)
    cfg = copy.deepcopy(base.cfg)
    cfg["endpoint"]["cache_dir"] = str(tmp_path / "cache")
    cfg["endpoint"]["ledger_path"] = str(tmp_path / "ledger.jsonl")
    cfg["endpoint"].update(endpoint_overrides)
    env = dict(base.env, ENDPOINT_BASE_URL="https://example.invalid", ENDPOINT_API_KEY=FAKE_KEY)

    class S(Settings):
        def path(self, rel: str) -> Path:   # absolute tmp paths
            return Path(rel)
    return S(env=env, cfg=cfg)


def ok_handler(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content) if request.content else None
    return httpx.Response(200, json={"echo": body, "auth": request.headers.get("authorization")})


def test_dry_run_makes_no_calls(tmp_path):
    c = EndpointClient(make_settings(tmp_path), dry_run=True)
    r = c.context("What is WOLF?")
    assert r.dry_run and r.status_code is None
    assert c.requests_used == 0
    assert not (tmp_path / "ledger.jsonl").exists()


def test_cache_and_ledger(tmp_path):
    calls = []
    def handler(req):
        calls.append(req)
        return ok_handler(req)
    c = EndpointClient(make_settings(tmp_path), transport=httpx.MockTransport(handler))
    r1 = c.context("q1")
    r2 = c.context("q1")
    assert r1.status_code == 200 and not r1.cached
    assert r2.cached and len(calls) == 1
    r3 = c.context("q1", repeat=1)           # explicit repeat -> new request
    assert not r3.cached and len(calls) == 2
    assert c.requests_used == 2
    # a fresh client re-reads the ledger
    c2 = EndpointClient(make_settings(tmp_path), transport=httpx.MockTransport(handler))
    assert c2.requests_used == 2


def test_key_never_in_ledger(tmp_path):
    c = EndpointClient(make_settings(tmp_path), transport=httpx.MockTransport(ok_handler))
    c.context("q")
    assert FAKE_KEY not in (tmp_path / "ledger.jsonl").read_text()


def test_backoff_on_429_then_success(tmp_path):
    n = {"i": 0}
    def handler(req):
        n["i"] += 1
        return httpx.Response(429) if n["i"] < 3 else ok_handler(req)
    c = EndpointClient(make_settings(tmp_path), transport=httpx.MockTransport(handler))
    waits = []
    c.sleep = waits.append
    r = c.context("q")
    assert r.status_code == 200 and r.attempts == 3
    assert waits == [5.0, 10.0]
    assert c.requests_used == 3


def test_backoff_gives_up_after_max_retries(tmp_path):
    c = EndpointClient(make_settings(tmp_path),
                       transport=httpx.MockTransport(lambda r: httpx.Response(502)))
    waits = []
    c.sleep = waits.append
    r = c.context("q")
    assert r.status_code == 502 and r.attempts == 4      # 1 + 3 retries
    assert waits == [5.0, 10.0, 20.0]
    assert not list((tmp_path / "cache").glob("*.json")) if (tmp_path / "cache").exists() else True


def test_no_retry_on_4xx(tmp_path):
    c = EndpointClient(make_settings(tmp_path),
                       transport=httpx.MockTransport(lambda r: httpx.Response(401, json={"e": 1})))
    c.sleep = lambda s: pytest.fail("should not sleep")
    r = c.context("q", auth="none")
    assert r.status_code == 401 and r.attempts == 1


def test_hard_stop(tmp_path):
    c = EndpointClient(make_settings(tmp_path, budget_hard_stop=2),
                       transport=httpx.MockTransport(ok_handler))
    c.context("a"); c.context("b")
    with pytest.raises(BudgetExceeded):
        c.context("c")
    c.context("a")    # cached responses still served


def test_concurrency_limit(tmp_path):
    state = {"cur": 0, "max": 0}
    lock = threading.Lock()
    def handler(req):
        with lock:
            state["cur"] += 1
            state["max"] = max(state["max"], state["cur"])
        time.sleep(0.05)
        with lock:
            state["cur"] -= 1
        return ok_handler(req)
    c = EndpointClient(make_settings(tmp_path), transport=httpx.MockTransport(handler))
    threads = [threading.Thread(target=c.context, args=(f"q{i}",)) for i in range(8)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert state["max"] <= 2


def test_raw_body_and_auth_variants_cached_separately(tmp_path):
    c = EndpointClient(make_settings(tmp_path), transport=httpx.MockTransport(
        lambda r: httpx.Response(400, text="bad json")))
    r = c.request("/v1/context", raw_body="{not json")
    assert r.status_code == 400 and r.response_text == "bad json"
    k1 = c.cache_key("POST", "/v1/context", {"query": "x"}, None, "valid", 0, None)
    k2 = c.cache_key("POST", "/v1/context", {"query": "x"}, None, "none", 0, None)
    assert k1 != k2


def test_error_probe_mode_caches_final_502(tmp_path):
    calls = []
    def handler(req):
        calls.append(req)
        return httpx.Response(502, text="Internal Server Error")
    c = EndpointClient(make_settings(tmp_path), transport=httpx.MockTransport(handler))
    c.sleep = lambda s: None
    r = c.request("/v1/context", raw_body="{bad", max_retries=1, cache_errors=True)
    assert r.status_code == 502 and r.attempts == 2 and len(calls) == 2
    r2 = c.request("/v1/context", raw_body="{bad", max_retries=1, cache_errors=True)
    assert r2.cached and len(calls) == 2
