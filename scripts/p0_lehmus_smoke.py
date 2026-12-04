"""Phase 0 Lehmus smoke test (no endpoint calls).

Checks: reachability; one Ragas Faithfulness score with GPT-OSS and with Gemma on the cached
"What is WOLF?" chat response; one Response Relevancy score (needs embeddings); raw embedding
calls (dimension, behaviour on >512-token input); logprobs support of both chat models.
Writes data/raw/lehmus_smoke.json.

Usage (PowerShell):
    .venv\\Scripts\\python scripts\\p0_lehmus_smoke.py
    .venv\\Scripts\\python scripts\\p0_lehmus_smoke.py --dry-run
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from typing import Any

from _bootstrap import ROOT, setup_logging

from leval.config import get_settings
from leval.lehmus import (check_reachable, embed_safe, model_id, ragas_embeddings, ragas_llm,
                          sync_client)

log = logging.getLogger("p0_lehmus_smoke")
OUT = ROOT / "data/raw/lehmus_smoke.json"


def load_wolf_sample() -> dict[str, Any]:
    for line in open(ROOT / "data/raw/recon.jsonl", encoding="utf-8"):
        d = json.loads(line)
        if d["probe_id"] == "chat_baseline":
            j = d["result"]["response_json"]
            return {"user_input": "What is WOLF?",
                    "response": j["choices"][0]["message"]["content"],
                    "retrieved_contexts": [c["text"] for c in j["contexts"]]}
    raise RuntimeError("run scripts/p0_recon.py first (needs chat_baseline)")


async def faithfulness(role: str, sample: dict[str, Any]) -> dict[str, Any]:
    from ragas.metrics.collections import Faithfulness
    m = Faithfulness(llm=ragas_llm(role))
    t0 = time.perf_counter()
    try:
        r = await m.ascore(**sample)
        return {"model_role": role, "score": r.value, "reason": getattr(r, "reason", None),
                "seconds": round(time.perf_counter() - t0, 1)}
    except Exception as e:   # noqa: BLE001 - record failures
        return {"model_role": role, "error": f"{type(e).__name__}: {str(e)[:500]}",
                "seconds": round(time.perf_counter() - t0, 1)}


async def relevancy(sample: dict[str, Any]) -> dict[str, Any]:
    from ragas.metrics.collections import AnswerRelevancy
    m = AnswerRelevancy(llm=ragas_llm("judge"), embeddings=ragas_embeddings())
    t0 = time.perf_counter()
    try:
        r = await m.ascore(user_input=sample["user_input"], response=sample["response"])
        return {"score": r.value, "seconds": round(time.perf_counter() - t0, 1)}
    except Exception as e:   # noqa: BLE001
        return {"error": f"{type(e).__name__}: {str(e)[:500]}"}


def embedding_checks(sample: dict[str, Any]) -> dict[str, Any]:
    s = get_settings()
    c = sync_client(s)
    out: dict[str, Any] = {}
    r = c.embeddings.create(model=s.embed_model, input="Bananas are yellow.")
    out["dim"] = len(r.data[0].embedding)
    out["usage_short"] = r.usage.model_dump() if r.usage else None
    long_text = " ".join(sample["retrieved_contexts"])       # ~1000 words, >512 tokens
    out["long_words"] = len(long_text.split())
    try:
        r2 = c.embeddings.create(model=s.embed_model, input=long_text)
        out["long_input"] = {"ok": True, "usage": r2.usage.model_dump() if r2.usage else None}
    except Exception as e:   # noqa: BLE001
        out["long_input"] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
    vec = embed_safe(c, s.embed_model, long_text)
    out["embed_safe_long_input"] = {"ok": True, "dim": len(vec)}
    return out


def logprobs_check(role: str) -> dict[str, Any]:
    s = get_settings()
    c = sync_client(s)
    try:
        r = c.chat.completions.create(
            model=model_id(role, s), max_tokens=2048 if role == "judge" else 16, temperature=0,
            logprobs=True, top_logprobs=5,
            messages=[{"role": "user", "content": "Answer with exactly one word, pass or fail: "
                       "is 2+2=4?"}])
        ch = r.choices[0]
        lp = ch.logprobs
        return {"model_role": role, "content": ch.message.content,
                "logprobs_returned": bool(lp and lp.content),
                "first_token_top": ([(x.token, round(x.logprob, 3)) for x in
                                     lp.content[0].top_logprobs] if lp and lp.content else None),
                "usage": r.usage.model_dump() if r.usage else None}
    except Exception as e:   # noqa: BLE001
        return {"model_role": role, "error": f"{type(e).__name__}: {str(e)[:300]}"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="only check inputs, no Lehmus calls")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    setup_logging(args.verbose)
    sample = load_wolf_sample()
    if args.dry_run:
        log.info("sample ok: %d contexts, answer %d words", len(sample["retrieved_contexts"]),
                 len(sample["response"].split()))
        return
    check_reachable()
    res: dict[str, Any] = {}
    res["embeddings"] = embedding_checks(sample)
    log.info("embeddings: %s", res["embeddings"])
    res["logprobs"] = [logprobs_check("small"), logprobs_check("judge")]
    log.info("logprobs: %s", res["logprobs"])
    res["faithfulness"] = [asyncio.run(faithfulness("judge", sample)),
                           asyncio.run(faithfulness("small", sample))]
    log.info("faithfulness: %s", res["faithfulness"])
    res["answer_relevancy"] = asyncio.run(relevancy(sample))
    log.info("answer_relevancy: %s", res["answer_relevancy"])
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("wrote %s", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
