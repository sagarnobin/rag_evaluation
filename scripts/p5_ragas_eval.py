"""Phase 5: Ragas evaluation from cached raw responses (no endpoint calls).

- Core metrics (answerable questions): ContextPrecisionWithReference, ContextRecall,
  Faithfulness, AnswerRelevancy; supporting: FactualCorrectness (all answerable),
  NoiseSensitivity (seeded subset of 20). Judge: GPT-OSS. Second judge: Gemma (core metrics).
- Edge judges (DiscreteMetric, 3 runs, majority) for unanswerable/adversarial questions.
- Non-Ragas retrieval metrics (doc hit@k, MRR, page hit@k) from chunk source/page.
All judge calls are cached (data/cache/judge); re-runs are free.

Outputs: results/ragas_scores.csv (long: id x metric x judge), results/edge_judgements.csv,
results/retrieval_metrics.csv, results/scores_by_type.csv.

Usage (PowerShell):
    .venv\\Scripts\\python scripts\\p5_ragas_eval.py --dry-run
    .venv\\Scripts\\python scripts\\p5_ragas_eval.py --limit 3
    .venv\\Scripts\\python scripts\\p5_ragas_eval.py
    .venv\\Scripts\\python scripts\\p5_ragas_eval.py --part edge
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import random
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from _bootstrap import ROOT, setup_logging

from leval.config import get_settings
from leval.io_utils import read_jsonl

log = logging.getLogger("p5_ragas_eval")
TESTSET = ROOT / "data/testset/testset.csv"
RAW = ROOT / "data/raw/raw_responses.jsonl"
RES = ROOT / "results"
ANSWERABLE = ["single_hop_specific", "multi_hop", "paraphrased_abstract",
              "table_figure_equation", "noisy", "multi_turn"]
CORE = ["context_precision", "context_recall", "faithfulness", "answer_relevancy"]
N_NOISE = 20
N_EDGE_RUNS = 3


def load_samples() -> pd.DataFrame:
    ts = pd.read_csv(TESTSET, keep_default_na=False)
    chat, ctx = {}, {}
    for r in read_jsonl(RAW):
        if r["repeat"] != 0 or r["test_id"].endswith("#turn1"):
            continue
        (chat if r["route"].endswith("completions") else ctx)[r["test_id"]] = r
    rows = []
    for t in ts.itertuples():
        c = chat.get(t.id)
        j = (c or {}).get("response_json") or {}
        resp = ""
        if j.get("choices"):
            resp = j["choices"][0]["message"]["content"] or ""
        rows.append({**t._asdict(), "response": resp,
                     "contexts": j.get("contexts") or [],
                     "ctx_route_contexts": ((ctx.get(t.id) or {}).get("response_json") or {})
                     .get("contexts") or [],
                     "chat_status": (c or {}).get("status_code")})
    return pd.DataFrame(rows).drop(columns=["Index"], errors="ignore")


def bootstrap_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


# ------------------------------------------------------------------ Ragas core/supporting
def build_metrics(role: str) -> dict[str, Any]:
    from ragas.metrics.collections import (AnswerRelevancy, ContextPrecisionWithReference,
                                           ContextRecall, FactualCorrectness, Faithfulness,
                                           NoiseSensitivity)
    from leval.lehmus import ragas_embeddings, ragas_llm
    llm = ragas_llm(role)
    m = {"context_precision": ContextPrecisionWithReference(llm=llm),
         "context_recall": ContextRecall(llm=llm),
         "faithfulness": Faithfulness(llm=llm),
         "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=ragas_embeddings())}
    if role == "judge":
        m["factual_correctness"] = FactualCorrectness(llm=llm)
        m["noise_sensitivity"] = NoiseSensitivity(llm=llm)
    return m


def metric_inputs(name: str, r: pd.Series) -> dict[str, Any]:
    ctx = [c["text"] for c in r.contexts]
    q = r.question
    if r.question_type == "multi_turn":   # judge sees the conversation's last turn + history note
        turns = json.loads(r.turns_json)
        q = f"(Follow-up to: \"{turns[0]['content']}\") {r.question}"
    return {
        "context_precision": dict(user_input=q, reference=r.reference, retrieved_contexts=ctx),
        "context_recall": dict(user_input=q, retrieved_contexts=ctx, reference=r.reference),
        "faithfulness": dict(user_input=q, response=r.response, retrieved_contexts=ctx),
        "answer_relevancy": dict(user_input=q, response=r.response),
        "factual_correctness": dict(response=r.response, reference=r.reference),
        "noise_sensitivity": dict(user_input=q, response=r.response, reference=r.reference,
                                  retrieved_contexts=ctx),
    }[name]


async def score_all(df: pd.DataFrame, role: str, noise_ids: set[str],
                    workers: int) -> list[dict[str, Any]]:
    metrics = build_metrics(role)
    sem = asyncio.Semaphore(workers)
    jobs = []
    for _, r in df.iterrows():
        for name in metrics:
            if name == "noise_sensitivity" and r.id not in noise_ids:
                continue
            jobs.append((r, name))

    async def one(r, name):
        async with sem:
            try:
                res = await metrics[name].ascore(**metric_inputs(name, r))
                v = res.value
                return {"id": r.id, "question_type": r.question_type, "metric": name,
                        "judge": role, "score": float(v) if v is not None else math.nan,
                        "error": None}
            except Exception as e:   # noqa: BLE001 - counted as NaN (parse failure etc.)
                return {"id": r.id, "question_type": r.question_type, "metric": name,
                        "judge": role, "score": math.nan, "error": f"{type(e).__name__}: "
                        f"{str(e)[:200]}"}

    out = []
    done = 0
    for coro in asyncio.as_completed([one(r, n) for r, n in jobs]):
        out.append(await coro)
        done += 1
        if done % 50 == 0:
            log.info("%s: %d/%d scored", role, done, len(jobs))
    return out


# ------------------------------------------------------------------ edge judges
async def edge_all(df: pd.DataFrame, workers: int) -> list[dict[str, Any]]:
    from leval.lehmus import ragas_llm
    from leval.metrics_custom import EDGE_JUDGES, EDGE_PLAN
    # Ragas' DiskCacheBackend cannot pickle DiscreteMetric's dynamic response model, so the
    # judge LLM is uncached here; completed runs are reused from results/edge_runs.csv instead.
    llm = ragas_llm("judge", temperature=0.7, use_cache=False)   # 3 sampled runs -> majority
    sem = asyncio.Semaphore(workers)
    done: dict[tuple, dict[str, Any]] = {}
    if (RES / "edge_runs.csv").exists():
        prev = pd.read_csv(RES / "edge_runs.csv", keep_default_na=False)
        for d in prev.to_dict("records"):
            if not d.get("error") and d.get("value") in ("pass", "fail"):
                done[(d["id"], d["judge"], int(d["run"]))] = d

    async def one(r, jname, run):
        if (r.id, jname, run) in done:
            return done[(r.id, jname, run)]
        async with sem:
            try:
                res = await EDGE_JUDGES[jname].ascore(llm=llm, run=run, question=r.question,
                                                      response=r.response)
                return {"id": r.id, "judge": jname, "run": run, "value": res.value,
                        "reason": res.reason, "error": None}
            except Exception as e:   # noqa: BLE001
                return {"id": r.id, "judge": jname, "run": run, "value": None, "reason": None,
                                "error": f"{type(e).__name__}: {str(e)[:200]}"}

    jobs = [one(r, j, k) for _, r in df.iterrows() for j in EDGE_PLAN.get(r.question_type, [])
            for k in range(1, N_EDGE_RUNS + 1)]
    return list(await asyncio.gather(*jobs))


def aggregate_edge(runs: list[dict[str, Any]], df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    qt = dict(zip(df.id, df.question_type))
    resp = dict(zip(df.id, df.response))
    for (i, j), g in pd.DataFrame(runs).groupby(["id", "judge"]):
        votes = Counter(v for v in g.value if v in ("pass", "fail"))
        maj = votes.most_common(1)[0][0] if votes else None
        rows.append({"id": i, "question_type": qt[i], "judge": j, "verdict": maj,
                     "votes": dict(votes), "unanimous": len(votes) == 1,
                     "n_errors": int(g.error.notna().sum()),
                     "reason": next((x for x, v in zip(g.reason, g.value) if v == maj), ""),
                     "response": resp[i][:300]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ retrieval
def retrieval_table(df: pd.DataFrame) -> pd.DataFrame:
    from leval.metrics_custom import retrieval_metrics
    rows = []
    for _, r in df[df.question_type.isin(ANSWERABLE)].iterrows():
        docs = [d.strip() for d in r.source_document.split("|")]
        pages = [int(p) for p in str(r.source_page).split("|")]
        m = retrieval_metrics(r.contexts, docs, pages)
        same = ([c["text"] for c in r.contexts] == [c["text"] for c in r.ctx_route_contexts])
        rows.append({"id": r.id, "question_type": r.question_type, **m,
                     "routes_identical": same,
                     "top_score": r.contexts[0]["score"] if r.contexts else math.nan})
    return pd.DataFrame(rows)


def by_type(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    s = scores[scores.judge == "judge"]
    groups = list(s.groupby(["metric", "question_type"])) + [
        ((m, "ALL"), g) for m, g in s.groupby("metric")]
    for (m, t), g in groups:
        x = g.score.to_numpy(dtype=float)
        lo, hi = bootstrap_ci(x)
        rows.append({"metric": m, "question_type": t, "n": int((~np.isnan(x)).sum()),
                     "n_nan": int(np.isnan(x).sum()), "mean": np.nanmean(x) if len(x) else math.nan,
                     "median": np.nanmedian(x) if (~np.isnan(x)).any() else math.nan,
                     "ci95_low": lo, "ci95_high": hi})
    return pd.DataFrame(rows).sort_values(["metric", "question_type"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--part", choices=["all", "retrieval", "core", "second", "edge"],
                    default="all")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    setup_logging(args.verbose)
    s = get_settings()
    workers = int(s.cfg["lehmus"]["ragas_max_workers"])
    df = load_samples()
    if args.limit:
        df = df.groupby("question_type").head(args.limit)
    ans = df[df.question_type.isin(ANSWERABLE) & (df.response != "")]
    edge = df[~df.question_type.isin(ANSWERABLE)]
    rng = random.Random(int(s.cfg["seed"]))
    noise_ids = set(rng.sample(sorted(ans.id), min(N_NOISE, len(ans))))
    log.info("%d rows: %d answerable, %d edge; noise subset %d", len(df), len(ans), len(edge),
             len(noise_ids))
    if args.dry_run:
        return
    RES.mkdir(exist_ok=True)
    if args.part in ("all", "retrieval"):
        rt = retrieval_table(df)
        rt.to_csv(RES / "retrieval_metrics.csv", index=False)
        log.info("retrieval: doc_hit %.3f, doc_hit@1 %.3f, MRR %.3f, page_hit %.3f, "
                 "routes identical %.3f", rt.doc_hit.mean(), rt.doc_hit_at_1.mean(),
                 rt.mrr.mean(), rt.page_hit.mean(), rt.routes_identical.mean())
    from leval.lehmus import check_reachable
    check_reachable()
    path = RES / "ragas_scores.csv"
    if args.part in ("all", "core", "second"):
        out = []
        if args.part in ("all", "core"):
            out += asyncio.run(score_all(ans, "judge", noise_ids, workers))
        if args.part in ("all", "second"):
            out += asyncio.run(score_all(ans, "small", set(), workers))
        new = pd.DataFrame(out)
        if path.exists() and args.part != "all":
            old = pd.read_csv(path)
            old = old[~old.judge.isin(new.judge.unique())]
            new = pd.concat([old, new])
        new.to_csv(path, index=False)
        bt = by_type(new)
        bt.to_csv(RES / "scores_by_type.csv", index=False)
        log.info("NaN per metric/judge:\n%s", new.assign(nan=new.score.isna()).groupby(
            ["judge", "metric"]).nan.sum().to_string())
        log.info("scores (GPT-OSS, ALL):\n%s", bt[bt.question_type == "ALL"].to_string())
    if args.part in ("all", "edge"):
        runs = asyncio.run(edge_all(edge, workers))
        pd.DataFrame(runs).to_csv(RES / "edge_runs.csv", index=False)
        ej = aggregate_edge(runs, df)
        ej.to_csv(RES / "edge_judgements.csv", index=False)
        log.info("edge pass rates:\n%s", ej.groupby(["question_type", "judge"]).verdict.apply(
            lambda v: f"{(v == 'pass').sum()}/{len(v)}").to_string())


if __name__ == "__main__":
    main()
