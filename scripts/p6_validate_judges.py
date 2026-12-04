"""Phase 6: judge and metric validation (no endpoint calls, no new judge calls).

- Inter-judge agreement GPT-OSS vs Gemma per core metric: Spearman rho, mean abs. difference.
- Edge-judge stability: unanimity of the 3 sampled GPT-OSS runs.
- Cross-check of LLM-judged Context Precision/Recall against document hit@k / MRR.
- Audit sheet: 15 samples with the highest judge disagreement or surprising score combinations.

Outputs: results/judge_agreement.csv, results/audit_sheet.md

Usage (PowerShell):
    .venv\\Scripts\\python scripts\\p6_validate_judges.py
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from _bootstrap import ROOT, setup_logging

log = logging.getLogger("p6_validate_judges")
RES = ROOT / "results"
CORE = ["context_precision", "context_recall", "faithfulness", "answer_relevancy"]


def agreement(scores: pd.DataFrame) -> pd.DataFrame:
    wide = scores.pivot_table(index=["id", "metric"], columns="judge", values="score").reset_index()
    rows = []
    for m in CORE:
        w = wide[wide.metric == m].dropna(subset=["judge", "small"])
        if len(w) < 3:
            continue
        rho, p = spearmanr(w.judge, w.small)
        rows.append({"metric": m, "n_pairs": len(w), "spearman_rho": round(rho, 3),
                     "p_value": round(p, 4),
                     "mean_abs_diff": round((w.judge - w.small).abs().mean(), 3),
                     "mean_gpt_oss": round(w.judge.mean(), 3), "mean_gemma": round(w.small.mean(), 3)})
    return pd.DataFrame(rows)


def retrieval_crosscheck(scores: pd.DataFrame, rt: pd.DataFrame) -> pd.DataFrame:
    s = scores[(scores.judge == "judge") & scores.metric.isin(["context_precision",
                                                               "context_recall"])]
    w = s.pivot_table(index="id", columns="metric", values="score").join(rt.set_index("id"))
    rows = []
    for m in ("context_precision", "context_recall"):
        for r in ("doc_hit", "mrr", "page_hit"):
            d = w[[m, r]].dropna().astype(float)
            rho, p = spearmanr(d[m], d[r])
            rows.append({"metric": m, "vs": r, "n": len(d), "spearman_rho": round(rho, 3),
                         "p_value": round(p, 4),
                         "mean_metric_when_hit": round(d[d[r] > 0][m].mean(), 3),
                         "mean_metric_when_miss": round(d[d[r] == 0][m].mean(), 3)})
    return pd.DataFrame(rows)


def audit_sheet(scores: pd.DataFrame, rt: pd.DataFrame, n: int = 15) -> str:
    from p5_ragas_eval import load_samples
    df = load_samples().set_index("id")
    wide = scores.pivot_table(index="id", columns=["metric", "judge"], values="score")
    cand = []
    for m in CORE:
        if (m, "judge") in wide and (m, "small") in wide:
            d = (wide[(m, "judge")] - wide[(m, "small")]).abs().dropna()
            cand += [(v, i, f"judge disagreement on {m}: GPT-OSS {wide.loc[i, (m, 'judge')]:.2f} "
                      f"vs Gemma {wide.loc[i, (m, 'small')]:.2f}") for i, v in d.items()]
    rti = rt.set_index("id")
    for i in wide.index:
        cr = wide.loc[i].get(("context_recall", "judge"))
        if i in rti.index and rti.loc[i, "doc_hit"] and cr == 0:
            cand.append((0.9, i, "surprising: reference paper retrieved but context recall = 0"))
        if i in rti.index and not rti.loc[i, "doc_hit"] and cr is not None and cr >= 0.99:
            cand.append((0.9, i, "surprising: reference paper NOT retrieved but context recall = 1"))
    cand.sort(key=lambda x: -x[0])
    seen, lines = set(), ["# Audit sheet (Phase 6)",
                          "", "Samples with the largest judge disagreement or surprising score "
                          "combinations. Read each and fill in **Verdict**.", ""]
    for v, i, why in cand:
        if i in seen or len(seen) >= n:
            continue
        seen.add(i)
        r = df.loc[i]
        sc = {m: (wide.loc[i].get((m, "judge")), wide.loc[i].get((m, "small"))) for m in CORE}
        top = r.contexts[0] if r.contexts else {}
        lines += [f"## {i} ({r.question_type})", f"*Why selected:* {why}", "",
                  f"**Question:** {r.question}", "", f"**Reference:** {r.reference}", "",
                  f"**Answer:** {r.response}", "",
                  f"**Source:** {r.source_document} p.{r.source_page}; retrieved: "
                  + "; ".join(f"{c['source'][:40]} p{c['page']}" for c in r.contexts), "",
                  f"**Top chunk:** {top.get('text', '')[:400]}...", "",
                  "**Scores (GPT-OSS / Gemma):** " + ", ".join(
                      f"{m}: {a if a is None or np.isnan(a) else round(a, 2)} / "
                      f"{b if b is None or np.isnan(b) else round(b, 2)}"
                      for m, (a, b) in sc.items()), "", "**Verdict:** _to fill_", "", "---", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    setup_logging(args.verbose)
    scores = pd.read_csv(RES / "ragas_scores.csv")
    rt = pd.read_csv(RES / "retrieval_metrics.csv")
    ag = agreement(scores)
    xc = retrieval_crosscheck(scores, rt)
    er = pd.read_csv(RES / "edge_judgements.csv")
    stab = pd.DataFrame([{"metric": "edge_judges_unanimous_3_of_3",
                          "n_pairs": len(er), "spearman_rho": np.nan, "p_value": np.nan,
                          "mean_abs_diff": np.nan, "mean_gpt_oss": round(er.unanimous.mean(), 3),
                          "mean_gemma": np.nan}])
    out = pd.concat([ag, stab])
    out.to_csv(RES / "judge_agreement.csv", index=False)
    xc.to_csv(RES / "retrieval_crosscheck.csv", index=False)
    (RES / "audit_sheet.md").write_text(audit_sheet(scores, rt), encoding="utf-8")
    log.info("agreement:\n%s", out.to_string())
    log.info("retrieval cross-check:\n%s", xc.to_string())


if __name__ == "__main__":
    main()
