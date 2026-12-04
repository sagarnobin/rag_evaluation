"""Phase 7: collect all key numbers into results/summary.md (+ figures). No network.

Usage (PowerShell):
    .venv\\Scripts\\python scripts\\p7_analyze.py
"""
from __future__ import annotations

import argparse
import json
import logging
import re

import numpy as np
import pandas as pd

from _bootstrap import ROOT, setup_logging

log = logging.getLogger("p7_analyze")
RES = ROOT / "results"
FIG = RES / "figures"
ANSWERABLE = ["single_hop_specific", "multi_hop", "paraphrased_abstract",
              "table_figure_equation", "noisy", "multi_turn"]
METRICS = ["context_precision", "context_recall", "faithfulness", "answer_relevancy",
           "factual_correctness", "noise_sensitivity"]
IDK = re.compile(r"i don'?t know|not (?:mentioned|provided|available|contain)|no information|"
                 r"does not (?:provide|contain|mention)", re.I)


def md_table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, float) and not np.isnan(v)
                                     else ("" if isinstance(v, float) else str(v))
                                     for v in r) + " |")
    return "\n".join(out)


def figure(bt: pd.DataFrame) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    core = ["context_precision", "context_recall", "faithfulness", "answer_relevancy",
            "factual_correctness"]
    types = [t for t in ANSWERABLE if t in set(bt.question_type)]
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.8 / len(core)
    for k, m in enumerate(core):
        vals = [bt[(bt.metric == m) & (bt.question_type == t)]["mean"].mean() for t in types]
        ax.bar(np.arange(len(types)) + k * w, vals, w, label=m.replace("_", " "))
    ax.set_xticks(np.arange(len(types)) + 0.4 - w / 2)
    ax.set_xticklabels([t.replace("_", "\n") for t in types], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("mean score (GPT-OSS judge)")
    ax.legend(fontsize=7, ncol=3, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = FIG / "metrics_by_type.png"
    fig.savefig(path, dpi=150)
    return str(path.relative_to(ROOT))


def worked_examples(samples: pd.DataFrame, rt: pd.DataFrame, scores: pd.DataFrame,
                    st: pd.DataFrame, ej: pd.DataFrame) -> list[str]:
    rti = rt.set_index("id")
    sc = scores[scores.judge == "judge"].pivot_table(index="id", columns="metric", values="score")
    s = samples.set_index("id")
    picks: list[tuple[str, str, str]] = []

    def add(i, title, cause):
        if i is not None and i not in [p[0] for p in picks]:
            picks.append((i, title, cause))

    # 1 multi-turn failure
    mt = [i for i in s.index if s.loc[i, "question_type"] == "multi_turn" and i in rti.index
          and not rti.loc[i, "doc_hit"]]
    add(mt[0] if mt else None, "Multi-turn follow-up loses the conversation",
        "retrieval (only the last user message is used as the query)")
    # 2 retrieved but refused
    ref = [i for i in s.index if i in rti.index and rti.loc[i, "doc_hit"]
           and IDK.search(s.loc[i, "response"] or "")]
    add(ref[0] if ref else None, "Right paper retrieved, but the system answers 'I don't know'",
        "generation / retrieval depth (chunk retrieved is from the right paper but not the right "
        "passage, or the generator is over-cautious)")
    # 3 coverage failure
    cf = pd.read_csv(ROOT / "data/testset/testset_candidate.csv")
    cfi = cf[cf.coverage_failure].id.tolist()
    add(cfi[0] if cfi else None, "Question about a paper that is not indexed",
        "indexing (document missing from the knowledge base)")
    # 4 duplicate chunks
    dup = st[st.has_dup & st.question_type.isin(ANSWERABLE)].id.tolist()
    add(dup[0] if dup else None, "Duplicate chunks fill the top-5", "indexing (duplicate documents)")
    # 5 an edge failure
    ef = ej[ej.verdict == "fail"].id.tolist()
    add(ef[0] if ef else None, "Edge case handled badly", "generation (no refusal/clarification policy)")

    out = []
    for i, title, cause in picks:
        r = s.loc[i]
        scs = ", ".join(f"{m} {sc.loc[i, m]:.2f}" for m in METRICS
                        if i in sc.index and m in sc and not np.isnan(sc.loc[i, m]))
        ret = "; ".join(f"{c['source'][:45]} p{c['page']} ({c['score']:.2f})" for c in r.contexts)
        out += [f"### {i}: {title}", f"- **Type:** {r.question_type}",
                f"- **Question:** {r.question}"]
        if r.question_type == "multi_turn":
            out.append(f"- **Turn 1:** {json.loads(r.turns_json)[0]['content']}")
        out += [f"- **Reference:** {r.reference or '(none: edge case)'} "
                f"[{r.source_document} p.{r.source_page}]",
                f"- **Retrieved (source, page, score):** {ret}",
                f"- **Answer:** {r.response}",
                f"- **Scores:** {scs or 'n/a'}",
                f"- **Likely cause:** {cause}", ""]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    setup_logging(args.verbose)
    from p5_ragas_eval import load_samples
    samples = load_samples()
    bt = pd.read_csv(RES / "scores_by_type.csv")
    scores = pd.read_csv(RES / "ragas_scores.csv")
    rt = pd.read_csv(RES / "retrieval_metrics.csv")
    st = pd.read_csv(RES / "system_tests.csv")
    cd = pd.read_csv(RES / "component_diagnostics.csv", index_col=0)["value"]
    lat = pd.read_csv(RES / "latency.csv")
    ej = pd.read_csv(RES / "edge_judgements.csv")
    ag = pd.read_csv(RES / "judge_agreement.csv")
    xc = pd.read_csv(RES / "retrieval_crosscheck.csv")
    tp = pd.read_csv(RES / "title_probe.csv")
    ledger_path = ROOT / "data/cache/request_ledger.jsonl"
    if ledger_path.exists():
        ledger = sum(1 for _ in open(ledger_path, encoding="utf-8"))
    else:  # fresh clone: the ledger is local-only; use the recorded final count
        import yaml
        ledger = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))["requests_used_final"]
    fig = figure(bt)

    allrow = bt[bt.question_type == "ALL"][["metric", "n", "n_nan", "mean", "median", "ci95_low",
                                            "ci95_high"]]
    piv = bt[bt.question_type != "ALL"].pivot_table(index="question_type", columns="metric",
                                                    values="mean").reset_index()
    nans = scores.assign(nan=scores.score.isna()).groupby(["judge", "metric"]).nan.sum()
    ans = st[st.question_type.isin(ANSWERABLE)]
    rta = rt.merge(st[["id", "refusal"]], on="id", how="left")
    edge_tab = ej.groupby(["question_type", "judge"]).agg(
        passed=("verdict", lambda v: int((v == "pass").sum())), n=("verdict", "size"),
        unanimous=("unanimous", "mean")).reset_index()
    lat_tab = lat.groupby(["route", "mode"]).latency_ms.agg(
        n="size", median="median", p90=lambda x: x.quantile(.9), p95=lambda x: x.quantile(.95),
        iqr=lambda x: x.quantile(.75) - x.quantile(.25)).reset_index()
    cov = pd.read_csv(ROOT / "data/testset/testset_candidate.csv")
    cf_ids = cov[cov.coverage_failure].id.tolist()
    sc_cf = scores[(scores.judge == "judge") & scores.id.isin(cf_ids)].groupby("metric").score.mean()
    sc_ok = scores[(scores.judge == "judge") & ~scores.id.isin(cf_ids)].groupby("metric").score.mean()

    L = ["# Results summary (generated by scripts/p7_analyze.py)", "",
         f"Endpoint requests used (ledger): **{ledger}** / 950 hard stop.", "",
         "## 1. Ragas metrics (GPT-OSS judge, answerable questions)", "",
         md_table(allrow), "", "Mean by question type:", "", md_table(piv), "",
         f"Figure: `{fig}`", "",
         "Parse failures (NaN) per judge/metric: " + ", ".join(
             f"{j}/{m}: {int(v)}" for (j, m), v in nans.items() if v), "",
         "Split by whether the answer is a refusal (\"I don't know\" / not in context), "
         "mean score:", "",
         md_table(scores[scores.judge == "judge"].merge(st[["id", "refusal"]], on="id")
                  .pivot_table(index="metric", columns="refusal", values="score",
                               aggfunc="mean").rename(columns={False: "answered",
                                                               True: "refused"})
                  .reset_index()), "",
         f"Answerable questions refused: {int(ans.refusal.sum())} of {len(ans)}.", "",
         "Coverage-failure questions (papers not indexed) vs the rest, mean score:", "",
         md_table(pd.DataFrame({"metric": sc_ok.index, "indexed_papers": sc_ok.values,
                                "not_indexed_papers": [sc_cf.get(m, np.nan) for m in sc_ok.index]})),
         "",
         "## 2. Retrieval (no judge)", "",
         f"- Document hit@5 {rt.doc_hit.mean():.2f}, hit@1 {rt.doc_hit_at_1.mean():.2f}, "
         f"MRR {rt.mrr.mean():.2f}, doc precision@5 {rt.doc_precision.mean():.2f}, "
         f"page hit@5 {rt.page_hit.mean():.2f}, all reference docs found (multi-hop) "
         f"{rt[rt.question_type == 'multi_hop'].all_ref_docs_found.mean():.2f} (n={len(rt)}).",
         "- By type (doc hit@5): " + ", ".join(f"{t} {g.doc_hit.mean():.2f} (n={len(g)})"
                                              for t, g in rt.groupby("question_type")),
         f"- Refusals among answerable questions whose reference paper WAS retrieved: "
         f"{rta[rta.doc_hit].refusal.mean():.2f} (n={int(rta.doc_hit.sum())}); "
         f"when not retrieved: {rta[~rta.doc_hit].refusal.mean():.2f} "
         f"(n={int((~rta.doc_hit).sum())}).",
         f"- Title probe: hit@1 {tp.hit_at_1.mean():.3f}, hit@5 {tp.hit_at_5.mean():.3f} "
         f"(n={len(tp)} titles); 5 papers not retrievable at all (072, 082, 106, 114, 122); "
         "012 indexed with wrong content.", "",
         "LLM-judged context metrics vs document hit (Spearman):", "", md_table(xc), "",
         "## 3. Edge cases (GPT-OSS DiscreteMetric, majority of 3)", "", md_table(edge_tab), "",
         "## 4. System tests", "",
         "Component diagnostics:", "",
         md_table(cd.reset_index().rename(columns={"index": "diagnostic"}), "{:.3f}"), "",
         "Latency (ms), 10 questions per cell:", "", md_table(lat_tab, "{:.0f}"), "",
         f"Answer length median {ans.answer_words.median():.0f} words; inline citations "
         f"{st.inline_citation.mean():.2f}; bare \"I don't know\" answers {int(st.bare_idk.sum())}"
         f" of {len(st)}.", "",
         "Cost: Nova Lite US list price $0.06 / 1M input and $0.24 / 1M output tokens "
         "(eu-north-1 price not verified).", "",
         "## 5. Judge validation", "", md_table(ag), "",
         "## 6. Worked examples", ""] + worked_examples(samples, rt, scores, st, ej)
    (RES / "summary.md").write_text("\n".join(L), encoding="utf-8")
    log.info("wrote results/summary.md (%d lines)", len(L))


if __name__ == "__main__":
    main()
