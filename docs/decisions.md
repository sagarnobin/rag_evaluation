# Decisions and deviations from the evaluation plan

**D1 (P0) — env file name.** The provided secrets file was named `.evn`. Copied it to `.env` and left the
original in place. Both are git-ignored.

**D2 (P0) — recon overspent: 50 requests vs the 40 planned.** Five error probes (malformed JSON ×2,
whitespace query, ~8k-token query ×2) return a *deterministic* 502. The client's generic 429/502 backoff
retried each one 3× (15 extra attempts). Fix: `EndpointClient.request(max_retries=…, cache_errors=…)`.
Error probes now use one retry and cache the final error, and the cache was seeded from the recorded
results, so re-running `p0_recon.py` costs 0 requests. Phase 0 total is still within the 100 planned
(40 recon + 60 dev). Rule for later phases: any probe that *expects* an error uses
`max_retries=1, cache_errors=True`.

**D3 (P0) — `top_k` comparison dropped.** `top_k`/`k`/`num_results` are ignored (always 5 chunks).
The 30 planned Phase 4 requests go back to the reserve.

**D4 (P0) — embedding truncation is adaptive.** The Lehmus embedding model returns a hard 400 above 512
tokens, and its tokenizer produces 1.7–4.3 tokens per word on our chunks. We cap at 200 words and, on
overflow, shrink in proportion to the token count the server reports. Applies to Response Relevancy
and the testset knowledge graph (Phase 2 KG chunks should target ≤ 150 words).

**D5 (P0) — Ragas telemetry disabled** (`RAGAS_DO_NOT_TRACK=true`, set in `leval.config`). No evaluation
data should leave for third parties.

**D6 (P0) — openai-SDK probes.** The SDK's HTTP requests are counted in the ledger through an httpx event
hook. Their results are cached as `data/cache/endpoint/sdk_<probe>.json` rather than in the generic
cache.

**D7 (P0) — `assignment-2.md` is git-ignored entirely** for now; a redacted copy is decided at packaging.

**D7b (P0, resolved at CP0) — edge-judge aggregation.** User approved majority of 3 (GPT-OSS); git init deferred to packaging. Both models return logprobs. Gemma's first token is the verdict, so
probability weighting is easy. GPT-OSS emits reasoning/channel tokens first. Proposal: keep
**majority of 3** for GPT-OSS as planned (uniform and simple), and optionally report
Gemma's P(pass) as a confidence cross-check.

**D8 (P1) — mapping list rows to PDFs.** The sheet's `Num` column repeats 92, and the ZIP has PDFs
001–183 for 183 rows. The PDF number is the 1-based **row position**. This was checked by title against
the file name for all 183 rows (all match). `pdf_name` (the ZIP base name) is the join key with the
endpoint's `source`.

**D9 (P1) — Windows-safe local file names.** Two ZIP names contain `:` (026, 139). On Windows that
silently creates an NTFS alternate data stream instead of a file. Local copies use `:` → `_`
(`corpus.local_name`); `pdf_name` keeps the original.

**D10 (P1) — duplicate documents.** Three papers are in the corpus twice as byte-identical PDFs:
ReAct (017/037), HyDE (028/039), Agent Harness survey (043/058). Second copies are excluded from the
sampling frame (180 unique documents). Whether both copies are indexed (duplicate chunks in top-k)
will be checked in Phase 4.

**D11 (P1) — sampling design** (`scripts/p1_corpus.py`, seed 42 → `data/corpus/sample.csv`, 24 papers).
- *Topic*: 28 sheet categories → 8 topic groups. Allocation is proportional to group size with a
  minimum of 2 (3/2/4/3/3/2/3/4).
- *Popularity*: there are no citation counts, and an external citation API would add a dependency and
  send data out. **Era** (arXiv id year, else a year in the URL) is the proxy: older/classic papers
  are more likely in Nova Lite's pretraining, so the generator could answer them without retrieval.
  2026 papers can only be answered via RAG. Within each group, picks are spread systematically over
  era (sorted by era, random tie-break, evenly spaced from a random start).
- *Purposive rules* (one swap each, only if the stratified draw misses them): a duplicated document,
  a non-academic web/blog document, and a very large figure-heavy PDF (≥ 30 MB). Only the last rule
  needed a swap (091 in for 095, same group).
- Papers were **not** chosen by how well the system answers them (no endpoint data was used).

**D12 (P1) — `page` semantics.** `page` is the 1-based physical page on which the chunk **starts**.
8/11 recon chunks sit wholly on the reported page; the other 3 continue onto page + 1 (text
containment shown in `data/corpus/page_verification.csv`). Page-level hit@k will count a hit when the
reference page ∈ {page, page + 1}.

**D13 (P1→P4, approved at CP1) — coverage probes run before Phase 2.** These are the title probe
(`p4_system_tests.py title-probe`, 180 unique titles, 180 requests) and a follow-up content probe for
the misses (`content-probe`: a 40-word passage from the abstract/front and one from a prose window near
the middle page; 11 requests). Failures are added to the sample as purposive
(`p1_corpus.py --step coverage`), so the test set covers them. Questions on non-indexed papers are
legitimate: the document list promises them. A correct system answer would be "not in the knowledge
base"; a fabricated one is a failure.

**D14 (P1) — 012 is the wrong document.** The list row "A warning about 'model welfare'" (URL:
mustafa-suleyman.ai) maps to a PDF whose content is a different, 84-page document. Its first page
lists authors Askell, Carlsmith, Olah, Kaplan, Karnofsky and "publishing the constitution", so it
appears to be Anthropic's constitution for Claude. It is indexed (the content probe retrieves it at
rank 1), but a question about the essay the list promises cannot be answered. Status:
`indexed_but_wrong_document`.

**D15 (P1) — test-set implication.** The sample is now 29 papers (24 stratified/purposive + 5 coverage
additions; 114 was already sampled). Phase 2 should give coverage-failure papers only 1–2 questions
each, so that ~10% of answerable questions are on missing/wrong documents rather than ~20%. That
rate will be reported separately rather than mixed into the core metrics.

**D16 (P2) — 012 gets no generated questions.** Its PDF content (apparently Anthropic's constitution)
is not the listed document, so questions drafted from the PDF would test a document the client did not
mean to include. The mismatch is reported as a coverage/data-integrity finding instead.

**D17 (P2) — uncovered-in-domain verification.** A whole-word, case-insensitive search for each question's
key terms runs over all 183 titles and the extracted text of the 35 PDFs we hold. The question is
rejected if a term appears in any title, or more than twice in any one document (it may then be
covered). Passing mentions (e.g. in reference lists) are logged in `filter_notes`. Two drafts were
replaced: "speculative decoding" (12 mentions in 089 SwarmResearch) and "Mixtral router" (3 mentions
in 005). Limitation: 148 of 183 PDFs were not text-searched; Phase 3 retrieval scores give a second
signal.

**D18 (P2) — test-set generation setup.**
- Source chunks: 6 per paper, ≤ 150 words, spread evenly over the main body (pages before the
  References heading, ToC-aware; reference-list-like pages excluded); 168 chunks from 28 papers.
- Ragas `TestsetGenerator` (legacy LangChain-wrapped Gemma + truncating Lehmus embeddings, `rapidfuzz`
  added to requirements), with three fixed personas matching the product description (junior AI
  engineer, ML researcher, engineering lead) instead of LLM-generated personas.
- Ragas' own `reference` is kept only for information; the reference used is GPT-OSS from the cited
  PDF page (+ the next page, because facts/chunks straddle page breaks).
- Coverage-failure papers: at most 1 question each (D15).

**D19 (P2) — Ragas TestsetGenerator dropped; all answerable questions are LLM-drafted.** On Windows, the
generator's knowledge-graph transforms failed with `RuntimeError: Event loop is closed`: Ragas runs each
transform stage in a new asyncio loop, while LangChain's `ChatOpenAI` reuses one async HTTP client.
Under the session's time budget we did not patch Ragas internals. Instead, Gemma drafts single-hop
questions (1 per paper, from a source chunk) and within-paper multi-hop questions (2 chunks from
different pages), alongside the planned cross-paper, paraphrased, table/figure and multi-turn drafts.
All pass the same GPT-OSS reference + Gemma filter pipeline. Ragas is still used for all evaluation
metrics. `p2_build_testset.py --step kg/ragas` remains available.

**D20 (P2→P3) — no separate manual test-set review.** To save time, the
set was frozen as selected (71 questions, single-hop 13/14 after filtering).
`data/testset/testset_candidate.csv` carries the extra audit columns (draft id, lexical overlap,
coverage-failure flag).

**D21 (P4) — simplifications.** Error/compat tests come from the Phase 0 recon (no re-run). Latency uses
10 questions × 2 routes × {sequential, 2-parallel} = 40 requests. Cost uses the Nova Lite US list price
($0.06 / $0.24 per 1M input/output tokens); the eu-north-1 price could not be verified. Judge stability
is measured on the edge judges (3 sampled runs each) instead of a separate 10×3 core-metric rerun.

**D22 (P5) — edge judges run uncached in Ragas.** `DiskCacheBackend` cannot pickle `DiscreteMetric`'s
dynamic response model (all 78 first-attempt runs failed). The judge LLM is uncached; completed runs
are persisted in `results/edge_runs.csv` and reused, so re-runs are still free.
