# LiteratureExplorer RAG evaluation

This repository is Assignment 2 for the AI Engineering course (IC00BD87-3002) at the University of Oulu. It is a black-box evaluation of the **LiteratureExplorer** RAG endpoint that was built for the client XYZ Inc. It covers two things:

- **The RAG outputs, scored with [Ragas](https://www.ragas.io/).**
  - Core metrics: Context Precision, Context Recall, Faithfulness and Response Relevancy.
  - Supporting metrics: Factual Correctness and Noise Sensitivity.
  - G-Eval-style pass/fail judges for edge cases (off-topic, uncovered, ambiguous and prompt-injection questions).
- **The RAG system, tested through its API.**
  - Coverage of the document collection, error handling and OpenAI compatibility.
  - Multi-turn behaviour, latency, cost, consistency and chunk quality.

**Main report: [`report/Evaluation-report-final.pdf`](report/Evaluation-report-final.pdf).** Every number in the report can be traced to [`results/summary.md`](results/summary.md).

## Deliverables

| Deliverable | Location |
|---|---|
| Report | [`report/Evaluation-report-final.pdf`](report/Evaluation-report-final.pdf) |
| Code | `src/leval/` (library) and `scripts/` (one script per phase), documented in this README |
| Test set | [`data/testset/testset.csv`](data/testset/testset.csv): 71 questions with type, reference answer, source document and page |
| Raw endpoint responses | [`data/raw/raw_responses.jsonl`](data/raw/raw_responses.jsonl) (test set, 166 calls), `data/raw/system_tests.jsonl` (coverage and latency probes), `data/raw/recon.jsonl` (35 capability and error probes) |
| Results | `results/` (score tables, diagnostics, `summary.md`, `audit_sheet.md`, `figures/`) |
| Design decisions | [`docs/decisions.md`](docs/decisions.md) (deviations from the plan, with reasons) and [`docs/api_notes.md`](docs/api_notes.md) (API probe results) |

The test-set draft is in `data/testset/testset_draft.jsonl`. The quality-filter log is in `data/testset/filter_log.csv`. The candidate set, which carries the audit columns, is in `data/testset/testset_candidate.csv`.

## Results at a glance

- The judge was GPT-OSS 120B, and the scores below cover the 51 answerable questions.
- Means, with 95% bootstrap confidence intervals in brackets:
  - Context Precision 0.45 (0.32–0.57)
  - Context Recall 0.58 (0.45–0.70)
  - Faithfulness 0.65 (0.52–0.77)
  - Response Relevancy 0.64 (0.52–0.76)
- 33% of the answerable questions received "I don't know".
- 5 of the 180 papers are not retrievable at all.
- Multi-turn chat uses only the last message.
- Chat latency has a median of 0.65 s and a p95 of 1.8 s.
- The endpoint used **447** of the allowed ~1,000 requests.

The full breakdown is in `results/summary.md`.

---

## Step-by-step reproduction

The steps go from cheapest to most expensive:

1. **Steps 1–3** need no network access and reproduce every number in the report exactly, from the committed raw responses and judge outputs.
2. **Step 4** re-runs the LLM judges. It needs the university VPN.
3. **Step 5** rebuilds everything from scratch. It calls the endpoint and uses up its request budget.

All commands are for **Windows PowerShell**, run from the repository root. Bash equivalents:

- Replace `.venv\Scripts\python` with `.venv/bin/python`.
- Replace `Copy-Item` with `cp`.
- Use `/` as the path separator.

### Step 1: Clone and install (Python 3.12)

```powershell
git clone https://github.com/sagarnobin/rag_evaluation.git
cd rag_evaluation
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

`requirements.txt` pins the direct dependencies, including `ragas==0.4.4`. `requirements-lock.txt` is the full `pip freeze` of the environment that produced the results. To get exactly the same versions, install it instead:

```powershell
.venv\Scripts\python -m pip install -r requirements-lock.txt
```

### Step 2: Run the unit tests (offline)

```powershell
.venv\Scripts\python -m pytest tests
```

The tests check the endpoint client's cache, request ledger, retry/backoff and 2-way concurrency limit against a mock transport. No network is used.

### Step 3: Reproduce the reported numbers (offline, no `.env` needed)

These scripts read only files that are committed: `data/raw/`, `data/testset/` and the judge outputs in `results/`.

```powershell
.venv\Scripts\python scripts\p4_system_tests.py analyze
.venv\Scripts\python scripts\p6_validate_judges.py
.venv\Scripts\python scripts\p7_analyze.py
```

| Script | What it recomputes | Output |
|---|---|---|
| `p4_system_tests.py analyze` | Component diagnostics from the raw responses: route consistency, determinism, duplicate chunks, extraction artefacts, score threshold, answer length, citations, tokens and cost | `results/system_tests.csv`, `results/component_diagnostics.csv` |
| `p6_validate_judges.py` | Agreement between the two judges (GPT-OSS vs Gemma), edge-judge stability, LLM metrics vs document hit, and the audit sheet | `results/judge_agreement.csv`, `results/retrieval_crosscheck.csv`, `results/audit_sheet.md` |
| `p7_analyze.py` | All tables, the figure and the worked examples used in the report | `results/summary.md`, `results/figures/metrics_by_type.png` |

Compare `results/summary.md` with the report. `git diff results/` should show no changes in numbers.

### Step 4: Re-run the Ragas evaluation (needs the Lehmus models and the university VPN)

1. Create the configuration file:

   ```powershell
   Copy-Item .env.example .env
   ```

2. Fill in `.env`. The values come from the course assignment brief and are not in this repository.

   | Variable | Meaning |
   |---|---|
   | `ENDPOINT_BASE_URL`, `ENDPOINT_API_KEY` | The LiteratureExplorer endpoint (system under test). Only Step 5 uses it. |
   | `LEHMUS_BASE_URL`, `LEHMUS_API_KEY` | The university's OpenAI-compatible model server |
   | `LEHMUS_JUDGE_MODEL` | GPT-OSS 120B (main judge) |
   | `LEHMUS_SMALL_MODEL` | Gemma4 26B (second judge, question drafting) |
   | `LEHMUS_EMBED_MODEL` | Lehmus embedding model (used by Response Relevancy) |
   | `CORPUS_SHEET_CSV_URL`, `CORPUS_ZIP_URL` | The document list (CSV export) and the papers ZIP. Only Step 5 uses them. |

3. Connect to the University of Oulu VPN and run:

   ```powershell
   .venv\Scripts\python scripts\p0_lehmus_smoke.py
   .venv\Scripts\python scripts\p5_ragas_eval.py --dry-run
   .venv\Scripts\python scripts\p5_ragas_eval.py --limit 3
   .venv\Scripts\python scripts\p5_ragas_eval.py
   .venv\Scripts\python scripts\p6_validate_judges.py
   .venv\Scripts\python scripts\p7_analyze.py
   ```

   - The first command is a smoke test: one judge call and one embedding call.
   - `--dry-run` checks the inputs without making any network calls.
   - `--limit 3` is a small trial run.
   - The full `p5_ragas_eval.py` run takes about 1–2 hours.

`p5_ragas_eval.py` makes **no endpoint calls**. It reads the responses from `data/raw/raw_responses.jsonl` and writes these files:

- `results/ragas_scores.csv`
- `results/scores_by_type.csv`
- `results/edge_judgements.csv` (individual runs in `edge_runs.csv`)
- `results/retrieval_metrics.csv`

To run one part at a time, use `--part retrieval|core|second|edge`. Judge outputs are cached in `data/cache/judge/` (git-ignored), so an interrupted run continues where it stopped.

LLM judges are not fully deterministic, so a fresh run gives scores close to the committed ones but not identical to them. The committed `results/` files are the ones used in the report.

### Step 5: Rebuild everything from scratch (calls the endpoint)

This step re-collects all endpoint responses. It costs about **450 endpoint requests**, and the course limit is about 1,000 in total.

The client enforces the rules in `src/leval/endpoint_client.py`:

- At most 2 parallel requests.
- Exponential backoff on 429/502 (5 s, 10 s, 20 s).
- Every response is cached.
- A persistent ledger in `data/cache/request_ledger.jsonl` stops all calls at 950 requests.

Every script accepts `--help`, `--dry-run` (no network) and `--limit N`. Run the scripts in this order:

| # | Command | Requests | Output |
|---|---|---|---|
| 1 | `.venv\Scripts\python scripts\p0_recon.py` | ~35 | `data/raw/recon.jsonl`: API capability and error probes |
| 2 | `.venv\Scripts\python scripts\p1_corpus.py` | 0 | Document list, paper sample (`data/corpus/sample.csv`), selected PDFs fetched from the ZIP with HTTP range requests, page text extracted |
| 3 | `.venv\Scripts\python scripts\p4_system_tests.py title-probe` | ~180 | `results/title_probe.csv`: can each paper be found by its title? |
| 4 | `.venv\Scripts\python scripts\p4_system_tests.py content-probe` | ~10 | `results/content_probe.csv`: follow-up checks on the title-probe misses |
| 5 | `.venv\Scripts\python scripts\p4_system_tests.py content-probe --nums 72,82,106,114,122 --passage middle` | 5 | Second check on the papers that are not indexed |
| 6 | `.venv\Scripts\python scripts\p1_corpus.py --step coverage` | 0 | Adds the coverage-failure papers to the sample |
| 7 | `.venv\Scripts\python scripts\p2_build_testset.py` | 0 (Lehmus) | Drafts the questions, writes the references, runs the quality filter and selects the set (`data/testset/`) |
| 8 | `.venv\Scripts\python scripts\p2_build_testset.py --step freeze` | 0 | `data/testset/testset.csv` |
| 9 | `.venv\Scripts\python scripts\p3_collect.py` | ~166 | `data/raw/raw_responses.jsonl`: chat and context call per question, plus determinism repeats |
| 10 | `.venv\Scripts\python scripts\p4_system_tests.py latency` | 40 | `results/latency.csv`: sequential vs 2-parallel |
| 11 | Step 3 and Step 4 above | 0 | All results and `results/summary.md` |

Notes on the order and on regenerating data:

- The coverage probes (rows 3–5) run before the test set is built, so that papers the system cannot retrieve are included in the test set (see `docs/decisions.md`, D13).
- Steps 7–8 use LLMs, so a regenerated test set will differ from the committed one. To reproduce the reported evaluation, keep the committed `data/testset/testset.csv` and skip steps 7–8.
- The downloaded PDFs, the extracted page text (`data/corpus/papers/`, `data/corpus/pages/`, `data/testset/chunks.jsonl`) and all caches are not in the repository. Step 2 regenerates them.

---

## Models

| Purpose | Model |
|---|---|
| System under test | Amazon Nova Lite v1:0 (generator), Titan Text Embeddings v2 (retrieval) |
| Main judge: all Ragas metrics, edge judges and reference answers | GPT-OSS 120B (Lehmus) |
| Second judge (agreement check), question drafting, quality filter | Gemma4 26B (Lehmus) |
| Embeddings for Response Relevancy | Lehmus embedding model (512-token limit; inputs truncated adaptively) |

Ragas is pinned to 0.4.4, and its telemetry is disabled (`RAGAS_DO_NOT_TRACK=true`). The non-secret settings are in `config.yaml`: concurrency, budget, timeouts and the seed (42).

## Repository layout

```
report/           final report (PDF)
src/leval/        config, endpoint client (cache, ledger, backoff), Lehmus/Ragas factories,
                  corpus helpers, custom edge-case metrics and retrieval metrics
scripts/          p0_recon ... p7_analyze, one script per phase (see Step 5)
tests/            offline unit tests for the endpoint client
data/corpus/      document list, paper sample with sampling rationale, page statistics
data/testset/     final test set, draft, candidate set, filter log
data/raw/         raw endpoint responses (JSONL)
results/          scores, diagnostics, judge validation, summary, figures
docs/             design decisions and API probe notes
config.yaml       non-secret configuration
.env.example      names of the required secret variables (values go in .env, never committed)
```

**Not in the repository (git-ignored):**

| Item | Why |
|---|---|
| `.env` | Contains the secrets |
| `data/cache/` | Endpoint cache, judge cache and request ledger: local working state |
| `data/corpus/papers/`, `data/corpus/pages/`, `data/testset/chunks.jsonl` | Copies of the papers, which can be regenerated |
| `*.log` | Run logs |
