# API notes — Phase 0 recon (2026-12-04)

Source data: `data/raw/recon.jsonl` (35 probes, rebuilt from cache by `scripts/p0_recon.py`),
`data/raw/lehmus_smoke.json` (`scripts/p0_lehmus_smoke.py`). n is tiny: everything below is a
capability observation, not a measured finding, unless it is a deterministic behaviour.

## 1. Endpoint (system under test)

### Response shape
- `POST /v1/context` → `{query, contexts:[{text, score, source, page}]}`. Always **5** contexts.
- `POST /v1/chat/completions` → `{id, object:"chat.completion", created, model, choices:[{index,
  finish_reason, message}], usage:{prompt_tokens, completion_tokens, total_tokens}, contexts, sources}`.
  `sources` = the `source` of each of the 5 contexts (with repeats, same order).
- Both routes return **identical chunks** (same text, order, scores) for the same query (1 query checked;
  systematic check in Phase 4).
- `page` values seen: 2–62 (whether 1-based is still to verify against the PDFs in Phase 1).
- Chunk length (20 unique chunks): **18–214 words, median 142**. the initial manual recon estimated 250–300 words;
  that is not what we observe.
- Text encoding is clean UTF-8 (em dashes, ±, ≈, Greek letters intact).
- Response headers: no rate-limit headers; AWS Lambda function URL (`x-amzn-requestid`).

### Parameters: all silently ignored
| Probe | Result |
|---|---|
| `top_k`, `k`, `num_results` = 10 (context route) | 200, still 5 chunks (ignored) |
| `top_k`=10 (chat) | 200, 5 chunks |
| `stream: true` (raw) | 200, ordinary non-streamed JSON |
| `stream=True` (openai SDK) | no exception, **0 chunks, empty text**: a client that streams gets nothing back, with no error |
| `temperature: 0` | accepted; answer still not byte-identical to other calls |
| `max_tokens: 20` | **ignored**: 99 completion tokens, `finish_reason: stop` |
| system message ("answer in one sentence, in French") | **ignored**; `prompt_tokens` identical to baseline (1578), so it never reaches the model |
| `model: "gpt-4o"` | accepted, ignored; response `model` = `literatureexplorer` |
| openai SDK `chat.completions.create` (non-stream) | works; extra fields `contexts`, `sources` exposed via `model_extra` |

Consequence: retrieval depth cannot be varied, so the brief's `top_k` comparison (Phase 4, 30 requests)
**is dropped**. Those requests go back to the reserve.

### Multi-turn
3-message history (WOLF question → assistant → "Who are the authors of that paper, and what datasets
did they evaluate it on?"):
- Retrieval appears to use **only the last user message**. None of the 5 chunks is from the WOLF paper
  (sources: model-written evals, AI Scientist-v2, Meta-Harness, G-Eval, AI Agents That Matter; top
  score 0.44).
- The generator does see the history: the answer says "the paper describing WOLF". It then lists
  datasets from unrelated chunks (OpenMathReasoning, DeepMath-103K, …) as if they were WOLF's.
  This is a fabrication caused by the retrieval/history mismatch. One example only; the `multi_turn`
  test questions measure it.
- Last message from `assistant` → 200; the system answers the earlier user message.

### Determinism (9 identical "What is WOLF?" chat calls, various ignored params)
- Retrieval: identical chunks and scores every time.
- Generation: not byte-identical (SequenceMatcher ratio 0.992 to baseline: "modeled on" vs "based on").
  Small sampling variance, and `temperature` cannot remove it.

### Similarity scores (preliminary)
| Query | top-1 | top-5 |
|---|---|---|
| "What is WOLF?" (in-domain, named paper) | 0.564 | 0.483 |
| "What is a good recipe for Finnish salmon soup?" (out of scope) | 0.375 | 0.369 |
| `query: 42` (number) | 0.413 | 0.387 |
| Multi-turn follow-up (no paper name) | 0.442 | 0.438 |

**No relevance threshold**: off-topic queries still get 5 chunks. The out-of-scope chat answer was
`"I don't know."`, a correct refusal but with no explanation. Whether a threshold is feasible
(distribution overlap) is measured in Phase 4.

### Error handling
| Case | Status | Body | Assessment |
|---|---|---|---|
| no `Authorization` | 401 | `invalid API key` | OK |
| invalid token | 401 | `invalid API key` | OK |
| no token on chat | 401 | same | OK |
| malformed JSON (both routes) | **502** | `Internal Server Error` (text) | should be 400 |
| `query: ""` | 400 | `body must contain a query` | OK |
| `query: "   "` | **502** | leaks `upstream error: ValidationException … calling the Retrieve operation: Query text must not be blank` | should be 400; leaks internals (AWS Bedrock KB `Retrieve`) |
| missing `query` field | 400 | `body must contain a query` | OK |
| `query: 42` (non-string) | **200** | retrieves 5 chunks for "42" | lax validation |
| `messages: []` | 400 | `messages must contain a user message` | OK |
| missing `messages` | 400 | same | OK |
| invalid role `wizard` | 400 | `messages must contain a user message` | correct rejection, misleading message |
| `GET /v1/context`, `GET /v1/chat/completions` | 400 | "body must contain …" | should be 405 |
| `GET /v1/models` | 404 | `use POST /v1/chat/completions or POST /v1/context` | not OpenAI-compatible (SDK `models.list()` fails) |
| `POST /v1/embeddings` | 404 | same | OK |
| ~8k-token query (≈36k chars), both routes | **502** | leaks `ValidationException … retrievalQuery.text … length less than or equal to 20000` | should be 400/413; **hard limit 20,000 characters** on the query text |

The deterministic 502s are fast (40–270 ms), so they come from input validation, not from load.

### Latency (rough, sequential, n small)
- `/v1/context` 200s: median 409 ms (319–1003, n=6).
- chat 200s: median 902 ms (579–1319, n=10). SDK call 1407 ms.
- Usage for "What is WOLF?": 1578 prompt + 99 completion tokens (5 chunks ≈ 1.4k tokens of context).

## 2. Lehmus (judge / embeddings)
- Reachable (VPN connected on 2026-12-04). `/v1/models` lists only the two chat models; the
  embedding model works but is not listed.
- **Embeddings**: dimension 1024. Inputs over 512 tokens get a **hard 400 error** (no silent
  truncation). The tokenizer is dense on scientific text: we measured **1.7–4.3 tokens per word** on
  endpoint chunks, so word-based truncation alone is unsafe. `lehmus.embed_safe` / `ragas_embeddings()`
  cap at 200 words, then shrink using the token count reported in the error.
- **logprobs**: supported by both models.
  - Gemma: the first token is the answer (`pass` logprob −0.001, `Pass` −7.0), so probability-weighted
    pass/fail is straightforward.
  - GPT-OSS: the first tokens are harmony channel/reasoning tokens (`<|channel|>`), with 79 completion
    tokens for a one-word answer. The answer token would have to be located in the stream, which makes
    probability weighting fiddly.
- **Ragas 0.4.4 API (verified in the installed source)**:
  - `ragas.llms.llm_factory(model, client=AsyncOpenAI(base_url, api_key), cache=DiskCacheBackend(dir),
    max_tokens=…, temperature=…)`. The default instructor mode is JSON (`response_format`), which works
    on Lehmus.
  - Metrics from `ragas.metrics.collections`: `Faithfulness(llm)`, `AnswerRelevancy(llm, embeddings)`,
    `ContextPrecisionWithReference`, `ContextRecall`, `FactualCorrectness`, `NoiseSensitivity`.
    Scoring is `await metric.ascore(**fields)` → `MetricResult.value`.
  - Embeddings: `ragas.embeddings.OpenAIEmbeddings(client, model)` (modern interface).
  - Custom judges: `ragas.metrics.DiscreteMetric(name, prompt, allowed_values=["pass","fail"])`.
  - Telemetry: Ragas sends usage analytics unless `RAGAS_DO_NOT_TRACK=true`; `leval.config` sets it.
- **Smoke scores** ("What is WOLF?" cached chat response): Faithfulness GPT-OSS **0.90** (16.9 s), Gemma
  **1.00** (12.7 s); Answer Relevancy (GPT-OSS + Lehmus embeddings) **0.924**. Rerunning from the judge
  cache takes 0.0 s.
