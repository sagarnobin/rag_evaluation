"""Factories for the Lehmus judge LLMs and embeddings, for Ragas 0.4.4.

- LLMs: ``ragas.llms.llm_factory`` over an ``AsyncOpenAI`` client, with a persistent
  ``DiskCacheBackend`` per model (judge outputs are cached; never rerun completed work).
- Embeddings: ``ragas.embeddings.OpenAIEmbeddings`` (modern interface) with inputs truncated to
  the Lehmus embedding model's 512-token limit.
"""
from __future__ import annotations

import logging
import re
import typing as t
from functools import lru_cache

import httpx
from openai import AsyncOpenAI, OpenAI

from .config import ROOT, Settings, get_settings

log = logging.getLogger(__name__)

# The Lehmus embedding tokenizer is unknown. Measured in Phase 0 on endpoint chunks: 1.7-4.3
# tokens per word (scientific text, numbers, symbols). We therefore cap at 200 words first and,
# if the server still reports an overflow, shrink proportionally to the reported token count.
EMBED_MAX_WORDS = 200
EMBED_TOKEN_LIMIT = 512
_OVERFLOW_RE = re.compile(r"contains at least (\d+) input tokens")


class LehmusUnreachable(RuntimeError):
    """Raised when Lehmus cannot be reached (usually: university VPN not connected)."""


def _settings(s: Settings | None) -> Settings:
    return s or get_settings()


def check_reachable(s: Settings | None = None) -> None:
    s = _settings(s)
    try:
        httpx.get(f"{s.lehmus_base_url}/models",
                  headers={"Authorization": f"Bearer {s.lehmus_api_key}"}, timeout=15)
    except httpx.HTTPError as e:
        raise LehmusUnreachable(
            "Cannot reach Lehmus. Connect to the University of Oulu VPN and retry. "
            f"({type(e).__name__})") from e


def sync_client(s: Settings | None = None) -> OpenAI:
    s = _settings(s)
    tout = float(s.cfg["lehmus"]["timeout_s"])
    return OpenAI(base_url=s.lehmus_base_url, api_key=s.lehmus_api_key, timeout=tout,
                  max_retries=2)


def async_client(s: Settings | None = None) -> AsyncOpenAI:
    s = _settings(s)
    tout = float(s.cfg["lehmus"]["timeout_s"])
    return AsyncOpenAI(base_url=s.lehmus_base_url, api_key=s.lehmus_api_key, timeout=tout,
                       max_retries=2)


def model_id(role: t.Literal["judge", "small"], s: Settings | None = None) -> str:
    s = _settings(s)
    return s.judge_model if role == "judge" else s.small_model


@lru_cache(maxsize=None)
def _disk_cache(name: str):
    from ragas.cache import DiskCacheBackend
    s = get_settings()
    path = ROOT / s.cfg["lehmus"]["cache_dir"] / name
    path.mkdir(parents=True, exist_ok=True)
    return DiskCacheBackend(cache_dir=str(path))


def ragas_llm(role: t.Literal["judge", "small"] = "judge", s: Settings | None = None,
              *, use_cache: bool = True, **kwargs: t.Any):
    """Ragas InstructorLLM for GPT-OSS (``judge``) or Gemma (``small``)."""
    from ragas.llms import llm_factory
    s = _settings(s)
    kwargs.setdefault("max_tokens", int(s.cfg["lehmus"]["judge_max_tokens"]))
    kwargs.setdefault("temperature", 0.0)
    cache = _disk_cache(role) if use_cache else None
    return llm_factory(model_id(role, s), client=async_client(s), cache=cache, **kwargs)


def truncate_for_embedding(text: str, max_words: int = EMBED_MAX_WORDS) -> str:
    words = text.split()
    return text if len(words) <= max_words else " ".join(words[:max_words])


def _shrink(text: str, err: Exception) -> str | None:
    """Return a shorter text if ``err`` is a context-length overflow, else None."""
    m = _OVERFLOW_RE.search(str(err))
    if not m:
        return None
    n_tok = int(m.group(1))
    words = text.split()
    keep = max(1, int(len(words) * (EMBED_TOKEN_LIMIT - 12) / n_tok * 0.95))
    return " ".join(words[:keep])


def embed_safe(client: OpenAI, model: str, text: str, max_tries: int = 4) -> list[float]:
    """Embed one text, truncating as needed to fit the 512-token limit."""
    text = truncate_for_embedding(text)
    for _ in range(max_tries):
        try:
            return client.embeddings.create(model=model, input=text).data[0].embedding
        except Exception as e:   # noqa: BLE001 - only overflow errors are handled
            shorter = _shrink(text, e)
            if shorter is None:
                raise
            log.debug("embedding overflow; truncating %d -> %d words", len(text.split()),
                      len(shorter.split()))
            text = shorter
    raise RuntimeError("could not fit text into the embedding context")


def ragas_embeddings(s: Settings | None = None):
    """Modern Ragas OpenAIEmbeddings over Lehmus, truncating inputs to the 512-token limit."""
    from ragas.embeddings import OpenAIEmbeddings
    s = _settings(s)

    class TruncatingEmbeddings(OpenAIEmbeddings):
        """Embeds one text per request so an overflow can be fixed per text."""

        async def aembed_text(self, text: str, **kw: t.Any):
            text = truncate_for_embedding(text)
            for _ in range(4):
                try:
                    return await super().aembed_text(text, **kw)
                except Exception as e:   # noqa: BLE001
                    shorter = _shrink(text, e)
                    if shorter is None:
                        raise
                    text = shorter
            raise RuntimeError("could not fit text into the embedding context")

        async def aembed_texts(self, texts, **kw: t.Any):
            return [await self.aembed_text(x, **kw) for x in texts]

        def embed_text(self, text: str, **kw: t.Any):
            return embed_safe(sync_client(s), self.model, text)

        def embed_texts(self, texts, **kw: t.Any):
            c = sync_client(s)
            return [embed_safe(c, self.model, x) for x in texts]

    return TruncatingEmbeddings(client=async_client(s), model=s.embed_model)


# ---------------------------------------------------------------------------- legacy wrappers
# Ragas' TestsetGenerator (KG transforms, synthesizers) still uses the legacy BaseRagasLLM /
# BaseRagasEmbeddings interfaces, so we wrap LangChain clients for it.
def legacy_llm(role: t.Literal["judge", "small"] = "small", s: Settings | None = None,
               max_workers: int | None = None):
    from langchain_openai import ChatOpenAI
    from ragas.llms import LangchainLLMWrapper
    from ragas.run_config import RunConfig
    s = _settings(s)
    lc = ChatOpenAI(model=model_id(role, s), base_url=s.lehmus_base_url,
                    api_key=s.lehmus_api_key, temperature=0.0,
                    max_tokens=int(s.cfg["lehmus"]["judge_max_tokens"]),
                    timeout=float(s.cfg["lehmus"]["timeout_s"]), max_retries=2)
    rc = RunConfig(max_workers=max_workers or int(s.cfg["lehmus"]["ragas_max_workers"]),
                   timeout=int(s.cfg["lehmus"]["timeout_s"]), max_retries=3)
    return LangchainLLMWrapper(lc, run_config=rc, cache=_disk_cache(f"{role}_legacy"))


def legacy_embeddings(s: Settings | None = None):
    from langchain_core.embeddings import Embeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    s = _settings(s)

    class SafeEmbeddings(Embeddings):
        def __init__(self) -> None:
            self._c = sync_client(s)

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [embed_safe(self._c, s.embed_model, x) for x in texts]

        def embed_query(self, text: str) -> list[float]:
            return embed_safe(self._c, s.embed_model, text)

    return LangchainEmbeddingsWrapper(SafeEmbeddings(), cache=_disk_cache("embed_legacy"))


# ---------------------------------------------------------------------------- cached chat
def chat(role: t.Literal["judge", "small"], messages: list[dict[str, str]], *,
         max_tokens: int | None = None, temperature: float = 0.0, tag: str = "",
         s: Settings | None = None) -> str:
    """Plain chat completion with a persistent on-disk cache (key: model + messages + params).

    Used for our own drafting / reference / filter prompts. Returns the message content.
    """
    import json as _json
    from .io_utils import canonical_json, sha256
    s = _settings(s)
    model = model_id(role, s)
    mt = max_tokens or int(s.cfg["lehmus"]["judge_max_tokens"])
    key = sha256(canonical_json({"model": model, "messages": messages, "max_tokens": mt,
                                 "temperature": temperature, "tag": tag}))
    d = ROOT / s.cfg["lehmus"]["cache_dir"] / "chat"
    path = d / f"{key}.json"
    if path.exists():
        return _json.loads(path.read_text(encoding="utf-8"))["content"]
    r = sync_client(s).chat.completions.create(model=model, messages=messages, max_tokens=mt,
                                               temperature=temperature)
    content = r.choices[0].message.content or ""
    d.mkdir(parents=True, exist_ok=True)
    path.write_text(_json.dumps({"model": model, "messages": messages, "content": content,
                                 "finish_reason": r.choices[0].finish_reason,
                                 "usage": r.usage.model_dump() if r.usage else None},
                                ensure_ascii=False), encoding="utf-8")
    return content


def parse_json(text: str) -> t.Any:
    """Extract the first JSON object/array from an LLM reply (tolerates ```json fences)."""
    import json as _json
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    body = m.group(1) if m else text
    for opener, closer in (("[", "]"), ("{", "}")):
        i, j = body.find(opener), body.rfind(closer)
        if i != -1 and j > i:
            try:
                return _json.loads(body[i:j + 1])
            except _json.JSONDecodeError:
                continue
    raise ValueError(f"no JSON found in: {text[:200]}")
