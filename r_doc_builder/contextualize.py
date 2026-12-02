"""LLM chunk contextualizer (Anthropic-style contextual retrieval) and summarizer."""
import hashlib
import os
import time

import yaml

from .config import CONTEXT_CHAR_LIMIT, PROMPTS_FILE, RETRIES, SUMMARY_MIN_CHARS, get_llm

with open(PROMPTS_FILE, encoding="utf-8") as f:
    PROMPTS = yaml.safe_load(f) or {}  # contextualize_chunk / summarize texts; placeholders filled below

for _k in ("contextualize_chunk", "summarize"):
    if _k not in PROMPTS:
        raise KeyError(f"{PROMPTS_FILE}: missing prompt {_k!r}")


def _invoke_llm(prompt, attempts=RETRIES):
    """Hosted gateways rate-limit sustained runs with transient errors the client does not
    retry. Back off and retry; give up rather than lose a whole run.
    ponytail: returns None on give-up so the caller falls back to raw text — a few
    uncontextualized chunks beats a dead 20-minute pipeline."""
    for attempt in range(attempts):
        try:
            reply = get_llm().invoke(prompt).content.strip()
        except Exception as e:
            # a 4xx is the request or the setup (a 400 like gpt-6-luna with reasoning on rejecting
            # temperature 0, a 401/403 key, a 404 model or deployment): every chunk would fail the same
            # way, so stop instead of retrying and silently embedding raw text. 408 and 429 are transient.
            # A content-filter 400 is about this chunk only: raw text, no retries.
            status = getattr(e, "status_code", None)
            if isinstance(status, int) and 400 <= status < 500 and status not in (408, 429):
                if status != 400 or "content_filter" not in str(e):
                    raise
                print("  LLM call blocked by the content filter; using raw text")
                return None
            if attempt == attempts - 1:
                print(f"  LLM call failed after {attempts} tries ({type(e).__name__}); using raw text")
                return None
            time.sleep(2 ** attempt)
            continue
        if not reply:  # e.g. a reasoning model that spent its tokens thinking: a failure, so never reused as a context
            print("  LLM returned an empty reply; using raw text")
        return reply or None


def contextualize_chunk(chunk_content, whole_document):
    """Prepend an LLM-written situating sentence to the chunk (for embedding, not display)."""
    context_text = _invoke_llm(PROMPTS["contextualize_chunk"].format(
        context=str(whole_document)[:CONTEXT_CHAR_LIMIT], chunk_content=chunk_content[:CONTEXT_CHAR_LIMIT]))
    if context_text is None:
        return chunk_content
    return f"{context_text} {chunk_content}"


def context_hash(doc_text):
    """Fingerprint of what shapes a chunk's context sentence besides the chunk itself: the prompt,
    the completion model and the part of the document the LLM is shown. The pipeline reuses a
    sentence only while this and the chunk text are unchanged."""
    key = "\n".join((PROMPTS["contextualize_chunk"], os.getenv("COMPLETION_MODEL", ""),
                     str(doc_text)[:CONTEXT_CHAR_LIMIT]))
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def get_summary(text, min_text=SUMMARY_MIN_CHARS):
    if len(text) < (min_text or 0):
        return text
    return _invoke_llm(PROMPTS["summarize"].format(text=text[:CONTEXT_CHAR_LIMIT])) or text
