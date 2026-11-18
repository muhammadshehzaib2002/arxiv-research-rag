"""Mask personal data and secrets before text leaves a trust boundary.

Applied to user questions and chat history (before they reach the LLM providers, the arXiv/MCP
search, the semantic cache and the logs), to saved chats, to final answers, and to log events.
The corpus is public arXiv papers; the risk is what visitors type, so patterns are kept narrow
enough not to touch arXiv IDs, DOIs, years, or lists of model sizes.

Set RAG_REDACT_PII=0 to turn redaction off.
"""
import os
import re

_EMAIL = re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w-])")

_SECRET_PATTERNS = (
    re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}"),          # OpenAI / Anthropic
    re.compile(r"\bgsk_[A-Za-z0-9]{20,}"),                           # Groq
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}"),                          # Google
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}"),  # GitHub
    re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}"),                       # GitLab
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),                   # Slack
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),                    # AWS access key id
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)"),
)
# "Bearer <token>" and "api_key=<value>" style assignments keep their label, lose their value.
_BEARER = re.compile(r"(?i)(\bbearer\s+)[A-Za-z0-9._~+/=-]{16,}")
_ASSIGNED = re.compile(
    r"(?i)(\b(?:api[_-]?key|secret(?:[_-]?key)?|access[_-]?token|auth[_-]?token|password|passwd|pwd)"
    r"\s*[:=]\s*)(\"[^\"]+\"|'[^']+'|[^\s,;]+)")

# Card numbers: 13-19 digits with optional single spaces or dashes; confirmed by the Luhn check.
_CARD = re.compile(r"(?<![\w.])\d(?:[ -]?\d){12,18}(?![\w.])")
_NATIONAL_ID = (
    re.compile(r"(?<![\w-])\d{5}-\d{7}-\d(?![\w-])"),   # Pakistan CNIC 12345-1234567-1
    re.compile(r"(?<![\w-])\d{3}-\d{2}-\d{4}(?![\w-])"),  # US SSN 123-45-6789
)
# Phone numbers need a "+" country code, a bracketed area code, a repeated - or . separator
# (555-123-4567), or a local mobile prefix (0300-1234567). "512 768 1024" stays untouched.
_PHONES = (
    re.compile(r"(?<![\w+])\+\d{1,3}(?:[ .-]?\(?\d{1,4}\)?){2,5}(?![\w])"),
    re.compile(r"(?<![\w(])\(\d{3}\)\s?\d{3}[ .-]\d{4}(?![\w])"),
    re.compile(r"(?<![\w.-])\d{3}([.-])\d{3}\1\d{4}(?![\w.-])"),
    re.compile(r"(?<![\w-])03\d{2}[ -]?\d{7}(?![\w-])"),
)


def enabled():
    return os.getenv("RAG_REDACT_PII", "1").strip().lower() not in {"0", "false", "no", "off"}


def _luhn(digits):
    total = 0
    for position, digit in enumerate(reversed(digits)):
        value = int(digit)
        if position % 2:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def _card(match):
    digits = re.sub(r"\D", "", match.group())
    return "[REDACTED_CARD]" if 13 <= len(digits) <= 19 and _luhn(digits) else match.group()


def _phone(match):
    digits = re.sub(r"\D", "", match.group())
    return "[REDACTED_PHONE]" if 10 <= len(digits) <= 15 else match.group()


def redact(text):
    """Return `text` with emails, phone numbers, card numbers, national IDs and secrets masked.
    Non-strings pass through unchanged."""
    if not isinstance(text, str) or not text or not enabled():
        return text
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("[REDACTED_SECRET]", text)
    text = _BEARER.sub(r"\1[REDACTED_SECRET]", text)
    text = _ASSIGNED.sub(r"\1[REDACTED_SECRET]", text)
    text = _EMAIL.sub("[REDACTED_EMAIL]", text)
    for pattern in _NATIONAL_ID:
        text = pattern.sub("[REDACTED_ID]", text)
    text = _CARD.sub(_card, text)
    for pattern in _PHONES:
        text = pattern.sub(_phone, text)
    return text


def _configured(name):
    value = os.getenv(name, "").strip()
    return bool(value) and not value.startswith("your_")


def privacy_summary():
    """What the privacy notice shows, built from this server's configuration so it stays true."""
    from rag_system import accounts
    from rag_system.generation import groq_keys

    groq_first = os.getenv("LLM_PROVIDER", "gemini").strip().lower() == "groq" and bool(groq_keys())
    providers = []
    if _configured("GEMINI_API_KEY"):
        uses = ["backup answer model" if groq_first else "writes answers"]
        if os.getenv("EMBEDDING_PROVIDER", "gemini").strip().lower() != "local":
            uses.append("turns questions into search vectors")
        providers.append({"name": "Google Gemini", "purpose": "; ".join(uses).capitalize() + "."})
    if groq_keys():
        providers.append({"name": "Groq", "purpose": "Writes answers." if groq_first
                          else "Backup answer model when Gemini is busy."})
    if _configured("COHERE_API_KEY"):
        providers.append({"name": "Cohere", "purpose": "Ranks retrieved passages by relevance to the question."})
    providers.append({"name": "arXiv and Semantic Scholar",
                      "purpose": "Searched with the question's topic words when the library has no good match."})
    try:
        cache_seconds = max(0.0, float(os.getenv("SEMANTIC_CACHE_TTL_SECONDS", "3600")))
    except ValueError:
        cache_seconds = 3600.0
    return {
        "redaction": enabled(),
        "providers": providers,
        "chat_retention_days": accounts.retention_days(),
        "session_days": accounts.SESSION_SECONDS // 86400,
        "answer_cache_minutes": round(cache_seconds / 60),
    }


def redact_value(value, depth=0):
    """Redact every string inside nested dicts and lists (used for log events)."""
    if isinstance(value, str):
        return redact(value)
    if depth > 6:
        return value
    if isinstance(value, dict):
        return {key: redact_value(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_value(item, depth + 1) for item in value]
    return value
