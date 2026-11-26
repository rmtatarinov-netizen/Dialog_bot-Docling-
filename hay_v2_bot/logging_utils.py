from __future__ import annotations

import logging
import os
import re
import traceback
from typing import Any

SECRET_ENV_NAMES = (
    "TELEGRAM_BOT_TOKEN",
    "PINECONE_API_KEY",
    "PROXYAPI_API_KEY",
    "SERPERDEV_API_KEY",
    "OPENAI_API_KEY",
)

_TELEGRAM_TOKEN_RE = re.compile(r"\b\d{6,12}:[A-Za-z0-9_-]{20,}\b")
_SK_TOKEN_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b")
_BEARER_RE = re.compile(r"(?i)(\bbearer\s+)[A-Za-z0-9._~+/=-]{8,}")
_KEY_VALUE_RE = re.compile(
    r"(?i)\b(api[_-]?key|token|secret|password|access[_-]?token|authorization)\s*[:=]\s*[\"']?([^\s,;&\"']+)"
)
_ENV_KEY_VALUE_RE = re.compile(
    r"(?i)\b([A-Z0-9_]*(?:API_KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)[A-Z0-9_]*)\s*[:=]\s*[\"']?([^\s,;&\"']+)"
)
_URL_CREDENTIALS_RE = re.compile(r"(?i)\b(https?://)([^/\s:@]+):([^/\s@]+)@")


def _secret_values() -> list[str]:
    values: list[str] = []
    for name, value in os.environ.items():
        upper = name.upper()
        looks_secret = name in SECRET_ENV_NAMES or any(
            marker in upper for marker in ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")
        )
        if looks_secret and value and len(value) >= 6:
            values.append(value)
    return sorted(set(values), key=len, reverse=True)


def redact(value: Any) -> str:
    text = "" if value is None else str(value)
    for secret in _secret_values():
        text = text.replace(secret, "[REDACTED]")
    text = _TELEGRAM_TOKEN_RE.sub("[REDACTED]", text)
    text = _SK_TOKEN_RE.sub("[REDACTED]", text)
    text = _BEARER_RE.sub(r"\1[REDACTED]", text)
    text = _KEY_VALUE_RE.sub(lambda match: f"{match.group(1)}=[REDACTED]", text)
    text = _ENV_KEY_VALUE_RE.sub(lambda match: f"{match.group(1)}=[REDACTED]", text)
    text = _URL_CREDENTIALS_RE.sub(r"\1[REDACTED]@", text)
    return text


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        original = record.getMessage()
        cleaned = redact(original)
        if cleaned != original:
            record.msg = cleaned
            record.args = ()
        if record.exc_info and not record.exc_text:
            record.exc_text = redact(
                "".join(traceback.format_exception(*record.exc_info)).rstrip()
            )
        return True


def attach_redaction(handler: logging.Handler) -> logging.Handler:
    if not any(isinstance(item, RedactingFilter) for item in handler.filters):
        handler.addFilter(RedactingFilter())
    return handler


def log_level(env_name: str = "LOG_LEVEL", default: str = "INFO") -> int:
    value = os.getenv(env_name, default).upper()
    return getattr(logging, value, logging.INFO)


def configure_third_party_loggers() -> None:
    levels = {
        "telebot": os.getenv("TELEBOT_LOG_LEVEL", "INFO").upper(),
        "haystack": "INFO",
        "haystack_integrations": "INFO",
        "docling": "WARNING",
        "openai": "WARNING",
        "httpx": "WARNING",
        "httpcore": "WARNING",
        "urllib3": "WARNING",
    }
    for name, level_name in levels.items():
        logger = logging.getLogger(name)
        logger.setLevel(getattr(logging, level_name, logging.INFO))
        for handler in logger.handlers:
            attach_redaction(handler)
