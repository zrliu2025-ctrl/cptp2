from __future__ import annotations

import contextvars
from typing import Any

CHAT_HTTP_RETRY_LOG_EXTRA: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "chat_http_retry_log_extra",
    default=None,
)
