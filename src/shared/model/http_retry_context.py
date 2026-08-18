"""Chat HTTP 重试日志用的可选上下文（如 E2 的 sample_id / step_index），避免循环导入。"""

from __future__ import annotations

import contextvars
from typing import Any

CHAT_HTTP_RETRY_LOG_EXTRA: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "chat_http_retry_log_extra",
    default=None,
)
