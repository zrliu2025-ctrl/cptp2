import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import requests

from shared.model.http_retry_context import CHAT_HTTP_RETRY_LOG_EXTRA

# 默认模型
_DEFAULT_MODEL = "gpt-oss-20b-mxfp4"

# 环境变量可覆盖：与 E2 原 ``--max-chat-retries`` 语义一致（共 1 + max_retries 次 HTTP 尝试）
_ENV_MAX_RETRIES = "CPTP_HTTP_MAX_RETRIES"
_ENV_RETRY_BASE = "CPTP_HTTP_RETRY_BASE_S"
_ENV_RETRY_CAP = "CPTP_HTTP_RETRY_MAX_WAIT_S"
_DEFAULT_HTTP_MAX_RETRIES = 8
_DEFAULT_HTTP_RETRY_BASE_S = 2.0
_DEFAULT_HTTP_RETRY_MAX_WAIT_S = 120.0


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return max(0, int(str(raw).strip(), 10))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        v = float(str(raw).strip())
        return v if v > 0 else default
    except ValueError:
        return default

# 加载模型配置
def load_models_json(config_path: str | Path) -> dict[int, dict]:
    path = Path(config_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[int, dict] = {}
    for key, val in raw.items():
        try:
            idx = int(key)
        except (TypeError, ValueError):
            continue
        if not isinstance(val, dict):
            continue
        url = val.get("url")
        if not url or not isinstance(url, str):
            continue
        if not url.startswith("http"):
            continue
        out[idx] = {
            "url": url.strip(),
            "model": val.get("model") or _DEFAULT_MODEL,
        }
    return out

# 模型服务
class ModelService:
    """OpenAI 兼容 Chat Completions HTTP 客户端。"""

    def __init__(
        self,
        config_path: str | Path | None = None,
        model_id: int = 1,
        *,
        http_max_retries: int | None = None,
        http_retry_base_s: float | None = None,
        http_retry_max_wait_s: float | None = None,
    ):
        if config_path is None:
            config_path = Path(__file__).resolve().parent / "models.json"
        self._config_path = Path(config_path)
        self._models = load_models_json(self._config_path)
        self.model_id = model_id
        self._apply_model_id(model_id)
        # 与 prefix 类方法配合：上一条 user 内容，表示「在什么问题下」续写 assistant 的 prefix
        self.user_prompt_for_prefix: str | None = None
        self._http_max_retries = (
            int(http_max_retries)
            if http_max_retries is not None
            else _env_int(_ENV_MAX_RETRIES, _DEFAULT_HTTP_MAX_RETRIES)
        )
        self._http_retry_base_s = (
            float(http_retry_base_s)
            if http_retry_base_s is not None
            else _env_float(_ENV_RETRY_BASE, _DEFAULT_HTTP_RETRY_BASE_S)
        )
        self._http_retry_max_wait_s = (
            float(http_retry_max_wait_s)
            if http_retry_max_wait_s is not None
            else _env_float(_ENV_RETRY_CAP, _DEFAULT_HTTP_RETRY_MAX_WAIT_S)
        )

    # 应用模型ID
    def _apply_model_id(self, model_id: int) -> None:
        if model_id not in self._models:
            keys = sorted(self._models.keys())
            raise KeyError(
                f"配置中没有模型 [{model_id}]，可用编号: {keys}（文件: {self._config_path}）"
            )
        info = self._models[model_id]
        self.url = info["url"].rstrip("/")
        self.model = info.get("model") or _DEFAULT_MODEL

    # 切换模型
    def use(self, model_id: int) -> "ModelService":
        """切换到另一个编号，例如 service.use(2)。"""
        self.model_id = model_id
        self._apply_model_id(model_id)
        return self

    def _default_user_for_prefix(self) -> str:
        return self.user_prompt_for_prefix or "请继续完成回答。"

    def _messages_for_assistant_prefix(self, prefix: str) -> list[dict[str, str]]:
        return [
            {"role": "user", "content": self._default_user_for_prefix()},
            {"role": "assistant", "content": prefix},
        ]

    def _post_chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        n: int = 1,
        stop: str | list[str] | None = None,
        top_p: float | None = None,
    ) -> dict:
        # llama.cpp / Qwen3.5：关闭 thinking 后 content 才有正文，且 assistant 预填与 enable_thinking 不兼容
        body: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if n != 1:
            body["n"] = n
        if stop is not None:
            body["stop"] = stop
        if top_p is not None:
            body["top_p"] = float(top_p)

        max_retries = max(0, int(self._http_max_retries))
        base = float(self._http_retry_base_s)
        cap = float(self._http_retry_max_wait_s)
        extra = CHAT_HTTP_RETRY_LOG_EXTRA.get() or {}
        extra_s = ""
        if extra:
            sid = extra.get("sample_id")
            st = extra.get("step_index")
            if sid is not None or st is not None:
                extra_s = f" sample_id={sid!r} step_index={st!r}"

        last_exc: BaseException | None = None
        for attempt in range(max_retries + 1):
            try:
                resp = requests.post(self.url, json=body, timeout=300)
                resp.raise_for_status()
                return resp.json()
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as e:
                last_exc = e
            except requests.HTTPError as e:
                if self._is_retryable_http_error(e):
                    last_exc = e
                else:
                    raise

            if attempt >= max_retries:
                break
            wait_s = min(cap, base**attempt)
            print(
                f"[CPTP HTTP retry]{extra_s} failed_try={attempt + 1}/{max_retries + 1} "
                f"sleep={wait_s:.1f}s err={last_exc!r}",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(wait_s)

        assert last_exc is not None
        raise last_exc

    @staticmethod
    def _is_retryable_http_error(exc: requests.HTTPError) -> bool:
        resp = exc.response
        if resp is None:
            return False
        return resp.status_code in (429, 502, 503, 504)

    @staticmethod
    def _extract_choice_logprob_sum(choice: dict[str, Any]) -> float | None:
        """若响应含 OpenAI 风格 ``logprobs.content[].logprob``，返回对数概率之和。"""
        if not isinstance(choice, dict):
            return None
        lp = choice.get("logprobs")
        if not isinstance(lp, dict):
            return None
        content = lp.get("content")
        if not isinstance(content, list):
            return None
        total = 0.0
        n = 0
        for item in content:
            if isinstance(item, dict) and "logprob" in item:
                try:
                    total += float(item["logprob"])
                    n += 1
                except (TypeError, ValueError):
                    continue
        return total if n else None

    def _choice_texts(self, data: dict) -> list[str]:
        choices = data.get("choices") or []
        out: list[str] = []
        for c in choices:
            msg = (c or {}).get("message") or {}
            content = msg.get("content")
            text = content if isinstance(content, str) else ""
            if not text.strip():
                rc = msg.get("reasoning_content")
                if isinstance(rc, str) and rc.strip():
                    text = rc
            out.append(text)
        return out

    # 获取完成
    def get_completion(self, prompt: str, max_tokens: int = 512) -> str:
        data = self._post_chat(
            [{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=max_tokens,
            n=1,
        )
        texts = self._choice_texts(data)
        return texts[0] if texts else ""

    def generate_full_response(
        self,
        prompt: str,
        greedy: bool = True,
        max_tokens: int = 2048,
        *,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> str:
        """从整段 user prompt 生成完整助手回复；greedy 时 temperature=0。"""
        if temperature is not None:
            temp = float(temperature)
        else:
            temp = 0.0 if greedy else 0.7
        data = self._post_chat(
            [{"role": "user", "content": prompt}],
            temperature=temp,
            max_tokens=max_tokens,
            n=1,
            top_p=top_p,
        )
        texts = self._choice_texts(data)
        return texts[0] if texts else ""

    def complete_chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        top_p: float | None = None,
        stop: str | list[str] | None = None,
        n: int = 1,
    ) -> tuple[str, dict[str, Any]]:
        """
        通用 chat 完成；返回 (首条 choice 文本, 元信息 dict)。

        ``元信息`` 至少包含 ``usage``（若服务端返回 OpenAI 风格 ``usage`` 字段），否则为近似空 dict。
        """
        data = self._post_chat(
            messages,
            temperature=float(temperature),
            max_tokens=max_tokens,
            n=n,
            stop=stop,
            top_p=top_p,
        )
        texts = self._choice_texts(data)
        text = texts[0] if texts else ""
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        meta: dict[str, Any] = {"usage": usage, "raw": data}
        return text, meta

    def continue_from_prefix(
        self,
        prefix: str,
        greedy: bool = True,
        max_tokens: int = 512,
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        stop: str | list[str] | None = None,
    ) -> str:
        """在已有 assistant 片段 prefix 后续写。请先设置 user_prompt_for_prefix 为对应用户问题。

        ``greedy=True`` 时固定为 0 温度。``greedy=False`` 时若传入 ``temperature`` 则优先使用（供 E2 等提高答案分歧）。
        """
        messages = self._messages_for_assistant_prefix(prefix)
        if greedy:
            temp = 0.0
        elif temperature is not None:
            temp = float(temperature)
        else:
            temp = 0.7
        data = self._post_chat(
            messages,
            temperature=temp,
            max_tokens=max_tokens,
            n=1,
            stop=stop,
            top_p=top_p,
        )
        texts = self._choice_texts(data)
        return texts[0] if texts else ""

    def generate_step_candidates_with_scores(
        self,
        prefix: str,
        top_k: int = 3,
        stop_on_newline: bool = True,
        max_tokens: int = 256,
    ) -> list[dict[str, Any]]:
        """从 assistant 前缀生成多条「当前步」续写候选；含 ``generation_score``（若服务端返回 logprobs）。"""
        if top_k < 1:
            return []
        messages = self._messages_for_assistant_prefix(prefix)
        stop: list[str] | None = ["\n"] if stop_on_newline else None
        temp = 0.8 if top_k > 1 else 0.0

        def pack(data: dict) -> list[dict[str, Any]]:
            choices = data.get("choices") or []
            out: list[dict[str, Any]] = []
            texts = self._choice_texts(data)
            for i, txt in enumerate(texts):
                ch = choices[i] if i < len(choices) else {}
                score = self._extract_choice_logprob_sum(ch) if isinstance(ch, dict) else None
                out.append({"candidate_text": txt, "generation_score": score})
            return out

        try:
            data = self._post_chat(
                messages,
                temperature=temp,
                max_tokens=max_tokens,
                n=top_k,
                stop=stop,
            )
            packed = pack(data)
            if len(packed) >= top_k:
                return [
                    {"candidate_id": j, "candidate_text": p["candidate_text"], "generation_score": p["generation_score"]}
                    for j, p in enumerate(packed[:top_k])
                ]
        except requests.HTTPError:
            pass

        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        cid = 0
        for _ in range(top_k * 2):
            if len(out) >= top_k:
                break
            data = self._post_chat(
                messages,
                temperature=max(temp, 0.7),
                max_tokens=max_tokens,
                n=1,
                stop=stop,
            )
            choices = data.get("choices") or []
            ch0 = choices[0] if choices else {}
            tlist = self._choice_texts(data)
            chunk = tlist[0] if tlist else ""
            if chunk not in seen:
                seen.add(chunk)
                score = self._extract_choice_logprob_sum(ch0) if isinstance(ch0, dict) else None
                out.append({"candidate_id": cid, "candidate_text": chunk, "generation_score": score})
                cid += 1
        return out[:top_k]

    def generate_step_candidates(
        self,
        prefix: str,
        top_k: int = 3,
        stop_on_newline: bool = True,
        max_tokens: int = 256,
    ) -> list[str]:
        """从 assistant 前缀生成多条「下一步」候选；stop_on_newline 时在首个换行处截断。
        top_k>1 时使用较高 temperature；若服务端不支持 n>1，则退化为多次独立请求。
        """
        rows = self.generate_step_candidates_with_scores(
            prefix, top_k=top_k, stop_on_newline=stop_on_newline, max_tokens=max_tokens
        )
        return [r["candidate_text"] for r in rows]


if __name__ == "__main__":
    svc = ModelService(model_id=3)
    print(f"[使用节点 {svc.model_id}] url={svc.url} model={svc.model!r}")
    print(svc.get_completion("你好，你是哪个模型？"))
