from __future__ import annotations

import json
import os
import http.client
from pathlib import Path
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol


class LLMClient(Protocol):
    def chat(self, messages: list[dict[str, str]], *, temperature: float = 0.2, max_tokens: int = 1024) -> str:
        ...


@dataclass(frozen=True)
class ToolCall:
    """One native function call returned by an OpenAI-compatible model."""

    id: str
    name: str
    arguments: dict[str, object]


@dataclass(frozen=True)
class ToolChatResponse:
    content: str
    tool_calls: list[ToolCall]


def chat_for_json(
    client: LLMClient,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.2,
    max_tokens: int = 1024,
) -> str:
    """Request a parseable final response when a caller will consume JSON."""
    structured = getattr(client, "chat_structured", None)
    if callable(structured):
        return structured(messages, temperature=temperature, max_tokens=max_tokens)
    return client.chat(messages, temperature=temperature, max_tokens=max_tokens)


class MockLLMClient:
    def chat(self, messages: list[dict[str, str]], *, temperature: float = 0.2, max_tokens: int = 1024) -> str:
        return messages[-1]["content"] if messages else ""


class TracingLLMClient:
    """Record non-sensitive timing metadata for diagnosing long multi-agent rollouts."""

    def __init__(self, inner: LLMClient, trace_path: str | Path) -> None:
        self.inner = inner
        self.trace_path = Path(trace_path)
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.call_index = 0

    def chat(self, messages: list[dict[str, str]], *, temperature: float = 0.2, max_tokens: int = 1024) -> str:
        return self._chat(messages, temperature=temperature, max_tokens=max_tokens, structured=False)

    def chat_structured(self, messages: list[dict[str, str]], *, temperature: float = 0.2, max_tokens: int = 1024) -> str:
        return self._chat(messages, temperature=temperature, max_tokens=max_tokens, structured=True)

    def chat_with_tools(
        self,
        messages: list[dict[str, object]],
        *,
        tools: list[dict[str, object]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
        tool_choice: str = "required",
    ) -> ToolChatResponse:
        self.call_index += 1
        started = time.perf_counter()
        event = {
            "call_index": self.call_index,
            "module": self._module(messages),
            "input_chars": sum(len(str(message.get("content", ""))) for message in messages),
            "max_tokens": max_tokens,
            "native_tools": [str(item.get("function", {}).get("name", "")) for item in tools],
            "status": "started",
        }
        self._append(event)
        method = getattr(self.inner, "chat_with_tools", None)
        if not callable(method):
            raise RuntimeError("The wrapped LLM client does not support native tool calling.")
        try:
            response = method(
                messages,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
                tool_choice=tool_choice,
            )
        except BaseException as exc:
            self._append({**event, "status": "error", "elapsed_seconds": round(time.perf_counter() - started, 3), "error_type": type(exc).__name__, "error": str(exc)[:500]})
            raise
        self._append({
            **event,
            "status": "completed",
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "response_chars": len(response.content),
            "tool_calls": [{"name": call.name, "arguments": call.arguments} for call in response.tool_calls],
        })
        return response

    def _chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        structured: bool,
    ) -> str:
        self.call_index += 1
        started = time.perf_counter()
        event = {
            "call_index": self.call_index,
            "module": self._module(messages),
            "input_chars": sum(len(str(message.get("content", ""))) for message in messages),
            "max_tokens": max_tokens,
            "status": "started",
        }
        self._append(event)
        try:
            structured_chat = getattr(self.inner, "chat_structured", None)
            if structured and callable(structured_chat):
                response = structured_chat(messages, temperature=temperature, max_tokens=max_tokens)
            else:
                response = self.inner.chat(messages, temperature=temperature, max_tokens=max_tokens)
        except BaseException as exc:
            self._append({
                **event,
                "status": "error",
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "error_type": type(exc).__name__,
                "error": str(exc)[:500],
            })
            raise
        response_event = {
            **event,
            "status": "completed",
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "response_chars": len(response),
            "structured_response": structured,
        }
        client_metadata = getattr(self.inner, "last_response_metadata", {})
        if isinstance(client_metadata, dict):
            for key in ("finalization_used", "finalization_attempts", "reasoning_fallback_used"):
                if key in client_metadata:
                    response_event[key] = client_metadata[key]
        self._append(response_event)
        return response

    def _append(self, event: dict[str, object]) -> None:
        with self.trace_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _module(self, messages: list[dict[str, str]]) -> str:
        system = str(messages[0].get("content", "")) if messages else ""
        if "task architect" in system:
            return "task_decomposition"
        if "collaboration planner" in system:
            return "collaboration_planning"
        if "reflecting on your completed work" in system:
            return "skill_reflection"
        if "post-task Skill Builder" in system:
            return "skill_builder"
        if "information flow and team composition" in system:
            return "collaboration_reflection"
        if "only agent allowed to mutate an AppWorld state" in system:
            return "appworld_action"
        if "AppWorld" in system:
            return "appworld_reasoning"
        return "other"


class OpenAICompatibleClient:
    """Minimal OpenAI-compatible chat client."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        timeout: int = 120,
        max_retries: int = 3,
        max_finalization_attempts: int = 2,
    ) -> None:
        if not api_key:
            raise ValueError("Qwen API key is required.")
        if not model:
            raise ValueError("Qwen model is required.")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self.max_finalization_attempts = max(0, max_finalization_attempts)
        self.last_response_metadata: dict[str, object] = {}

    def chat(self, messages: list[dict[str, str]], *, temperature: float = 0.2, max_tokens: int = 1024) -> str:
        return self._chat(messages, temperature=temperature, max_tokens=max_tokens, allow_reasoning_fallback=True)

    def chat_structured(self, messages: list[dict[str, str]], *, temperature: float = 0.2, max_tokens: int = 1024) -> str:
        # DeepSeek JSON Output requires both response_format and an explicit
        # JSON instruction/example in the prompt. Keep this policy local to
        # structured callers so ordinary reasoning and native tool calls are
        # unaffected.
        return self._chat(
            self._json_mode_messages(messages),
            temperature=temperature,
            max_tokens=max_tokens,
            allow_reasoning_fallback=False,
            response_format={"type": "json_object"},
        )

    def chat_with_tools(
        self,
        messages: list[dict[str, object]],
        *,
        tools: list[dict[str, object]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
        tool_choice: str = "required",
    ) -> ToolChatResponse:
        """Issue a native function-calling request without accepting text as an action."""
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": tool_choice,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        tool_choice_fallback = False
        try:
            data = self._request_data(payload)
        except RuntimeError as exc:
            # DeepSeek thinking-mode endpoints currently reject `required` but
            # accept native tools with `auto`. We still reject a text-only
            # response below, so this preserves the execution boundary.
            if tool_choice != "required" or "does not support this tool_choice" not in str(exc):
                raise
            payload["tool_choice"] = "auto"
            data = self._request_data(payload)
            tool_choice_fallback = True
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("LLM tool response does not contain choices[0].message.") from exc
        if not isinstance(message, dict):
            raise RuntimeError("LLM tool response message is not an object.")
        calls: list[ToolCall] = []
        for index, raw_call in enumerate(message.get("tool_calls") or []):
            if not isinstance(raw_call, dict):
                continue
            function = raw_call.get("function", {})
            if not isinstance(function, dict):
                continue
            raw_arguments = function.get("arguments", "{}")
            try:
                arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"LLM returned invalid JSON tool arguments: {exc.msg}") from exc
            if not isinstance(arguments, dict):
                raise RuntimeError("LLM tool arguments must be a JSON object.")
            calls.append(ToolCall(str(raw_call.get("id", index)), str(function.get("name", "")), arguments))
        self.last_response_metadata = {
            "native_tool_call_count": len(calls),
            "reasoning_chars": len(str(message.get("reasoning_content") or "")),
            "tool_choice_fallback": tool_choice_fallback,
        }
        return ToolChatResponse(str(message.get("content") or "").strip(), calls)

    def _chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        allow_reasoning_fallback: bool,
        response_format: dict[str, str] | None = None,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format:
            payload["response_format"] = response_format
        data = self._request_data(payload)
        content, reasoning = self._response_parts(data)
        if content:
            self.last_response_metadata = {
                "reasoning_chars": len(reasoning), "finalization_used": False,
            }
            return content

        if reasoning or not allow_reasoning_fallback:
            # Do not send provider-specific reasoning_content back as an assistant turn.
            # Some OpenAI-compatible reasoning models treat that as an unfinished chain
            # and keep reasoning instead of producing the requested final answer.
            all_reasoning = [reasoning]
            for attempt in range(self.max_finalization_attempts):
                finalization_payload: dict[str, object] = {
                    "model": self.model,
                    "messages": [
                        *messages,
                        {
                            "role": "user",
                            "content": (
                                "Return the final answer to the task above now. "
                                "Follow its requested output format exactly. "
                                "Do not provide reasoning, analysis, or preamble."
                            ),
                        },
                    ],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                if response_format:
                    finalization_payload["response_format"] = response_format
                finalized = self._request_data(finalization_payload)
                final_content, final_reasoning = self._response_parts(finalized)
                if final_content:
                    self.last_response_metadata = {
                        "reasoning_chars": sum(len(item) for item in all_reasoning) + len(final_reasoning),
                        "finalization_used": True,
                        "finalization_attempts": attempt + 1,
                        "reasoning_fallback_used": False,
                    }
                    return final_content
                if final_reasoning:
                    all_reasoning.append(final_reasoning)

            if not allow_reasoning_fallback:
                self.last_response_metadata = {
                    "reasoning_chars": sum(len(item) for item in all_reasoning),
                    "finalization_used": self.max_finalization_attempts > 0,
                    "finalization_attempts": self.max_finalization_attempts,
                    "reasoning_fallback_used": False,
                    "structured_response_rejected": True,
                }
                raise RuntimeError("LLM returned reasoning without a parseable final response for a structured request.")

            # Reasoning is still more useful than an exception for unstructured
            # execution calls. Structured callers retain their normal parser/fallback
            # behavior, and the trace metadata exposes this degraded response.
            fallback = all_reasoning[-1]
            self.last_response_metadata = {
                "reasoning_chars": sum(len(item) for item in all_reasoning),
                "finalization_used": self.max_finalization_attempts > 0,
                "finalization_attempts": self.max_finalization_attempts,
                "reasoning_fallback_used": True,
            }
            return fallback

        raise RuntimeError("LLM returned an empty response without reasoning content.")

    def _json_mode_messages(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        requirement = (
            " JSON Output requirement: return one valid JSON object only, with no Markdown or prose. "
            'Example JSON output: {"example_key":"example_value"}. '
            "Follow the task-specific JSON schema exactly."
        )
        copied = [dict(message) for message in messages]
        if copied and copied[0].get("role") == "system":
            copied[0]["content"] = str(copied[0].get("content", "")) + requirement
            return copied
        return [{"role": "system", "content": requirement.strip()}, *copied]

    def _request_data(self, payload: dict[str, object]) -> dict:
        request = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read().decode("utf-8"))
                return data
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="ignore")
                if exc.code not in {408, 409, 429} and not 500 <= exc.code < 600:
                    raise RuntimeError(f"LLM request failed: HTTP {exc.code}: {detail}") from exc
                last_error = RuntimeError(f"LLM request failed: HTTP {exc.code}: {detail}")
            except (TimeoutError, urllib.error.URLError, http.client.IncompleteRead) as exc:
                last_error = exc

            if attempt < self.max_retries:
                time.sleep(2**attempt)

        raise RuntimeError(
            f"LLM request failed after {self.max_retries + 1} attempts: {last_error}"
        ) from last_error

    def _response_parts(self, data: dict) -> tuple[str, str]:
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("LLM response does not contain choices[0].message.") from exc
        if not isinstance(message, dict):
            raise RuntimeError("LLM response message is not an object.")
        return (
            str(message.get("content") or "").strip(),
            str(message.get("reasoning_content") or "").strip(),
        )


class QwenOpenAICompatibleClient(OpenAICompatibleClient):
    """Qwen/DashScope OpenAI-compatible chat client."""


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "local_llm_config.json"


def _load_local_config() -> dict:
    path = Path(os.environ.get("LLM_CONFIG_PATH", DEFAULT_CONFIG_PATH))
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _provider_config(provider: str) -> dict:
    config = _load_local_config()
    if provider == "config":
        provider = str(config.get("provider", "") or "")
    if not provider:
        return {}
    return dict(config.get(provider, {}) or {})


def _value(config: dict, key: str, env_names: list[str], default: str = "") -> str:
    for env_name in env_names:
        if os.environ.get(env_name):
            return os.environ[env_name]
    return str(config.get(key, default) or "")


def _int_value(config: dict, key: str, env_names: list[str], default: str) -> int:
    return int(_value(config, key, env_names, default))


def _provider_from_config(default: str = "mock") -> str:
    config = _load_local_config()
    return str(config.get("provider", default) or default)


def _validate_secret(value: str, name: str) -> str:
    if not value or value.startswith("PASTE_"):
        raise ValueError(f"{name} is missing. Fill co_evolution/configs/local_llm_config.json.")
    return value


def build_llm_client(*, provider: str = "mock") -> LLMClient:
    if provider == "config":
        provider = _provider_from_config(default="mock")
    if provider == "mock":
        return MockLLMClient()
    if provider == "qwen":
        config = _provider_config("qwen")
        return QwenOpenAICompatibleClient(
            api_key=_validate_secret(
                _value(config, "api_key", ["QWEN_API_KEY", "DASHSCOPE_API_KEY"]),
                "Qwen API key",
            ),
            model=_value(config, "model", ["QWEN_MODEL"], "qwen-plus"),
            base_url=(
                _value(
                    config,
                    "base_url",
                    ["QWEN_BASE_URL", "DASHSCOPE_API_BASE"],
                    "https://dashscope.aliyuncs.com/compatible-mode/v1",
                )
            ),
            timeout=_int_value(config, "timeout", ["QWEN_TIMEOUT"], "60"),
            max_retries=_int_value(config, "max_retries", ["QWEN_MAX_RETRIES"], "1"),
            max_finalization_attempts=_int_value(
                config,
                "max_finalization_attempts",
                ["QWEN_MAX_FINALIZATION_ATTEMPTS"],
                "1",
            ),
        )
    if provider == "deepseek":
        config = _provider_config("deepseek")
        return OpenAICompatibleClient(
            api_key=_validate_secret(
                _value(config, "api_key", ["DEEPSEEK_API_KEY"]),
                "DeepSeek API key",
            ),
            model=_value(config, "model", ["DEEPSEEK_MODEL"], "deepseek-chat"),
            base_url=_value(config, "base_url", ["DEEPSEEK_BASE_URL"], "https://api.deepseek.com"),
            timeout=_int_value(config, "timeout", ["DEEPSEEK_TIMEOUT"], "60"),
            max_retries=_int_value(config, "max_retries", ["DEEPSEEK_MAX_RETRIES"], "1"),
            max_finalization_attempts=_int_value(
                config,
                "max_finalization_attempts",
                ["DEEPSEEK_MAX_FINALIZATION_ATTEMPTS"],
                "1",
            ),
        )
    if provider == "openai_compatible":
        config = _provider_config("openai_compatible")
        return OpenAICompatibleClient(
            api_key=_validate_secret(
                _value(config, "api_key", ["OPENAI_COMPATIBLE_API_KEY"]),
                "OpenAI-compatible API key",
            ),
            model=_value(config, "model", ["OPENAI_COMPATIBLE_MODEL"]),
            base_url=_value(config, "base_url", ["OPENAI_COMPATIBLE_BASE_URL"]),
            timeout=_int_value(config, "timeout", ["OPENAI_COMPATIBLE_TIMEOUT"], "60"),
            max_retries=_int_value(
                config,
                "max_retries",
                ["OPENAI_COMPATIBLE_MAX_RETRIES"],
                "1",
            ),
            max_finalization_attempts=_int_value(
                config,
                "max_finalization_attempts",
                ["OPENAI_COMPATIBLE_MAX_FINALIZATION_ATTEMPTS"],
                "1",
            ),
        )
    raise ValueError(f"Unsupported LLM provider: {provider}")
