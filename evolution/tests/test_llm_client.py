from __future__ import annotations

from co_evolution.llm.client import OpenAICompatibleClient


class ScriptedClient(OpenAICompatibleClient):
    def __init__(self, responses: list[dict]) -> None:
        super().__init__(api_key="test", model="test", base_url="https://example.invalid")
        self.responses = list(responses)
        self.payloads: list[dict[str, object]] = []

    def _request_data(self, payload: dict[str, object]) -> dict:
        self.payloads.append(payload)
        return self.responses.pop(0)


class ToolChoiceFallbackClient(ScriptedClient):
    def _request_data(self, payload: dict[str, object]) -> dict:
        self.payloads.append(dict(payload))
        if payload.get("tool_choice") == "required":
            raise RuntimeError("LLM request failed: HTTP 400: Thinking mode does not support this tool_choice")
        return self.responses.pop(0)


def _response(content: str = "", reasoning: str = "") -> dict:
    return {"choices": [{"message": {"content": content, "reasoning_content": reasoning}}]}


def test_reasoning_only_response_is_finalized() -> None:
    client = ScriptedClient([_response(reasoning="I should return JSON."), _response('{"action":"no_update"}')])

    response = client.chat([{"role": "user", "content": "Return JSON."}], max_tokens=100)

    assert response == '{"action":"no_update"}'
    assert len(client.payloads) == 2
    assert client.payloads[1]["messages"][-1]["content"].startswith("Return the final answer")
    assert client.last_response_metadata["finalization_used"] is True
    assert client.last_response_metadata["reasoning_fallback_used"] is False
    assert "reasoning_content" not in client.payloads[1]["messages"][-2]


def test_reasoning_only_after_finalization_uses_reasoning_fallback() -> None:
    client = ScriptedClient([
        _response(reasoning="First attempt reasoning."),
        _response(reasoning="Second attempt reasoning."),
        _response(reasoning="Fallback answer from reasoning."),
    ])

    response = client.chat([{"role": "user", "content": "Return JSON."}], max_tokens=100)

    assert response == "Fallback answer from reasoning."
    assert len(client.payloads) == 3
    assert client.last_response_metadata["reasoning_fallback_used"] is True
    assert client.last_response_metadata["finalization_attempts"] == 2


def test_structured_request_rejects_reasoning_fallback() -> None:
    client = ScriptedClient([
        _response(reasoning="First attempt reasoning."),
        _response(reasoning="Second attempt reasoning."),
        _response(reasoning="Third attempt reasoning."),
    ])

    try:
        client.chat_structured([{"role": "user", "content": "Return JSON."}], max_tokens=100)
    except RuntimeError as exc:
        assert "structured request" in str(exc)
    else:
        raise AssertionError("Structured calls must not return reasoning as JSON.")
    assert client.last_response_metadata["structured_response_rejected"] is True
    assert client.last_response_metadata["reasoning_fallback_used"] is False


def test_structured_request_uses_deepseek_json_mode_and_retries_empty_content() -> None:
    client = ScriptedClient([_response(), _response('{"decision":"stop"}')])

    response = client.chat_structured([{"role": "system", "content": "Return JSON only."}], max_tokens=100)

    assert response == '{"decision":"stop"}'
    assert client.payloads[0]["response_format"] == {"type": "json_object"}
    assert "Example JSON output" in client.payloads[0]["messages"][0]["content"]
    assert client.payloads[1]["response_format"] == {"type": "json_object"}


def test_empty_response_without_reasoning_is_an_error() -> None:
    client = ScriptedClient([_response()])

    try:
        client.chat([{"role": "user", "content": "Return JSON."}])
    except RuntimeError as exc:
        assert "empty response" in str(exc)
    else:
        raise AssertionError("Expected an empty LLM response to fail explicitly.")


def test_native_tool_call_is_parsed_and_sent_as_openai_tools() -> None:
    client = ScriptedClient(
        [
            {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "appworld__spotify__list_songs",
                                        "arguments": "{}",
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        ]
    )
    tools = [{"type": "function", "function": {"name": "appworld__spotify__list_songs", "parameters": {"type": "object"}}}]

    response = client.chat_with_tools(
        [{"role": "user", "content": "List songs."}], tools=tools,
    )

    assert response.tool_calls[0].name == "appworld__spotify__list_songs"
    assert response.tool_calls[0].arguments == {}
    assert client.payloads[0]["tools"] == tools
    assert client.payloads[0]["tool_choice"] == "required"


def test_native_tool_call_falls_back_to_auto_for_thinking_models() -> None:
    client = ToolChoiceFallbackClient(
        [{"choices": [{"message": {"tool_calls": [{"id": "call_1", "function": {"name": "appworld__spotify__list_songs", "arguments": "{}"}}]}}]}]
    )
    tools = [{"type": "function", "function": {"name": "appworld__spotify__list_songs", "parameters": {"type": "object"}}}]

    response = client.chat_with_tools([{"role": "user", "content": "List songs."}], tools=tools)

    assert response.tool_calls[0].name == "appworld__spotify__list_songs"
    assert [payload["tool_choice"] for payload in client.payloads] == ["required", "auto"]
    assert client.last_response_metadata["tool_choice_fallback"] is True
