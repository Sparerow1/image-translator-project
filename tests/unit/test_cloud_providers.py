"""Unit tests for cloud provider request construction/parsing (mocked clients).

No real network or API keys (``python-testing``: test construction and parsing
against fixtures, never live calls).
"""

from __future__ import annotations

from types import SimpleNamespace

from image_translator.providers.translation.claude import ClaudeProvider
from image_translator.providers.translation.openai_provider import OpenAIProvider


class FakeOpenAIClient:
    def __init__(self) -> None:
        self.captured: dict = {}
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.captured = kwargs
        message = SimpleNamespace(content="translated text")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_openai_complete_builds_messages_and_parses():
    provider = OpenAIProvider(model="gpt-4o", api_key="sk-x")
    fake = FakeOpenAIClient()
    provider._client = fake  # inject mocked client
    out = provider.complete("SYS", "USER", temperature=0.3)
    assert out == "translated text"
    assert fake.captured["model"] == "gpt-4o"
    assert fake.captured["messages"][0] == {"role": "system", "content": "SYS"}
    assert fake.captured["temperature"] == 0.3
    assert "response_format" not in fake.captured


def test_openai_json_mode_sets_response_format():
    provider = OpenAIProvider(api_key="sk-x")
    fake = FakeOpenAIClient()
    provider._client = fake
    provider.complete("SYS", "USER", json_mode=True)
    assert fake.captured["response_format"] == {"type": "json_object"}


def test_openai_unavailable_without_key(monkeypatch):
    monkeypatch.setattr(
        "image_translator.providers.translation.openai_provider.get_api_key",
        lambda name: None)
    assert OpenAIProvider().is_available() is False


class FakeAnthropicClient:
    def __init__(self) -> None:
        self.captured: dict = {}
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.captured = kwargs
        block = SimpleNamespace(type="text", text="claude reply")
        return SimpleNamespace(content=[block])


def test_claude_complete_parses_text_blocks():
    provider = ClaudeProvider(model="claude-sonnet-4-6", api_key="sk-x")
    fake = FakeAnthropicClient()
    provider._client = fake
    out = provider.complete("SYS", "USER")
    assert out == "claude reply"
    assert fake.captured["system"] == "SYS"
    assert fake.captured["messages"] == [{"role": "user", "content": "USER"}]


def test_claude_json_mode_appends_nudge():
    provider = ClaudeProvider(api_key="sk-x")
    fake = FakeAnthropicClient()
    provider._client = fake
    provider.complete("SYS", "USER", json_mode=True)
    assert "JSON" in fake.captured["system"]


def test_claude_default_token_limit_fits_a_page_of_json():
    # A whole page of JSON (bubbles + notes + glossary) was cut off at 1024.
    assert ClaudeProvider().max_tokens >= 4096
