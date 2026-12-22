from types import SimpleNamespace

import pytest

import llm


def test_missing_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(llm.LLMError, match="GROQ_API_KEY"):
        llm.ask("Hello")


def test_messages_and_model(monkeypatch):
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Hi"))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(llm, "Groq", lambda api_key: client)
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setenv("GROQ_MODEL", "some-model")

    assert llm.ask("Hello", system="Be brief") == "Hi"
    assert sent["model"] == "some-model"
    assert [message["role"] for message in sent["messages"]] == ["system", "user"]
