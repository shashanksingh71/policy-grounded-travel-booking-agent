"""The only provider-specific module: builds the chat model. This edition uses NVIDIA NIM.

Nemotron 3 models are hybrid reasoning models: "thinking" can be switched on or off per request
(sent as chat_template_kwargs.enable_thinking). The agent's setting is config.AGENT_THINKING.
Bulk offline work (the contextual prefixes) runs with thinking off.
"""
from __future__ import annotations

import time

import requests
from langchain_nvidia_ai_endpoints import ChatNVIDIA

import config


def get_chat_model(model_name: str | None = None, temperature: float = 0.0) -> ChatNVIDIA:
    """Return a NIM chat model. NVIDIA_API_KEY is read from the environment (.env)."""
    config.require_api_key()
    return ChatNVIDIA(
        model=model_name or config.AGENT_MODEL,
        temperature=temperature,  # 0 = as deterministic as the API allows, which keeps evals stable
        max_tokens=config.MAX_OUTPUT_TOKENS,
    )


def bind_tools(model, tools, thinking: bool | None = None):
    # bind_tools returns a RunnableBinding; .bind() adds the thinking switch to the same request.
    enabled = config.AGENT_THINKING if thinking is None else thinking
    return model.bind_tools(tools).bind(thinking_mode=enabled)


def get_bulk_model(model_name: str | None = None):
    """For offline batch jobs (contextual prefixes): thinking off, so the job is fast and the output short."""
    return get_chat_model(model_name or config.CONTEXT_MODEL).with_thinking_mode(enabled=False)


def is_transient(exc: Exception) -> bool:
    """Rate limits, 5xx and network failures: worth retrying, and never the model's fault.

    ChatNVIDIA uses `requests`, whose ConnectionError/Timeout are NOT subclasses of the
    builtin ConnectionError/TimeoutError, so they are checked explicitly.
    """
    text = str(exc)[:300]
    codes = ("[429]", "429 ", "[500]", "[502]", "[503]", "[504]", "Too Many Requests")
    network = (TimeoutError, ConnectionError, requests.exceptions.ConnectionError, requests.exceptions.Timeout)
    return any(code in text for code in codes) or isinstance(exc, network)


def invoke_model(model, messages):
    """Invoke with retries on rate limits and transient server errors. The NIM client doesn't retry 429s itself."""
    delay = 4.0
    for attempt in range(config.MAX_RETRIES + 1):
        try:
            return model.invoke(messages)
        except Exception as exc:  # noqa: BLE001
            if attempt == config.MAX_RETRIES or not is_transient(exc):
                raise
            time.sleep(delay)
            delay = min(delay * 2, 60)
