"""LLM backends for the planner.

Each backend has:
    ask(system, messages, schema) -> (data: dict, assistant_message: dict)
`messages` is a list of {"role": "user" | "assistant", "content": ...}; append the returned assistant_message
to continue the conversation (e.g. to send failure feedback).

- ClaudeLLM:  Anthropic API (claude-opus-5-5 by default).
- OpenAICompatLLM: any OpenAI-compatible chat server, e.g. vLLM serving Qwen on the lab GPU.

Configuration for the OpenAI-compatible backend comes from llm_config.json in the project root (gitignored),
overridable by env vars CAP_LLM_BASE_URL / CAP_LLM_API_KEY / CAP_LLM_MODEL.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parents[1] / "llm_config.json"
CLAUDE_MODEL = "claude-opus-5-5"


def load_config() -> dict:
    cfg = json.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.exists() else {}
    q = dict(cfg.get("qwen", {}))
    for key, env in (("base_url", "CAP_LLM_BASE_URL"), ("api_key", "CAP_LLM_API_KEY"), ("model", "CAP_LLM_MODEL")):
        if os.environ.get(env):
            q[key] = os.environ[env]
    cfg["qwen"] = q
    cfg.setdefault("default", "qwen" if q.get("base_url") else "claude")
    return cfg


def _text(content) -> str:
    """Message content as plain text (Claude replies are lists of content blocks; keep only their text)."""
    if isinstance(content, str):
        return content
    parts = [getattr(b, "text", None) or (b.get("text") if isinstance(b, dict) else None) for b in content]
    return "\n".join(p for p in parts if p)


class LLMError(RuntimeError):
    pass


# --------------------------------------------------------------------------- Claude
class ClaudeLLM:
    name = "claude"

    def __init__(self, model: str = CLAUDE_MODEL, effort: str = "medium", api_key: str | None = None, client=None):
        import anthropic

        self.client = client or (anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic())
        self.model, self.effort = model, effort

    @property
    def label(self):
        return f"{self.model} (effort {self.effort})"

    def ask(self, system, messages, schema):
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=messages,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
            # On a safety-classifier decline, the API re-runs the request on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise LLMError(f"model refused: {response.stop_details}")
        if response.stop_reason == "max_tokens":
            raise LLMError("response truncated at max_tokens")
        text = next(b.text for b in response.content if b.type == "text")
        return json.loads(text), {"role": "assistant", "content": response.content}


# --------------------------------------------------------------------------- OpenAI-compatible (vLLM / Qwen)
class OpenAICompatLLM:
    """Chat-completions server with JSON-schema guided decoding (vLLM). Fits each request into the server's
    context window: counts prompt tokens with vLLM's /tokenize, gives the rest to the answer, and keeps only
    the first user message plus the most recent exchange of a long conversation."""

    name = "qwen"

    def __init__(self, base_url: str, api_key: str, model: str | None = None, thinking: bool = False,
                 temperature: float = 0.2, timeout: float = 900):
        from openai import OpenAI

        self.base_url = base_url.rstrip("/")
        self.client = OpenAI(base_url=self.base_url, api_key=api_key, timeout=timeout)
        self.api_key = api_key
        info = self.client.models.list().data
        if not info:
            raise LLMError(f"no models served at {base_url}")
        m = next((x for x in info if x.id == model), info[0]) if model else info[0]
        self.model = m.id
        self.max_len = int(getattr(m, "max_model_len", None) or (m.model_extra or {}).get("max_model_len") or 8192)
        self.thinking, self.temperature = thinking, temperature
        self.last_usage = None

    @property
    def label(self):
        return f"{self.model} @ {self.base_url} ({'thinking' if self.thinking else 'no thinking'})"

    def _count(self, msgs):
        import httpx2 as httpx  # bundled with the openai SDK

        root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        try:
            r = httpx.post(f"{root}/tokenize", headers={"Authorization": f"Bearer {self.api_key}"}, timeout=30,
                           json={"model": self.model, "messages": msgs})
            r.raise_for_status()
            return int(r.json()["count"])
        except Exception:  # noqa: BLE001 - fall back to a conservative estimate
            return sum(len(str(m["content"])) for m in msgs) // 3 + 20 * len(msgs)

    def _fit(self, system, messages):
        msgs = [{"role": "system", "content": system}] + [
            {"role": m["role"], "content": _text(m["content"])} for m in messages]
        # Drop older attempt/feedback pairs (keep the first user prompt and the latest exchange).
        while len(msgs) > 4 and self._count(msgs) > self.max_len - 2500:
            del msgs[2:4]
        n = self._count(msgs)
        room = self.max_len - n - 32
        if room < 1500:
            raise LLMError(f"the prompt is {n} tokens; with the {self.max_len}-token context of {self.model} that "
                           f"leaves only {room} for the answer. Delete unused tools from the library or shorten the "
                           f"instruction.")
        return msgs, n, room

    def ask(self, system, messages, schema):
        msgs, n_prompt, room = self._fit(system, messages)
        r = self.client.chat.completions.create(
            model=self.model, messages=msgs, max_tokens=room, temperature=self.temperature,
            response_format={"type": "json_schema", "json_schema": {"name": "robot_program", "schema": schema}},
            extra_body={"chat_template_kwargs": {"enable_thinking": self.thinking}},
        )
        choice = r.choices[0]
        self.last_usage = {"prompt": r.usage.prompt_tokens, "completion": r.usage.completion_tokens}
        if choice.finish_reason == "length":
            raise LLMError(f"{self.model} ran out of room ({room} tokens after a {n_prompt}-token prompt)"
                           + (" while thinking; try with thinking off" if self.thinking else ""))
        text = choice.message.content or ""
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise LLMError(f"{self.model} returned invalid JSON: {e}: {text[:200]!r}") from e
        # Keep only the answer (not the reasoning) in the history: it is what the next turn needs.
        return data, {"role": "assistant", "content": text}


def make_llm(backend: str | None = None, *, effort: str = "medium", thinking: bool | None = None,
             claude_api_key: str | None = None):
    cfg = load_config()
    backend = backend or cfg["default"]
    if backend == "claude":
        return ClaudeLLM(effort=effort, api_key=claude_api_key)
    q = cfg["qwen"]
    if not q.get("base_url") or not q.get("api_key"):
        raise LLMError("Qwen backend not configured: set base_url and api_key in llm_config.json "
                       "(or CAP_LLM_BASE_URL / CAP_LLM_API_KEY)")
    return OpenAICompatLLM(q["base_url"], q["api_key"], q.get("model"),
                           thinking=q.get("thinking", False) if thinking is None else thinking)
