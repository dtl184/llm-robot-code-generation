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


# Message content is a string or a list of parts. Besides backend-native blocks, the planner uses two neutral
# parts that each backend converts: {"type": "text", "text": ...} and
# {"type": "image", "png": <base64>, "width": w, "height": h, "caption": ...}.

def image_part(png_b64: str, width: int, height: int, caption: str = "", smaller: list | None = None) -> dict:
    """smaller: optional fallbacks [{png, width, height}], largest first, used when context is tight."""
    return {"type": "image", "png": png_b64, "width": width, "height": height, "caption": caption,
            "smaller": smaller or []}


def _text(content) -> str:
    """Message content as plain text (Claude replies are lists of content blocks; keep only their text;
    images become a short placeholder)."""
    if isinstance(content, str):
        return content
    parts = []
    for b in content:
        if isinstance(b, dict) and b.get("type") == "image":
            parts.append("[image omitted to save context: " + (b.get("caption") or "keyframes") + "]")
        else:
            parts.append(getattr(b, "text", None) or (b.get("text") if isinstance(b, dict) else None))
    return "\n".join(p for p in parts if p)


def _has_image(content) -> bool:
    return isinstance(content, list) and any(isinstance(b, dict) and b.get("type") == "image" for b in content)


def _to_claude(messages):
    out = []
    for m in messages:
        c = m["content"]
        if isinstance(c, list) and any(isinstance(b, dict) and b.get("type") in ("image", "text") for b in c):
            c = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b["png"]}}
                 if isinstance(b, dict) and b.get("type") == "image" else b for b in c]
        out.append({"role": m["role"], "content": c})
    return out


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
            messages=_to_claude(messages),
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

    @staticmethod
    def _image_tokens(img):
        # Qwen-VL: ~one token per 32x32 pixels (measured: a 512x256 image costs ~152 tokens incl. markers).
        return int(img["width"] * img["height"] / 1024 * 1.1) + 32

    def _fit(self, system, messages):
        """Returns (messages for the API, prompt tokens, room for the answer). Only one image is sent (the server
        accepts one per prompt): the newest message's, or else the first message's (an image of the scene). The
        image is sent at the largest size that still leaves room for a full answer (about as long as the previous
        one), or dropped."""
        self.last_note = None
        at = (len(messages) - 1 if messages and _has_image(messages[-1]["content"]) else
              0 if messages and _has_image(messages[0]["content"]) else None)
        image = messages[at]["content"] if at is not None else None
        msgs = [{"role": "system", "content": system}] + [
            {"role": m["role"], "content": _text(m["content"])} for m in messages]
        img = next((b for b in image if b.get("type") == "image"), None) if image else None
        variants = ([img] + list(img.get("smaller", []))) if img else []
        # Room the answer needs: a rewrite of the previous answer, plus some slack.
        prev = next((m for m in reversed(msgs) if m["role"] == "assistant"), None)
        # (Revisions list only changed tools, so assume about 60% of the previous answer.)
        need = max(1500, int(self._count([prev]) * 0.6) + 300) if prev else 1500
        # Drop older attempt/feedback pairs (keep the first user prompt and the latest exchange).
        smallest = self._image_tokens(variants[-1]) if variants else 0
        while len(msgs) > 4 and self._count(msgs) + smallest > self.max_len - max(2500, need):
            del msgs[2:4]
        n_text = self._count(msgs)
        chosen = next((v for v in variants if self.max_len - n_text - self._image_tokens(v) - 32 >= need), None)
        if img is not None and chosen is None:
            self.last_note = (f"{img.get('caption') or 'image'} dropped: with it the answer would have under {need} tokens "
                              f"(prompt text is {n_text} of {self.max_len})")
            image = None
        elif img is not None and chosen is not img:
            self.last_note = f"{img.get('caption') or 'image'} sent at reduced size ({chosen['width']}x{chosen['height']}) to fit"
        n = n_text + (self._image_tokens(chosen) if image is not None else 0)
        room = self.max_len - n - 32
        if room < 1500:
            raise LLMError(f"the prompt is {n} tokens; with the {self.max_len}-token context of {self.model} that "
                           f"leaves only {room} for the answer. Delete unused tools from the library or shorten the "
                           f"instruction.")
        if image is not None:
            # the newest message is msgs[-1]; the first is msgs[1] (after the system message, never dropped)
            msgs[-1 if at == len(messages) - 1 else 1]["content"] = [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + chosen["png"]}}
                if b.get("type") == "image" else {"type": "text", "text": b["text"]} for b in image]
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
