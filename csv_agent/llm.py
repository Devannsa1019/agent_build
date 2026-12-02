"""Model backends. The only provider-specific code in the project lives here.

Each backend keeps the conversation in its provider's own format and exposes
the same four methods to the agent loop:

  start(user_text)            first user message
  call() -> ModelTurn         send the conversation, append the reply, return it normalised
  add_tool_results(results)   results = [(ToolCall, output, is_error), ...]
  add_user_text(text)         e.g. the harness's "please submit" reminder

The loop, tools, rules, logger and grader never see a provider type, so swapping
models changes nothing else.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict
    native_id: bool = True     # False when the provider gave no id and we made one up


@dataclass
class ModelTurn:
    model: str                 # the model that actually answered
    stop_reason: str           # tool_use | end_turn | max_tokens | refusal | <provider reason>
    thinking: list[str]        # reasoning summaries (empty if the provider gives none)
    text: list[str]
    tool_calls: list[ToolCall]
    usage: dict                # input, output, cache_read, cache_write (tokens)


def _jsonable(value):
    return json.loads(json.dumps(value, default=str))


class QuotaExhausted(Exception):
    """The provider's quota is used up for longer than is worth waiting (e.g. a daily cap).

    Raised instead of retrying: on a daily cap every retry just burns time, and
    possibly more quota, for a request that cannot succeed until the reset.
    """

    def __init__(self, message: str, retry_after_s: float):
        super().__init__(message)
        self.retry_after_s = retry_after_s


def _retry_delay_s(details) -> float | None:
    """Find a google.rpc.RetryInfo 'retryDelay' (e.g. '79530s') anywhere in an error body."""
    if isinstance(details, dict):
        value = details.get("retryDelay")
        if isinstance(value, str) and value.endswith("s"):
            try:
                return float(value[:-1])
            except ValueError:
                pass
        details = list(details.values())
    if isinstance(details, list):
        for item in details:
            found = _retry_delay_s(item)
            if found is not None:
                return found
    return None


def _hours(seconds: float) -> str:
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.0f} min"


# --------------------------------------------------------------------- Gemini

class GeminiBackend:
    """Google Gemini through the google-genai SDK. Key: GEMINI_API_KEY or GOOGLE_API_KEY."""

    provider = "gemini"
    RETRY_CODES = {429, 500, 503}           # rate limited / temporarily unavailable
    RETRY_WAITS_S = [15, 30, 60, 60, 60]    # waits between our 6 attempts
    MAX_WAIT_S = 120                        # provider asks for longer -> stop, don't retry

    def __init__(self, model: str, effort: str, system: str, tools: list[dict]):
        import httpx2
        from google import genai
        from google.genai import errors, types

        if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
            raise RuntimeError("Set GEMINI_API_KEY (get one free at aistudio.google.com/apikey).")
        self.types, self.errors = types, errors
        # dropped connections, timeouts: temporary, so retried like a 503
        self.network_errors = (httpx2.TransportError,)
        self.api_errors = (errors.APIError, *self.network_errors)
        # attempts=1 turns off the SDK's own hidden retries: every retry is ours, so every
        # retry is logged, and none quietly spends the free tier's daily request quota
        self.client = genai.Client(http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=1)))
        self.model = model
        decls = [
            types.FunctionDeclaration(
                name=t["name"], description=t["description"],
                **({"parameters_json_schema": t["parameters"]} if t["parameters"] else {}),
            )
            for t in tools
        ]
        level = "XHIGH" if effort == "max" else effort.upper()
        self.config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=decls)],
            # we run the tools ourselves, so the harness can check and log every call
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            thinking_config=types.ThinkingConfig(include_thoughts=True, thinking_level=level),
            max_output_tokens=16000,
        )
        self.contents: list = []
        self._n = 0
        # called with a message before each retry wait, so the wait is logged as it starts
        self.on_retry = lambda message: None

    def start(self, user_text: str) -> None:
        self.contents = [self.types.Content(role="user",
                                            parts=[self.types.Part.from_text(text=user_text)])]

    def _generate(self):
        total = len(self.RETRY_WAITS_S) + 1
        for attempt, wait in enumerate([*self.RETRY_WAITS_S, None], start=1):
            try:
                return self.client.models.generate_content(
                    model=self.model, contents=self.contents, config=self.config)
            except self.errors.APIError as e:
                if e.code not in self.RETRY_CODES:
                    raise
                message = str(e.message or "")
                asked = _retry_delay_s(e.details)
                if asked is not None and asked > self.MAX_WAIT_S:
                    # e.g. the free tier's requests-per-day cap: no retry can succeed today
                    quota = re.search(r"Quota exceeded for metric: [^\n]*", message)
                    raise QuotaExhausted(
                        f"HTTP {e.code} {e.status}: "
                        f"{quota.group(0) if quota else message[:200]}; "
                        f"provider says retry in {_hours(asked)}", asked) from e
                if wait is None:
                    raise
                if asked is not None:
                    wait = max(wait, int(asked) + 1)  # honour a short delay the provider asks for
                reason = f"HTTP {e.code} {e.status} ({message[:120]})"
            except self.network_errors as e:
                if wait is None:
                    raise
                reason = f"network error {type(e).__name__}: {e}"
            self.on_retry(f"attempt {attempt} of {total} failed: {reason}; waiting {wait}s")
            time.sleep(wait)

    def call(self) -> ModelTurn:
        resp = self._generate()
        u = resp.usage_metadata
        prompt = (u.prompt_token_count or 0) if u else 0
        cached = (u.cached_content_token_count or 0) if u else 0
        usage = {
            "input": prompt - cached,
            # thinking tokens are billed as output
            "output": ((u.candidates_token_count or 0) + (u.thoughts_token_count or 0)) if u else 0,
            "cache_read": cached,
            "cache_write": 0,
        }
        model = getattr(resp, "model_version", None) or self.model
        if not resp.candidates:  # the prompt itself was blocked
            reason = getattr(resp.prompt_feedback, "block_reason", None)
            return ModelTurn(model, "refusal", [], [f"prompt blocked: {reason}"], [], usage)

        cand = resp.candidates[0]
        parts = (cand.content.parts or []) if cand.content else []
        thinking, text, calls = [], [], []
        for p in parts:
            if p.function_call:
                self._n += 1
                fc = p.function_call
                calls.append(ToolCall(fc.id or f"call_{self._n}", fc.name, dict(fc.args or {}),
                                      native_id=bool(fc.id)))
            elif p.text:
                (thinking if p.thought else text).append(p.text)
        if cand.content:
            # append the reply unchanged: it carries thought signatures Gemini needs back
            self.contents.append(cand.content)
        finish = cand.finish_reason.name if cand.finish_reason else "STOP"
        refusal = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION"}
        if calls:
            stop = "tool_use"
        elif finish == "STOP":
            stop = "end_turn"
        elif finish == "MAX_TOKENS":
            stop = "max_tokens"
        elif finish in refusal:
            stop = "refusal"
        else:
            stop = finish.lower()  # e.g. malformed_function_call; the loop nudges the model
        return ModelTurn(model, stop, thinking, text, calls, usage)

    def add_tool_results(self, results) -> None:
        parts = []
        for call, output, is_error in results:
            response = {"error": output} if is_error else {"result": _jsonable(output)}
            fr = self.types.FunctionResponse(name=call.name, response=response,
                                             **({"id": call.id} if call.native_id else {}))
            parts.append(self.types.Part(function_response=fr))
        self.contents.append(self.types.Content(role="user", parts=parts))

    def add_user_text(self, text: str) -> None:
        self.contents.append(self.types.Content(role="user",
                                                parts=[self.types.Part.from_text(text=text)]))


# ------------------------------------------------------------------ Anthropic

class AnthropicBackend:
    """Claude through the anthropic SDK. Key: ANTHROPIC_API_KEY (needs paid API credits)."""

    provider = "anthropic"

    def __init__(self, model: str, effort: str, system: str, tools: list[dict]):
        import anthropic

        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("Set ANTHROPIC_API_KEY.")
        self.api_errors = (anthropic.APIError,)
        self.client = anthropic.Anthropic()
        self.model, self.effort, self.system = model, effort, system
        self.tools = [
            {
                "name": t["name"], "description": t["description"], "strict": True,
                "input_schema": {**(t["parameters"] or {"type": "object", "properties": {},
                                                         "required": []}),
                                 "additionalProperties": False},
            }
            for t in tools
        ]
        self.messages: list[dict] = []
        self.on_retry = lambda message: None  # the anthropic SDK retries internally

    def start(self, user_text: str) -> None:
        self.messages = [{"role": "user", "content": user_text}]

    def call(self) -> ModelTurn:
        resp = self.client.beta.messages.create(
            model=self.model, max_tokens=16000, system=self.system, tools=self.tools,
            messages=self.messages,
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        )
        self.messages.append({"role": "assistant", "content": resp.content})
        u = resp.usage
        usage = {"input": u.input_tokens or 0, "output": u.output_tokens or 0,
                 "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
                 "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0}
        text = [b.text for b in resp.content if b.type == "text"]
        if resp.stop_reason == "refusal":
            text.append(f"refusal: {resp.stop_details}")
        return ModelTurn(
            resp.model, resp.stop_reason,
            [b.thinking for b in resp.content if b.type == "thinking"], text,
            [ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use"],
            usage,
        )

    def add_tool_results(self, results) -> None:
        self.messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call.id, "is_error": is_error,
             "content": output if isinstance(output, str) else json.dumps(output, default=str)}
            for call, output, is_error in results
        ]})

    def add_user_text(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})


BACKENDS = {"gemini": GeminiBackend, "anthropic": AnthropicBackend}
DEFAULT_MODELS = {"gemini": "gemini-3.8-flash", "anthropic": "claude-opus-5-5"}
