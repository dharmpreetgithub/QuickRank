"""Optional LLM planner behind a provider-independent interface.

The LLM's only job is understanding the message: it returns a Plan (intent + constraints) as JSON, which is
validated against the same schema the rule planner produces. Products, prices, stock and the cart still go
through the tools, and replies are still built from tool results, so the model cannot invent a product.

    QR_LLM_PROVIDER = anthropic | openai          # unset: rules only (the default; no network, no cost)
    QR_LLM_MODEL    = e.g. claude-haiku-4-5, or any model an OpenAI-compatible server offers
    QR_LLM_BASE_URL = for openai-compatible servers (Groq, OpenRouter, a local llama.cpp/Ollama server)
    QR_LLM_API_KEY  = the provider's key (never logged)

Reliability: a per-call timeout, one retry with the validation error fed back, then the rule planner.
Results are cached per (message, state), and token usage is reported per turn.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from typing import Protocol

from pydantic import ValidationError

from quickrank.assistant.knowledge import MEALS, RECIPES
from quickrank.assistant.planner import Plan, RulePlanner
from quickrank.assistant.understanding import INTENTS


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    name: str

    def complete(self, system: str, user: str, *, max_tokens: int, timeout: float) -> tuple[str, dict]:
        """Return (text, {"tokens_in": int, "tokens_out": int})."""


def _post(url: str, body: dict, headers: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json",
                                                                                **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise LLMError(f"HTTP {e.code}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise LLMError(f"unreachable: {type(e).__name__}") from None


class AnthropicClient:
    name = "anthropic"

    def __init__(self, model: str, api_key: str, base_url: str = "https://api.anthropic.com"):
        self.model, self._key, self.base = model, api_key, base_url.rstrip("/")

    def complete(self, system, user, *, max_tokens, timeout):
        r = _post(f"{self.base}/v1/messages", {"model": self.model, "max_tokens": max_tokens, "system": system,
                                                 "messages": [{"role": "user", "content": user}]},
                  {"x-api-key": self._key, "anthropic-version": "2023-06-01"}, timeout)
        text = "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")
        u = r.get("usage", {})
        return text, {"tokens_in": u.get("input_tokens", 0), "tokens_out": u.get("output_tokens", 0)}


class OpenAICompatibleClient:
    name = "openai"

    def __init__(self, model: str, api_key: str, base_url: str):
        self.model, self._key, self.base = model, api_key, base_url.rstrip("/")

    def complete(self, system, user, *, max_tokens, timeout):
        r = _post(f"{self.base}/chat/completions",
                  {"model": self.model, "max_tokens": max_tokens, "temperature": 0,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
                  {"authorization": f"Bearer {self._key}"}, timeout)
        text = r["choices"][0]["message"]["content"]
        u = r.get("usage", {})
        return text, {"tokens_in": u.get("prompt_tokens", 0), "tokens_out": u.get("completion_tokens", 0)}


def client_from_env(env=os.environ) -> LLMClient | None:
    provider = env.get("QR_LLM_PROVIDER", "").strip().lower()
    key = env.get("QR_LLM_API_KEY", "")
    if not provider:
        return None
    if not key and provider != "openai":
        raise LLMError("QR_LLM_API_KEY is not set")
    if provider == "anthropic":
        return AnthropicClient(env.get("QR_LLM_MODEL", "claude-haiku-4-5"), key)
    if provider == "openai":
        base = env.get("QR_LLM_BASE_URL")
        if not base:
            raise LLMError("QR_LLM_BASE_URL is required for an OpenAI-compatible provider")
        return OpenAICompatibleClient(env.get("QR_LLM_MODEL", ""), key, base)
    raise LLMError(f"unknown QR_LLM_PROVIDER {provider!r}")


SYSTEM = """You turn one message to a grocery shopping assistant into a JSON plan. Output only JSON.
Fields: intent (one of {intents}), query (words to search the catalogue for, in English, no budget words),
max_price (per item, Rs), budget (total, Rs, for baskets/recipes), people, veg (true/false/null), qty, k,
sort (relevance|price_asc|price_desc|unit_price), types (product type keys from the list), meal (one of
{meals} or null), recipe (one of {recipes} or null), refs (0-based positions in last_products the message
points at; -1 = last; [-99] = all), refers_to_previous (bool), unsupported (attributes asked about that the
catalogue lacks: nutrition, protein, calories, healthy, ratings, ingredients lists...).
Rules: never name products or prices; Hindi/Hinglish words map to English (doodh=milk, chawal=rice,
"200 ke andar"=under 200); "yes/haan" with a pending confirmation is intent confirm.
Product type keys: {types}"""


class LLMPlanner:
    def __init__(self, client: LLMClient, rules: RulePlanner, *, timeout: float = 8.0, retries: int = 1,
                 max_tokens: int = 300, cache_size: int = 256, price_per_mtok: tuple[float, float] = (0.0, 0.0)):
        self.client, self.rules = client, rules
        self.timeout, self.retries, self.max_tokens = timeout, retries, max_tokens
        self.price = price_per_mtok
        self.name = f"llm:{client.name}"
        self._cache: OrderedDict[str, tuple[Plan, dict]] = OrderedDict()
        self._cache_size = cache_size
        self.system = SYSTEM.format(intents=", ".join(INTENTS), meals=", ".join(MEALS), recipes=", ".join(RECIPES),
                                    types=", ".join(sorted(rules.type_keys)))

    def plan(self, text: str, state: dict | None = None) -> tuple[Plan, dict]:
        state = state or {}
        key = hashlib.sha256(json.dumps([text, state], sort_keys=True, default=str).encode()).hexdigest()
        if key in self._cache:
            self._cache.move_to_end(key)
            plan, usage = self._cache[key]
            return plan, {**usage, "cached": True}
        user = json.dumps({"message": text, "last_products": state.get("last_products", []),
                           "pending_confirmation": state.get("pending_confirmation", False)}, ensure_ascii=False)
        usage = {"tokens_in": 0, "tokens_out": 0, "attempts": 0, "fallback": None}
        t0 = time.perf_counter()
        error = None
        for _ in range(1 + self.retries):
            usage["attempts"] += 1
            prompt = user if error is None else user + f"\nYour previous answer was invalid: {error}. Reply with valid JSON only."
            try:
                out, u = self.client.complete(self.system, prompt, max_tokens=self.max_tokens, timeout=self.timeout)
            except LLMError as e:
                error, usage["fallback"] = str(e), "llm_unavailable"
                break                                   # transport errors: don't spend a retry, fall back now
            usage["tokens_in"] += u.get("tokens_in", 0)
            usage["tokens_out"] += u.get("tokens_out", 0)
            try:
                plan = self._parse(out)
                usage["llm_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
                usage["cost_usd"] = round(usage["tokens_in"] * self.price[0] / 1e6 + usage["tokens_out"] * self.price[1] / 1e6, 6)
                self._remember(key, plan, usage)
                return plan, usage
            except (ValueError, ValidationError) as e:
                error, usage["fallback"] = str(e).splitlines()[0][:200], "invalid_output"
        plan, _ = self.rules.plan(text, state)
        usage.update(error=error, llm_ms=round((time.perf_counter() - t0) * 1e3, 1), cost_usd=round(
            usage["tokens_in"] * self.price[0] / 1e6 + usage["tokens_out"] * self.price[1] / 1e6, 6))
        return plan, usage

    def _parse(self, out: str) -> Plan:
        m = re.search(r"\{.*\}", out, re.S)
        if not m:
            raise ValueError("no JSON object in the reply")
        data = json.loads(m.group(0))
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        data["types"] = [t for t in data.get("types") or [] if t in self.rules.type_keys]
        data["planner"] = self.name
        return Plan.model_validate(data)

    def _remember(self, key, plan, usage):
        self._cache[key] = (plan, usage)
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
