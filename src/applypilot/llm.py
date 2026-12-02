"""
Unified LLM client for ApplyPilot.

Auto-detects provider from environment:
  ANTHROPIC_API_KEY -> Anthropic Claude (default: claude-opus-5-5)
  GEMINI_API_KEY  -> Google Gemini (default: gemini-2.0-flash)
  OPENAI_API_KEY  -> OpenAI (default: gpt-4o-mini)
  LLM_URL         -> Local llama.cpp / Ollama compatible endpoint

LLM_MODEL env var overrides the model name for any provider.
(For Claude, ANTHROPIC_MODEL takes precedence, and LLM_MODEL is only used
if it names a Claude model.)
"""

import logging
import os
import threading
import time

import httpx

log = logging.getLogger(__name__)


class LLMFatalError(RuntimeError):
    """The LLM provider rejected the request in a way retrying won't fix.

    Raised for a bad/missing API key, exhausted credits, no access to the
    model, or an unknown model name. Pipeline stages catch this to stop
    immediately instead of failing every remaining job the same way.
    """


def is_fatal_llm_error(exc: BaseException) -> bool:
    """True if exc (or its cause) is an LLMFatalError."""
    while exc is not None:
        if isinstance(exc, LLMFatalError):
            return True
        exc = exc.__cause__ or exc.__context__
    return False

# ---------------------------------------------------------------------------
# Provider detection
# ---------------------------------------------------------------------------

_ANTHROPIC_PROVIDER = "anthropic"


def _detect_provider() -> tuple[str, str, str]:
    """Return (base_url, model, api_key) based on environment variables.

    Reads env at call time (not module import time) so that load_env() called
    in _bootstrap() is always visible here.
    """
    gemini_key = os.environ.get("GEMINI_API_KEY", "")
    openai_key = os.environ.get("OPENAI_API_KEY", "")
    local_url = os.environ.get("LLM_URL", "")
    model_override = os.environ.get("LLM_MODEL", "")

    anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if anthropic_key and not local_url:
        model = os.environ.get("ANTHROPIC_MODEL", "")
        if not model and model_override.startswith("claude"):
            model = model_override
        return (_ANTHROPIC_PROVIDER, model or "claude-opus-5-5", anthropic_key)

    if gemini_key and not local_url:
        return (
            "https://generativelanguage.googleapis.com/v1beta/openai",
            model_override or "gemini-2.0-flash",
            gemini_key,
        )

    if openai_key and not local_url:
        return (
            "https://api.openai.com/v1",
            model_override or "gpt-4o-mini",
            openai_key,
        )

    if local_url:
        return (
            local_url.rstrip("/"),
            model_override or "local-model",
            os.environ.get("LLM_API_KEY", ""),
        )

    raise RuntimeError(
        "No LLM provider configured. "
        "Set ANTHROPIC_API_KEY, GEMINI_API_KEY, OPENAI_API_KEY, or LLM_URL in your environment."
    )


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

_MAX_RETRIES = 5
_TIMEOUT = 120  # seconds

# Base wait on first 429/503 (doubles each retry, caps at 60s).
# Gemini free tier is 15 RPM = 4s minimum between requests; 10s gives headroom.
_RATE_LIMIT_BASE_WAIT = 10


_GEMINI_COMPAT_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"
_GEMINI_NATIVE_BASE = "https://generativelanguage.googleapis.com/v1beta"


class LLMClient:
    """Thin LLM client supporting OpenAI-compatible and native Gemini endpoints.

    For Gemini keys, starts on the OpenAI-compat layer. On a 403 (which
    happens with preview/experimental models not exposed via compat), it
    automatically switches to the native generateContent API and stays there
    for the lifetime of the process.
    """

    def __init__(self, base_url: str, model: str, api_key: str) -> None:
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self._client = httpx.Client(timeout=_TIMEOUT)
        # True once we've confirmed the native Gemini API works for this model
        self._use_native_gemini: bool = False
        self._is_gemini: bool = base_url.startswith(_GEMINI_COMPAT_BASE)

    # -- Native Gemini API --------------------------------------------------

    def _chat_native_gemini(
        self,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
    ) -> str:
        """Call the native Gemini generateContent API.

        Used automatically when the OpenAI-compat endpoint returns 403,
        which happens for preview/experimental models not exposed via compat.

        Converts OpenAI-style messages to Gemini's contents/systemInstruction
        format transparently.
        """
        contents: list[dict] = []
        system_parts: list[dict] = []

        for msg in messages:
            role = msg["role"]
            text = msg.get("content", "")
            if role == "system":
                system_parts.append({"text": text})
            elif role == "user":
                contents.append({"role": "user", "parts": [{"text": text}]})
            elif role == "assistant":
                # Gemini uses "model" instead of "assistant"
                contents.append({"role": "model", "parts": [{"text": text}]})

        payload: dict = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}

        url = f"{_GEMINI_NATIVE_BASE}/models/{self.model}:generateContent"
        resp = self._client.post(
            url,
            json=payload,
            headers={"Content-Type": "application/json"},
            params={"key": self.api_key},
        )
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]

    # -- OpenAI-compat API --------------------------------------------------

    def _chat_compat(
        self,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
    ) -> str:
        """Call the OpenAI-compatible endpoint."""
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        resp = self._client.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers=headers,
        )

        # 403 on Gemini compat = model not available on compat layer.
        # Raise a specific sentinel so chat() can switch to native API.
        if resp.status_code == 403 and self._is_gemini:
            raise _GeminiCompatForbidden(resp)

        return self._handle_compat_response(resp)

    @staticmethod
    def _handle_compat_response(resp: httpx.Response) -> str:
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    # -- public API ---------------------------------------------------------

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> str:
        """Send a chat completion request and return the assistant message text."""
        # Qwen3 optimization: prepend /no_think to skip chain-of-thought
        # reasoning, saving tokens on structured extraction tasks.
        if "qwen" in self.model.lower() and messages:
            first = messages[0]
            if first.get("role") == "user" and not first["content"].startswith("/no_think"):
                messages = [{"role": first["role"], "content": f"/no_think\n{first['content']}"}] + messages[1:]

        for attempt in range(_MAX_RETRIES):
            try:
                # Route to native Gemini if we've already confirmed it's needed
                if self._use_native_gemini:
                    return self._chat_native_gemini(messages, temperature, max_tokens)

                return self._chat_compat(messages, temperature, max_tokens)

            except _GeminiCompatForbidden as exc:
                # Model not available on OpenAI-compat layer — switch to native.
                log.warning(
                    "Gemini compat endpoint returned 403 for model '%s'. "
                    "Switching to native generateContent API. "
                    "(Preview/experimental models are often compat-only on native.)",
                    self.model,
                )
                self._use_native_gemini = True
                # Retry immediately with native — don't count as a rate-limit wait
                try:
                    return self._chat_native_gemini(messages, temperature, max_tokens)
                except httpx.HTTPStatusError as native_exc:
                    raise RuntimeError(
                        f"Both Gemini endpoints failed. Compat: 403 Forbidden. "
                        f"Native: {native_exc.response.status_code} — "
                        f"{native_exc.response.text[:200]}"
                    ) from native_exc

            except httpx.HTTPStatusError as exc:
                resp = exc.response
                if resp.status_code in (401, 403):
                    raise LLMFatalError(
                        f"LLM provider rejected the API key or model '{self.model}' "
                        f"(HTTP {resp.status_code}): {resp.text[:200]}"
                    ) from exc
                if resp.status_code in (429, 500, 502, 503, 529) and attempt < _MAX_RETRIES - 1:
                    # Respect Retry-After header if provided (Gemini sends this).
                    retry_after = (
                        resp.headers.get("Retry-After")
                        or resp.headers.get("X-RateLimit-Reset-Requests")
                    )
                    if retry_after:
                        try:
                            wait = min(float(retry_after), 300)
                        except (ValueError, TypeError):
                            wait = min(_RATE_LIMIT_BASE_WAIT * (2 ** attempt), 60)
                    else:
                        wait = min(_RATE_LIMIT_BASE_WAIT * (2 ** attempt), 60)

                    log.warning(
                        "LLM rate limited (HTTP %s). Waiting %ds before retry %d/%d. "
                        "Tip: Gemini free tier = 15 RPM. Consider a paid account "
                        "or switching to a local model.",
                        resp.status_code, wait, attempt + 1, _MAX_RETRIES,
                    )
                    time.sleep(wait)
                    continue
                raise

            except (httpx.TimeoutException, httpx.TransportError):
                if attempt < _MAX_RETRIES - 1:
                    wait = min(_RATE_LIMIT_BASE_WAIT * (2 ** attempt), 60)
                    log.warning(
                        "LLM request timed out or connection failed, retrying in %ds (attempt %d/%d)",
                        wait, attempt + 1, _MAX_RETRIES,
                    )
                    time.sleep(wait)
                    continue
                raise

        raise RuntimeError("LLM request failed after all retries")

    def ask(self, prompt: str, **kwargs) -> str:
        """Convenience: single user prompt -> assistant response."""
        return self.chat([{"role": "user", "content": prompt}], **kwargs)

    def close(self) -> None:
        self._client.close()


class _GeminiCompatForbidden(Exception):
    """Sentinel: Gemini OpenAI-compat returned 403. Switch to native API."""
    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        super().__init__(f"Gemini compat 403: {response.text[:200]}")


# ---------------------------------------------------------------------------
# Anthropic Claude client
# ---------------------------------------------------------------------------

# Models that support server-side refusal fallbacks.
_FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}

# Thinking tokens count against max_tokens, so the callers' small limits
# need a floor.
_ANTHROPIC_MIN_MAX_TOKENS = 16000


class AnthropicLLMClient:
    """Claude client exposing the same chat()/ask() interface as LLMClient."""

    def __init__(self, model: str, api_key: str) -> None:
        import anthropic

        self.model = model
        self._anthropic = anthropic
        from applypilot.tracing import wrap_client

        self._client = wrap_client(
            anthropic.Anthropic(api_key=api_key, max_retries=_MAX_RETRIES, timeout=300)
        )
        self.effort = os.environ.get("LLM_EFFORT", "").strip().lower() or None

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.0,  # accepted for interface compatibility; not sent
        max_tokens: int = 4096,
    ) -> str:
        """Send messages to Claude and return the response text."""
        system_parts = [m["content"] for m in messages if m["role"] == "system"]
        convo = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
            if m["role"] in ("user", "assistant")
        ]

        params: dict = {
            "model": self.model,
            "max_tokens": max(max_tokens, _ANTHROPIC_MIN_MAX_TOKENS),
            "messages": convo,
        }
        if system_parts:
            params["system"] = "\n\n".join(system_parts)
        if self.effort:
            params["output_config"] = {"effort": self.effort}

        anthropic = self._anthropic
        try:
            if self.model in _FALLBACK_MODELS:
                response = self._client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default",
                    **params,
                )
            else:
                response = self._client.messages.create(**params)
        except anthropic.AuthenticationError as e:
            raise LLMFatalError(f"Anthropic API key was rejected: {e.message}") from e
        except anthropic.PermissionDeniedError as e:
            raise LLMFatalError(f"Anthropic API key lacks permission for '{self.model}': {e.message}") from e
        except anthropic.NotFoundError as e:
            raise LLMFatalError(f"Claude model '{self.model}' not found: {e.message}") from e
        except anthropic.BadRequestError as e:
            # Out of credits arrives as a 400; other 400s are per-request problems.
            if "credit balance" in str(e).lower() or "billing" in str(e).lower():
                raise LLMFatalError(f"Anthropic account is out of credits: {e.message}") from e
            raise
        # Rate limits and 5xx were already retried by the SDK.

        if response.stop_reason == "refusal":
            raise RuntimeError(f"Claude declined the request (request id {response._request_id})")

        text = "".join(b.text for b in response.content if b.type == "text")
        if response.stop_reason == "max_tokens":
            log.warning("Claude response hit max_tokens; output may be truncated.")
        return text

    def ask(self, prompt: str, **kwargs) -> str:
        """Convenience: single user prompt -> assistant response."""
        return self.chat([{"role": "user", "content": prompt}], **kwargs)

    def close(self) -> None:
        self._client.close()


def is_llm_api_error(exc: BaseException) -> bool:
    """True if exc came from the LLM provider/network rather than from the job.

    Rate limits, outages, bad keys and dropped connections say nothing about
    the job being processed, so stages must not count them as a failed
    attempt for that job.
    """
    seen = 0
    while exc is not None and seen < 5:
        if isinstance(exc, (LLMFatalError, httpx.HTTPError)):
            return True
        mod = type(exc).__module__ or ""
        if mod.startswith("anthropic") and "Error" in type(exc).__name__:
            return True
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return False


def default_llm_workers() -> int:
    """How many LLM requests to run in parallel for batch stages.

    APPLYPILOT_LLM_WORKERS overrides. Claude handles a few concurrent requests
    comfortably (the SDK backs off on 429); Gemini's free tier (15 requests a
    minute) and local models are kept sequential.
    """
    override = os.environ.get("APPLYPILOT_LLM_WORKERS", "").strip()
    if override.isdigit() and int(override) > 0:
        return int(override)
    try:
        return 4 if _detect_provider()[0] == _ANTHROPIC_PROVIDER else 1
    except RuntimeError:
        return 1


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_instance: LLMClient | AnthropicLLMClient | None = None
_instance_lock = threading.Lock()


def get_client() -> LLMClient | AnthropicLLMClient:
    """Return (or create) the module-level LLMClient singleton."""
    global _instance
    with _instance_lock:
        return _get_client_locked()


def _get_client_locked() -> LLMClient | AnthropicLLMClient:
    global _instance
    if _instance is None:
        base_url, model, api_key = _detect_provider()
        log.info("LLM provider: %s  model: %s", base_url, model)
        if base_url == _ANTHROPIC_PROVIDER:
            _instance = AnthropicLLMClient(model, api_key)
        else:
            _instance = LLMClient(base_url, model, api_key)
    return _instance
