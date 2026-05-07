import json
from urllib import error, request

from app.core.config import LLMSettings


class LLMService:
    def __init__(self, settings: LLMSettings | None = None):
        self.settings = settings or LLMSettings.from_env()

    def _chat_completions_url(self, base_url: str) -> str:
        normalized = base_url.rstrip("/")
        if normalized.endswith("/chat/completions"):
            return normalized
        return f"{normalized}/chat/completions"

    def _fallback_text(self, prompt: str) -> str:
        if "Return JSON" in prompt:
            return json.dumps({"english": "", "native": ""})
        return "I could not reach the configured LLM provider, so this is a local fallback response."

    def generate(self, prompt: str) -> str:
        settings = self.settings

        if not settings.base_url or not settings.model_name:
            return self._fallback_text(prompt)

        payload = json.dumps(
            {
                "model": settings.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            }
        ).encode("utf-8")

        headers = {
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        }
        if settings.api_key:
            headers["Authorization"] = f"Bearer {settings.api_key}"

        req = request.Request(
            self._chat_completions_url(settings.base_url),
            data=payload,
            headers=headers,
            method="POST",
        )

        try:
            with request.urlopen(req, timeout=settings.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (error.URLError, error.HTTPError, TimeoutError, json.JSONDecodeError):
            return self._fallback_text(prompt)

        try:
            return body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            return self._fallback_text(prompt)

    def answer(
        self,
        query: str,
        context: list[str] | str,
    ) -> str:
        if isinstance(context, list):
            context_text = "\n\n".join(context) if context else "No relevant context found."
        else:
            context_text = context or "No relevant context found."

        if context_text == "No relevant context found.":
            return "No relevant context found for the query yet."

        prompt = f"""
Answer the question based on context.

Context:
{context_text}

Question:
{query}
"""
        return self.generate(prompt)
