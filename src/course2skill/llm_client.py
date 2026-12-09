"""Optional OpenAI-compatible chat completions over curated public coaching prompts."""

import re

import httpx

from .comm_coach import AUTHORIZATION_NOTICE, coach


class LLMClient:
    """Omit base_url for deterministic offline rehearsal. Supply a provider's model ID."""

    def __init__(self, *, base_url: str | None = None, model: str | None = None,
                 api_key: str | None = None, transport=None):
        if base_url and not model:
            raise ValueError("A provider model ID is required for online generation")
        self.base_url = base_url
        self.model = model
        self._key = api_key
        self._transport = transport

    def follow_up(self, template: str, **preferences) -> str:
        practice = coach(template, **preferences)
        if self.base_url is None:
            return practice["follow_up"]
        headers = {"Authorization": f"Bearer {self._key}"} if self._key else {}
        # Only the universal public prompt and validated style settings leave the process.
        payload = {"model": self.model, "messages": [
            {"role": "system", "content": "Ask one short Socratic follow-up in English."},
            {"role": "user", "content": (
                f"{practice['task']} {practice['follow_up']} "
                f"Use a {practice['directness']}, {practice['formality']} style.")}]}
        with httpx.Client(transport=self._transport, timeout=20) as client:
            result = client.post(self.base_url.rstrip("/") + "/chat/completions",
                                 json=payload, headers=headers)
            result.raise_for_status()
            answer = result.json()["choices"][0]["message"]["content"]
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Provider returned an empty coaching response")
        if re.search(r"\b(CPT|OPT|work authorization)\b", answer, re.IGNORECASE):
            answer = answer.rstrip() + " " + AUTHORIZATION_NOTICE
        return answer
