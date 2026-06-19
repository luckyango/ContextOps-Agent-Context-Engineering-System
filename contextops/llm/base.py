"""Minimal LLM client protocol for context intelligence modules."""

from __future__ import annotations

from typing import Protocol


class LLMClient(Protocol):
    """Client capable of returning structured JSON-like text."""

    def complete(self, prompt: str) -> str:
        """Return a model response for the given prompt."""

