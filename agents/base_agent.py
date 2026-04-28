"""
agents/base_agent.py
---------------------
Abstract base class for all specialist and orchestrator agents.

Uses the Anthropic API with:
  - Prompt caching on the system prompt (cache_control: ephemeral)
    → ~75% cost reduction when the same agent analyses 74 stocks per rebalance
  - Structured JSON output enforced via the system prompt
  - Graceful fallback if Claude returns malformed JSON
"""

import json
import os
from abc import ABC, abstractmethod

import anthropic

# Read from environment — set with: export ANTHROPIC_API_KEY=sk-ant-...
_client = None


def get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "ANTHROPIC_API_KEY not set.\n"
                "Run: export ANTHROPIC_API_KEY=sk-ant-..."
            )
        _client = anthropic.Anthropic(api_key=api_key)
    return _client


CLAUDE_MODEL   = "claude-sonnet-4-6"
MAX_TOKENS     = 1024
TEMPERATURE    = 0.2  # Low temp → consistent, analytical responses


class BaseAgent(ABC):
    """
    All agents share the same call pattern:
        result = agent.analyze(context_dict)

    context_dict keys (all agents receive these):
        ticker      : str  — e.g. "GOOGL"
        timestamp   : str  — ISO datetime
        features    : dict — feature_name → float value

    Subclasses add domain-specific keys via _build_prompt().
    """

    def __init__(self, name: str, system_prompt: str):
        self.name          = name
        self.system_prompt = system_prompt

    def analyze(self, context: dict) -> dict:
        """
        Calls Claude with the specialist system prompt + context.
        Returns a dict with at minimum:
            signal      : int   (-1, 0, +1)
            confidence  : float (0.0–1.0)
            reasoning   : str
            key_factors : list[str]
        """
        client   = get_client()
        user_msg = self._build_prompt(context)

        # Prompt caching: system prompt is fixed per agent type, so after the
        # first call the cached version is reused for all subsequent stocks.
        # This cuts input-token cost by ~75% on a 74-stock rebalance sweep.
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            system=[
                {
                    "type": "text",
                    "text": self.system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[{"role": "user", "content": user_msg}],
        )

        raw = response.content[0].text.strip()

        # Strip markdown code fences if Claude wraps in ```json ... ```
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # Graceful fallback — neutral signal, preserve reasoning text
            return {
                "signal":      0,
                "confidence":  0.0,
                "reasoning":   raw[:500],
                "key_factors": [],
            }

    @abstractmethod
    def _build_prompt(self, context: dict) -> str:
        """Build the user-turn message from the context dict."""
