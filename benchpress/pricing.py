"""Static local token-cost estimator (strictly zero network calls)."""

from __future__ import annotations

# Rates in USD per 1,000,000 tokens: (input_rate, output_rate)
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    # OpenAI
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "o3-mini": (1.10, 4.40),
    "o4-mini": (1.10, 4.40),
    # Anthropic (ready for Phase 2)
    "claude-3-5-haiku": (0.80, 4.00),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-7-sonnet": (3.00, 15.00),
    "claude-sonnet-4": (3.00, 15.00),
    "claude-haiku-4": (0.80, 4.00),
    # Gemini (ready for Phase 2)
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
}


def estimate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    provider: str = "",
) -> float | None:
    """Estimate request cost in USD using local static pricing tables.

    Returns 0.0 for local Ollama models, a float for known models (exact or prefix match),
    or None when the model is not in the local table.
    """
    if provider.lower() == "ollama":
        return 0.0

    normalized = model.lower().strip()
    rates = _MODEL_PRICING_PER_1M.get(normalized)
    if rates is None:
        # Match longest known prefix (handles dated snapshots like gpt-4o-mini-2024-07-18).
        for prefix in sorted(_MODEL_PRICING_PER_1M, key=len, reverse=True):
            if normalized.startswith(prefix):
                rates = _MODEL_PRICING_PER_1M[prefix]
                break

    if rates is None:
        return None

    in_rate, out_rate = rates
    cost = (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0
    return round(cost, 8)
