"""Model pricing tables and token cost tracking."""

from __future__ import annotations

from coder_agent.providers.registry import DEFAULT_REGISTRY, MODEL_PRICING
from coder_agent.types import TokenUsage


def calculate_cost(provider: str, model: str, usage: TokenUsage) -> float:
    """Calculate the estimated USD cost based on token usage and model pricing."""
    rates = DEFAULT_REGISTRY.get_pricing(provider, model)
    input_cost = (usage.input_tokens / 1_000_000.0) * rates[0]
    output_cost = (usage.output_tokens / 1_000_000.0) * rates[1]
    return input_cost + output_cost


def format_cost(cost: float) -> str:
    """Format USD cost nicely."""
    if cost == 0.0:
        return "$0.00"
    if cost < 0.01:
        return f"${cost:.4f}"
    return f"${cost:.2f}"
