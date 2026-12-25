from dataclasses import dataclass, field
from typing import Literal
from langchain_openai import ChatOpenAI
from app.config import settings

ModelTier = Literal["small", "frontier"]


@dataclass
class CostTracker:
    total_usd: float = 0.0
    calls: list[dict] = field(default_factory=list)

    def record(self, tier: ModelTier, input_tokens: int, output_tokens: int) -> float:
        if tier == "small":
            in_rate, out_rate = settings.small_input_cost_per_1m, settings.small_output_cost_per_1m
        else:
            in_rate, out_rate = settings.frontier_input_cost_per_1m, settings.frontier_output_cost_per_1m

        cost = (input_tokens / 1_000_000) * in_rate + (output_tokens / 1_000_000) * out_rate
        self.total_usd += cost
        self.calls.append(
            {"tier": tier, "in_tokens": input_tokens, "out_tokens": output_tokens, "cost_usd": round(cost, 6)}
        )
        return cost


def choose_tier(task: str, force_tier: ModelTier | None = None) -> ModelTier:
    if force_tier is not None:
        return force_tier
    complex_signals = ("compare", "trade-off", "tradeoff", "synthesize", "architecture", "verify", "critique")
    if len(task) > 220 or any(s in task.lower() for s in complex_signals):
        return "frontier"
    return "small"


def get_llm(tier: ModelTier) -> ChatOpenAI:
    model_name = settings.small_model if tier == "small" else settings.frontier_model
    return ChatOpenAI(
        model=model_name,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        temperature=0.0,
    )