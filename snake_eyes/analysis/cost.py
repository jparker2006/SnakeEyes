"""Per-game / per-run dollar cost, derived from box-score token counts (Step 4).

Cost is NEVER stored redundantly: every box score already records each seat's
``prompt_tokens`` / ``completion_tokens`` (``competence`` block), and the price
table lives in ``models.toml`` (``ModelsConfig.prices()``). So a tournament's spend
— including resumed games — is always recomputable from the saved artifacts + the
prices. The figure drives the ``--max-usd`` graceful cap and the spend report; it
is purely informational and never touches play or determinism.

Prices are $/M tokens, keyed by model **key** (``"gpt"``), matching the ``model``
field each box score's players carry. An unpriced model contributes $0 (the caller
is expected to have warned via :meth:`ModelsConfig.has_pricing`).
"""

from __future__ import annotations

from typing import Any

# {model_key: (price_in_per_M, price_out_per_M)} in USD.
PriceTable = dict[str, tuple[float, float]]


def _is_priced(price: tuple[float, float] | None) -> bool:
    """A price counts only when both legs are positive (matches PlayerModel.is_priced)."""
    return price is not None and price[0] > 0 and price[1] > 0


def tokens_cost_usd(
    prompt_tokens: int, completion_tokens: int, price: tuple[float, float]
) -> float:
    """Dollar cost of one (in, out) token pair at a $/M (in, out) price."""
    price_in, price_out = price
    return prompt_tokens / 1e6 * price_in + completion_tokens / 1e6 * price_out


def game_cost_usd(box: dict[str, Any], prices: PriceTable) -> float:
    """Total $ for one game: sum each seat's tokens at its model's price."""
    total = 0.0
    for pdata in box.get("players", {}).values():
        price = prices.get(pdata.get("model"))
        if not _is_priced(price):
            continue
        comp = pdata.get("competence", {})
        total += tokens_cost_usd(
            int(comp.get("prompt_tokens", 0)), int(comp.get("completion_tokens", 0)), price
        )
    return total


def run_cost_usd(box_scores: list[dict[str, Any]], prices: PriceTable) -> float:
    """Total $ across a list of game box scores."""
    return sum(game_cost_usd(box, prices) for box in box_scores)


def per_model_spend(
    box_scores: list[dict[str, Any]], prices: PriceTable
) -> dict[str, dict[str, Any]]:
    """Per-model ``{games, prompt_tokens, completion_tokens, usd, priced}`` breakdown.

    ``priced`` is False for any model absent from the price table (its ``usd`` is 0
    but its tokens are still counted), so a report can flag what wasn't costed.
    """
    agg: dict[str, dict[str, Any]] = {}
    for box in box_scores:
        for pdata in box.get("players", {}).values():
            model = pdata.get("model")
            comp = pdata.get("competence", {})
            pin = int(comp.get("prompt_tokens", 0))
            pout = int(comp.get("completion_tokens", 0))
            price = prices.get(model)
            a = agg.setdefault(
                model,
                {
                    "games": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "usd": 0.0,
                    "priced": _is_priced(price),
                },
            )
            a["games"] += 1
            a["prompt_tokens"] += pin
            a["completion_tokens"] += pout
            if _is_priced(price):
                a["usd"] += tokens_cost_usd(pin, pout, price)
    return {m: agg[m] for m in sorted(agg)}


def cost_report(box_scores: list[dict[str, Any]], prices: PriceTable) -> dict[str, Any]:
    """A summary-ready spend block: total $ + per-model breakdown."""
    by_model = per_model_spend(box_scores, prices)
    return {
        "total_usd": round(sum(m["usd"] for m in by_model.values()), 6),
        "n_games": len(box_scores),
        "by_model": by_model,
    }
