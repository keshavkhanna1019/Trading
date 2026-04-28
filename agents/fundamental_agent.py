"""
agents/fundamental_agent.py
----------------------------
Specialist agent for structural / fundamental context.

Since hourly features don't include live P/E ratios (those change quarterly),
this agent uses structural proxies available in the hourly feature set:
  - dist_ma441  (price vs ~63-day MA — medium-term trend health)
  - pct_from_high (drawdown from rolling 52-week high)
  - sq_ret_lag1  (GARCH proxy — recent earnings-event-like volatility)
  - market_beta  (structural sensitivity to market)
  - sector       (provided via context)

In the multi-agent runner, the caller can also inject static fundamental
data (P/E, revenue growth, analyst rating) via context["fundamentals"].
"""

import json
from .base_agent import BaseAgent

FUNDAMENTAL_FEATURES = {
    "dist_ma441",
    "pct_from_high",
    "sq_ret_lag1",
    "market_beta",
    "vol_147h",
}

_SYSTEM = """\
You are a fundamental equity analyst providing structural context for short-term trading.

Your task: given structural/fundamental proxy features for a single stock, assess whether
the stock's underlying health and positioning is SUPPORTIVE (+1), a HEADWIND (-1),
or NEUTRAL (0) for a 24-hour trade.

Feature guide:
- dist_ma441:   distance from ~63-day moving average (z-scored vs own history).
                Large positive = extended above medium-term trend (potential for reversion).
                Large negative = compressed below trend (potential for bounce or continued weakness).
- pct_from_high: how far below the 52-week high (z-scored).
                 Near zero = near 52-week high (strong), very negative = deep drawdown.
- sq_ret_lag1:  squared return from prior hour (GARCH proxy).
                High = recent large price move (possible earnings/news event).
- market_beta:  rolling beta to SPY.
                >1.5 = high-beta name, amplifies both up and down moves.
- vol_147h:     annualised 147-hour volatility (z-scored).
                High = elevated structural uncertainty.
- sector:       the stock's sector classification.

Focus on:
1. Is the stock in a structurally healthy position (near highs, above long-term MA)?
2. Are there signs of recent event-driven volatility (earnings, news)?
3. Does the structural risk profile support or oppose a 24h position?

You MUST output ONLY valid JSON:
{
  "signal": <integer: -1, 0, or +1>,
  "confidence": <float 0.0 to 1.0>,
  "reasoning": <string, max 120 words>,
  "key_factors": <list of 2–4 strings>,
  "structural_health": <string: "strong", "neutral", or "weak">
}
"""


class FundamentalAgent(BaseAgent):
    def __init__(self):
        super().__init__("FundamentalAgent", _SYSTEM)

    def _build_prompt(self, context: dict) -> str:
        ticker      = context["ticker"]
        ts          = context["timestamp"]
        features    = context.get("features", {})
        sector      = context.get("sector", "unknown")
        static_fund = context.get("fundamentals", {})  # optional static data

        rel = {k: round(float(v), 4)
               for k, v in features.items()
               if k in FUNDAMENTAL_FEATURES and v is not None}

        dist  = rel.get("dist_ma441", None)
        pfh   = rel.get("pct_from_high", None)
        sq    = rel.get("sq_ret_lag1", None)
        beta  = rel.get("market_beta", None)

        highlights = []
        if pfh is not None:
            highlights.append(f"% from 52w high (z-scored)={pfh:.3f}")
        if dist is not None:
            highlights.append(f"Dist from 63d MA (z-scored)={dist:.3f}")
        if beta is not None:
            highlights.append(f"Rolling beta={beta:.2f}")
        if sq is not None:
            highlights.append(f"Prior-hour sq_return={sq:.6f}  (high = recent large move)")

        static_section = ""
        if static_fund:
            static_section = (
                f"\nStatic fundamental data (quarterly):\n"
                f"{json.dumps(static_fund, indent=2)}\n"
            )

        return (
            f"Fundamental/structural analysis for {ticker} (sector: {sector}) at {ts}\n\n"
            f"Key highlights:\n" +
            "\n".join(f"  {h}" for h in highlights) +
            static_section +
            f"\n\nFeature snapshot:\n"
            f"{json.dumps(rel, indent=2)}\n\n"
            f"Does the structural/fundamental picture support a 24h position in {ticker}? "
            f"Output JSON only."
        )
