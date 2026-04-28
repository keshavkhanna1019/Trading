"""
agents/macro_agent.py
----------------------
Specialist agent for macro-economic and market-regime signals.
Reads VIX, yield curve, dollar index, SPY trend, and cross-asset ratios.
Also reads regime interaction features (beta × trend, momentum × VIX).
"""

import json
from .base_agent import BaseAgent

MACRO_FEATURES = {
    "vix_zscore", "vix_mom_21d", "vix_high",
    "dxy_zscore", "dxy_mom_5d", "dxy_mom_21d",
    "spy_ret_5d", "spy_ret_21d", "spy_trend",
    "tech_rs_z", "tech_rs_mom",
    "bond_eq_z", "gold_spy_z",
    "yield_10y_z", "yield_10y_mom",
    "market_beta",
    "beta_x_trend", "beta_x_novix",
    "mom_x_lowvix", "mom_x_highvix",
    "fall_x_vix",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
}

_SYSTEM = """\
You are a macro strategist specialising in cross-asset regime analysis for equity trading.

Your task: given macro/regime features at a specific timestamp, assess whether the
macro environment is FAVOURABLE (+1), UNFAVOURABLE (-1), or NEUTRAL (0) for holding
a long position in the given stock over the next 24 hours.

Key interpretation rules:
- vix_zscore: VIX z-score vs 63-day rolling mean. >+1.5 = unusually high fear.
- spy_trend: 1 = SPY above its 63-day MA (bull), 0 = below (bear).
- tech_rs_z: QQQ/SPY ratio z-score. Positive = tech outperforming broad market.
- bond_eq_z: TLT/SPY z-score. Positive = risk-off (bonds outperforming stocks).
- gold_spy_z: GLD/SPY z-score. Positive = defensive positioning.
- yield_10y_mom: 21-day pct-change in 10y Treasury yield. Positive = rising rates.
- market_beta: stock's rolling 147-hour beta to SPY. >1 = high-beta.
- beta_x_trend: beta × spy_trend. High = high-beta in bull market (bullish).
- mom_x_highvix: momentum × vix_high. Large negative = momentum in high-VIX (dangerous).
- hour_sin/cos, dow_sin/cos: time-of-day and day-of-week encoding.

Focus on:
1. Is the broad market in a risk-on or risk-off regime right now?
2. Is the sector (tech/defensive/cyclical) in favour given current macro?
3. Does the stock's beta work for or against it in this regime?

You MUST output ONLY valid JSON:
{
  "signal": <integer: -1, 0, or +1>,
  "confidence": <float 0.0 to 1.0>,
  "reasoning": <string, max 120 words>,
  "key_factors": <list of 2–4 strings>,
  "regime": <string: "risk-on", "risk-off", or "neutral">
}
"""


class MacroAgent(BaseAgent):
    def __init__(self):
        super().__init__("MacroAgent", _SYSTEM)

    def _build_prompt(self, context: dict) -> str:
        ticker   = context["ticker"]
        ts       = context["timestamp"]
        features = context.get("features", {})
        sector   = context.get("sector", "unknown")

        rel = {k: round(float(v), 4)
               for k, v in features.items()
               if k in MACRO_FEATURES and v is not None}

        vix   = rel.get("vix_zscore", None)
        trend = rel.get("spy_trend", None)
        rs    = rel.get("tech_rs_z", None)
        beta  = rel.get("market_beta", None)

        highlights = []
        if vix is not None:
            mood = "HIGH FEAR" if vix > 1.5 else ("elevated" if vix > 0.5 else "calm")
            highlights.append(f"VIX z-score={vix:.2f}  ({mood})")
        if trend is not None:
            highlights.append(f"SPY trend={'BULL' if trend == 1 else 'BEAR'}")
        if rs is not None:
            highlights.append(f"Tech RS z-score={rs:.3f}  ({'tech outperforming' if rs > 0 else 'tech lagging'})")
        if beta is not None:
            highlights.append(f"Stock beta to SPY={beta:.2f}")

        return (
            f"Macro/regime analysis for {ticker} (sector: {sector}) at {ts}\n\n"
            f"Key highlights:\n" +
            "\n".join(f"  {h}" for h in highlights) +
            f"\n\nFull macro snapshot:\n"
            f"{json.dumps(rel, indent=2)}\n\n"
            f"Is the macro environment favourable for {ticker} over the next 24h? "
            f"Output JSON only."
        )
