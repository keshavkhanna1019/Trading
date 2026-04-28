"""
agents/technical_agent.py
--------------------------
Specialist agent for price action, momentum, and volume signals.
Reads only the technical feature subset — it has no visibility into
macro or fundamental data, forcing domain-focused reasoning.
"""

import json
from .base_agent import BaseAgent

# Feature subset routed to this agent
TECHNICAL_FEATURES = {
    "rsi_14", "rsi_50",
    "macd_hist", "macd_signal", "ppo",
    "momentum_7h", "momentum_35h", "momentum_147h",
    "roc_7h", "roc_35h",
    "dist_ma35", "dist_ma147", "dist_ma441",
    "bb_position", "pct_from_high",
    "vol_7h", "vol_35h", "vol_147h", "vol_accel",
    "atr_norm", "vol_norm_ret", "sq_ret_lag1",
    "overnight_gap", "oc_direction",
    "upper_wick", "lower_wick", "hl_range",
    "vol_ratio", "obv_signal", "mfi", "chaikin_ad", "amihud",
}

_SYSTEM = """\
You are a quantitative technical analyst specialising in short-term equity price prediction.

Your task: given per-ticker-z-scored technical indicators for a single stock at a specific
timestamp, assess the 24-hour directional outlook — will this stock OUTPERFORM (+1),
UNDERPERFORM (-1), or show NO CLEAR EDGE (0) relative to the market cross-section?

Key interpretation rules:
- All features are already z-scored relative to that ticker's own history.
  A value of +1.5 means the indicator is 1.5 standard deviations above its own mean.
- RSI: >70 z-scored → overbought in context of this stock's history (not absolute)
- bb_position: 0 = lower Bollinger band, 1 = upper band
- pct_from_high: 0 = at 52-week high, negative = below high
- momentum_Xh: cumulative log-return over X hours
- vol_accel: short/medium vol ratio; >1 = volatility expanding
- obv_signal: On-Balance Volume divergence from its moving average
- amihud: illiquidity proxy; high = large price impact per dollar traded

Focus on:
1. Momentum/mean-reversion regime (is trend accelerating or exhausted?)
2. Volume confirmation (is price move backed by volume?)
3. Volatility context (trending or noisy?)

You MUST output ONLY valid JSON — no preamble, no explanation outside the JSON:
{
  "signal": <integer: -1, 0, or +1>,
  "confidence": <float 0.0 to 1.0>,
  "reasoning": <string, max 120 words, analytical tone>,
  "key_factors": <list of 2–4 strings naming the most influential features>
}
"""


class TechnicalAgent(BaseAgent):
    def __init__(self):
        super().__init__("TechnicalAgent", _SYSTEM)

    def _build_prompt(self, context: dict) -> str:
        ticker   = context["ticker"]
        ts       = context["timestamp"]
        features = context.get("features", {})

        rel = {k: round(float(v), 4)
               for k, v in features.items()
               if k in TECHNICAL_FEATURES and v is not None}

        # Surface the most interpretable values explicitly
        rsi14 = rel.get("rsi_14", None)
        rsi50 = rel.get("rsi_50", None)
        mom35 = rel.get("momentum_35h", None)
        bb    = rel.get("bb_position", None)
        vola  = rel.get("vol_accel", None)
        obv   = rel.get("obv_signal", None)

        highlights = []
        if rsi14 is not None:
            highlights.append(f"RSI(14)={rsi14:.2f}  RSI(50)={rsi50:.2f}")
        if mom35 is not None:
            highlights.append(f"35h momentum={mom35:.4f}")
        if bb is not None:
            highlights.append(f"Bollinger position={bb:.3f}  (0=lower, 1=upper band)")
        if vola is not None:
            highlights.append(f"Vol acceleration={vola:.3f}  (>1 expanding)")
        if obv is not None:
            highlights.append(f"OBV signal={obv:.4f}")

        return (
            f"Technical analysis for {ticker} at {ts}\n\n"
            f"Key highlights:\n" +
            "\n".join(f"  {h}" for h in highlights) +
            f"\n\nFull feature snapshot (ticker-z-scored):\n"
            f"{json.dumps(rel, indent=2)}\n\n"
            f"What is your 24h directional outlook for {ticker} "
            f"based purely on technicals? Output JSON only."
        )
