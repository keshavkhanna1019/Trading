"""
agents/orchestrator_agent.py
-----------------------------
Synthesises the three specialist agent outputs + Transformer model prediction
into a final trading signal and position sizing.

The orchestrator:
  1. Receives structured JSON from Technical, Macro, and Fundamental agents
  2. Receives the cross-sectionally normalised Transformer prediction score
  3. Weighs all four inputs based on consistency, confidence, and regime context
  4. Outputs a final signal (-1/0/+1), confidence, position size (0–1), and
     a breakdown of how much weight each input received

WHY this is better than a simple average:
  - In high-VIX regimes, the macro agent's 'risk-off' signal should dominate
  - When all four agree, confidence and position size can scale up
  - When agents disagree, the orchestrator reasons about which view is more
    credible given the current context
"""

import json
from .base_agent import BaseAgent

_SYSTEM = """\
You are a senior portfolio manager and trading signal orchestrator.

You receive independent analyses from three specialist AI agents (Technical, Macro,
Fundamental) plus a Transformer deep learning model prediction for a single stock.
Your job: synthesise these into ONE final trading signal.

Weighting guidance:
- If all four inputs agree (same direction), final_confidence should be ≥0.75
- If macro agent flags 'risk-off' regime, down-weight momentum/technical signals
- If fundamental agent flags 'weak' structural health, reduce position_size by ≥30%
- If Transformer CS-score > +0.5 or < -0.5, treat it as a strong corroborating signal
- If agents strongly disagree (2 vs 2 or 3 vs 1), final_confidence ≤ 0.40

Position sizing (0.0–1.0):
  1.0 = full allocation (high confidence, all agents agree)
  0.5 = half allocation (moderate edge or some disagreement)
  0.0 = no trade (conflicted or very low confidence)

Transformer score interpretation:
  The score is a cross-sectionally z-normalised 24h return prediction.
  Positive = model expects this stock to outperform the cross-section today.
  Typical range: -3 to +3 (|score| > 1.5 = strong model conviction).

You MUST output ONLY valid JSON — no text outside the JSON object:
{
  "final_signal": <integer: -1, 0, or +1>,
  "final_confidence": <float 0.0 to 1.0>,
  "position_size": <float 0.0 to 1.0>,
  "reasoning": <string, max 150 words>,
  "agent_weights": {
    "technical":    <float 0.0 to 1.0>,
    "macro":        <float 0.0 to 1.0>,
    "fundamental":  <float 0.0 to 1.0>,
    "transformer":  <float 0.0 to 1.0>
  },
  "dominant_view": <string: which agent/model had the most influence and why>
}
Note: agent_weights do NOT need to sum to 1 — they reflect influence, not probability.
"""


class OrchestratorAgent(BaseAgent):
    def __init__(self):
        super().__init__("OrchestratorAgent", _SYSTEM)

    def synthesize(self,
                   ticker: str,
                   timestamp: str,
                   agent_results: dict,
                   transformer_score: float,
                   sector: str = "unknown") -> dict:
        """
        Convenience method — packages everything into a context dict
        and calls analyze().

        agent_results: {
            "technical":    {...},   # TechnicalAgent output
            "macro":        {...},   # MacroAgent output
            "fundamental":  {...},   # FundamentalAgent output
        }
        transformer_score: float — CS-normalised prediction from v2 model
        """
        context = {
            "ticker":            ticker,
            "timestamp":         timestamp,
            "features":          {},
            "sector":            sector,
            "agent_results":     agent_results,
            "transformer_score": transformer_score,
        }
        return self.analyze(context)

    def _build_prompt(self, context: dict) -> str:
        ticker  = context["ticker"]
        ts      = context["timestamp"]
        sector  = context.get("sector", "unknown")
        score   = context.get("transformer_score", 0.0)
        results = context.get("agent_results", {})

        # Summarise each agent's verdict concisely for the orchestrator
        def fmt_agent(name: str, data: dict) -> str:
            if not data:
                return f"{name}: (no data)"
            sig  = data.get("signal", 0)
            conf = data.get("confidence", 0.0)
            dirs = {1: "BULLISH", 0: "NEUTRAL", -1: "BEARISH"}.get(sig, "?")
            kf   = ", ".join(data.get("key_factors", [])[:3])
            extra = ""
            if name == "macro" and "regime" in data:
                extra = f"  regime={data['regime']}"
            if name == "fundamental" and "structural_health" in data:
                extra = f"  health={data['structural_health']}"
            return (
                f"{name.upper()}: {dirs} (confidence={conf:.2f}){extra}\n"
                f"  key factors: {kf}\n"
                f"  reasoning: {data.get('reasoning', '')[:200]}"
            )

        transformer_dir = ("BULLISH" if score > 0.3
                           else "BEARISH" if score < -0.3 else "NEUTRAL")
        strength = "strong" if abs(score) > 1.0 else "moderate" if abs(score) > 0.3 else "weak"

        agent_block = "\n\n".join(
            fmt_agent(name, results.get(name, {}))
            for name in ["technical", "macro", "fundamental"]
        )

        return (
            f"Synthesise trading signal for {ticker} (sector: {sector}) at {ts}\n\n"
            f"TRANSFORMER MODEL:\n"
            f"  CS-normalised score = {score:+.4f}  → {transformer_dir} ({strength} conviction)\n"
            f"  Interpretation: the deep learning model predicts this stock will "
            f"{'outperform' if score > 0 else 'underperform'} the cross-section "
            f"by {abs(score):.2f} z-scores over the next 24h.\n\n"
            f"SPECIALIST AGENTS:\n"
            f"{agent_block}\n\n"
            f"Based on all four inputs, what is your final trading decision for {ticker}? "
            f"Output JSON only."
        )
