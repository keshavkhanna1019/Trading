"""
multi_agent_trading.py
-----------------------
Multi-agent trading framework using Claude API.

Four agents:
    1. Technical Agent  — reads price/volume signals
    2. Macro Agent      — reads VIX, dollar, SPY regime
    3. Fundamental Agent— reads beta, volatility structure, distance from high
    4. Orchestrator     — combines all three + GradBoost signal, makes final call

The Orchestrator can OVERRIDE the GradBoost model.
If GradBoost says BUY but Macro Agent says bear regime, Orchestrator can say HOLD.

This is what a human portfolio manager does — encoded as a structured API call.

Run:
    pip install anthropic
    python multi_agent_trading.py

Output:
    agent_decisions.csv  — every agent decision with reasoning
    agent_vs_model.csv   — IC comparison: model only vs agent-enhanced
"""

import numpy as np
import pandas as pd
import yfinance as yf
import warnings
import os
import json
from datetime import datetime
warnings.filterwarnings("ignore")

import anthropic
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr

# ── CONFIG ────────────────────────────────────────────────────────────────────
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

# Stocks to run agents on (start with top 5 for speed)
AGENT_STOCKS = ["GOOGL", "AXP", "BLK", "LIN", "MMM",
                "NVDA", "ADBE", "TJX", "GE", "NEM"]

OUTPUT_FILE    = "agent_decisions.csv"
COMPARISON_FILE= "agent_vs_model.csv"


# ── Claude client ─────────────────────────────────────────────────────────────
def get_claude_client():
    if not ANTHROPIC_API_KEY:
        raise ValueError(
            "Set ANTHROPIC_API_KEY environment variable:\n"
            "export ANTHROPIC_API_KEY=your_key_here"
        )
    return anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)


# ── Feature computation (reused from live_paper_trading.py) ───────────────────
def fetch_stock_data(ticker, period="6mo"):
    raw = yf.download(ticker, period=period, interval="1h",
                      auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.columns = [c.lower() for c in raw.columns]
    raw.index   = pd.to_datetime(raw.index).tz_localize(None)
    return raw


def fetch_macro():
    macro = {}
    for sym, name in {"^VIX":"vix","DX-Y.NYB":"dxy","SPY":"spy",
                      "^TNX":"tnx","TLT":"tlt"}.items():
        try:
            raw = yf.download(sym, period="1y", interval="1d",
                              auto_adjust=True, progress=False)
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            if not raw.empty:
                s = raw["Close"].copy()
                s.index = pd.to_datetime(s.index).tz_localize(None)
                macro[name] = s
        except: pass
    return macro


def compute_latest_features(df, macro):
    """Compute signal values for the most recent bar."""
    c = df["close"]; v = df["volume"]
    h = df["high"];  l = df["low"]
    log_ret = np.log(c / c.shift(1))

    def rsi_fn(x, n=14):
        d = x.diff()
        g = d.clip(lower=0).rolling(n).mean()
        ls = (-d.clip(upper=0)).rolling(n).mean()
        return 100 - 100 / (1 + g / (ls + 1e-9))

    features = {}

    # Technical
    rsi14 = rsi_fn(c, 14)
    features["rsi_14"]        = round(float(rsi14.iloc[-1]), 2)
    ema12 = c.ewm(span=12).mean(); ema26 = c.ewm(span=26).mean()
    macd  = ema12 - ema26
    features["macd"]          = round(float(macd.iloc[-1]), 4)
    features["macd_signal"]   = round(float(macd.ewm(span=9).mean().iloc[-1]), 4)
    features["momentum_7h"]   = round(float(log_ret.rolling(7).sum().iloc[-1]), 4)
    features["momentum_35h"]  = round(float(log_ret.rolling(35).sum().iloc[-1]), 4)
    features["momentum_147h"] = round(float(log_ret.rolling(147).sum().iloc[-1]), 4)
    vol_ma = v.rolling(35).mean()
    features["vol_ratio"]     = round(float((v/(vol_ma+1)).iloc[-1]), 2)
    roll_max = c.rolling(1764, min_periods=441).max()
    features["pct_from_high"] = round(float(((c-roll_max)/(roll_max+1e-9)).iloc[-1]), 4)
    ma147 = c.rolling(147).mean()
    bb_s  = c.rolling(147).std()
    features["bb_position"]   = round(float(((c-(ma147-2*bb_s))/(4*bb_s+1e-9)).iloc[-1]), 4)
    features["vol_35h"]       = round(float((log_ret.rolling(35).std()*np.sqrt(1764)*100).iloc[-1]), 2)

    # Macro
    for name, s in macro.items():
        if s is not None:
            mu = s.rolling(63, min_periods=21).mean()
            sd = s.rolling(63, min_periods=21).std()
            z  = ((s - mu) / (sd + 1e-9)).shift(1)
            aligned = z.reindex(df.index, method="ffill").fillna(0)
            features[f"{name}_zscore"] = round(float(aligned.iloc[-1]), 3)
            mom = s.pct_change(21).shift(1).reindex(df.index, method="ffill").fillna(0)
            features[f"{name}_mom21"] = round(float(mom.iloc[-1]), 4)

    # SPY trend
    if "spy" in macro and macro["spy"] is not None:
        spy = macro["spy"]
        trend = (spy > spy.rolling(63).mean()).astype(int).shift(1)
        trend = trend.reindex(df.index, method="ffill").fillna(0)
        features["spy_trend"] = int(trend.iloc[-1])

    features["current_price"] = round(float(c.iloc[-1]), 2)
    features["current_time"]  = str(df.index[-1])

    return features


# ══════════════════════════════════════════════════════════════════════════════
# AGENTS
# ══════════════════════════════════════════════════════════════════════════════

def technical_agent(client, ticker, features):
    """
    Technical Agent: reads price/volume signals only.
    No macro, no fundamentals.
    """
    tech_features = {k: v for k, v in features.items()
                     if k in ["rsi_14","macd","macd_signal","momentum_7h",
                               "momentum_35h","momentum_147h","vol_ratio",
                               "bb_position","vol_35h","current_price"]}

    prompt = f"""You are a technical analyst for {ticker} stock.
You only analyze price and volume data — no macro, no news.

Current technical readings:
{json.dumps(tech_features, indent=2)}

Based ONLY on these technical signals, provide your trading assessment.

RSI interpretation: >70 overbought, <30 oversold, 50 = neutral
MACD: positive = bullish momentum, negative = bearish
Momentum: positive = uptrend, negative = downtrend
BB position: >1 = above upper band (overbought), <0 = below lower band (oversold)
Vol ratio: >1.5 = elevated volume (confirms moves)

Respond in JSON only, no other text:
{{
  "signal": 1 or -1 or 0,
  "confidence": 0.0 to 1.0,
  "key_factors": ["factor1", "factor2"],
  "reasoning": "one sentence explanation"
}}"""

    response = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}]
    )

    try:
        text = response.content[0].text.strip()
        if "```" in text:
            text = text.split("```")[1].replace("json","").strip()
        return json.loads(text)
    except:
        return {"signal": 0, "confidence": 0.0,
                "key_factors": ["parse_error"], "reasoning": "error"}


def macro_agent(client, ticker, features):
    """
    Macro Agent: reads VIX, dollar, SPY regime.
    Determines whether macro environment supports taking risk.
    """
    macro_features = {k: v for k, v in features.items()
                      if any(x in k for x in ["vix","dxy","spy","tlt","tnx"])}
    macro_features["spy_trend"] = features.get("spy_trend", 0)

    prompt = f"""You are a macro analyst assessing market regime for {ticker}.
You only analyze macroeconomic conditions — not individual stock technicals.

Current macro readings:
{json.dumps(macro_features, indent=2)}

VIX z-score interpretation: >1 = elevated fear, <-1 = very calm, 0 = normal
DXY z-score: >1 = strong dollar (bad for stocks), <-1 = weak dollar (good for stocks)
SPY trend: 1 = bull market (SPY above 63-day MA), 0 = bear market
TLT z-score: rising bonds = risk-off environment

Determine the current macro regime and whether it supports risk-taking.

Respond in JSON only, no other text:
{{
  "signal": 1 or -1 or 0,
  "confidence": 0.0 to 1.0,
  "regime": "risk-on" or "risk-off" or "neutral",
  "key_factors": ["factor1", "factor2"],
  "reasoning": "one sentence explanation"
}}"""

    response = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}]
    )

    try:
        text = response.content[0].text.strip()
        if "```" in text:
            text = text.split("```")[1].replace("json","").strip()
        return json.loads(text)
    except:
        return {"signal": 0, "confidence": 0.0, "regime": "neutral",
                "key_factors": ["parse_error"], "reasoning": "error"}


def fundamental_agent(client, ticker, features):
    """
    Fundamental Agent: reads structural position of the stock.
    Distance from high, volatility regime, beta.
    """
    fund_features = {k: v for k, v in features.items()
                     if k in ["pct_from_high","vol_35h","bb_position",
                               "momentum_147h","current_price"]}

    prompt = f"""You are a fundamental/structural analyst for {ticker}.
You assess the stock's structural health — not short-term momentum.

Current structural readings:
{json.dumps(fund_features, indent=2)}

pct_from_high: 0 = at 52-week high, -0.20 = 20% below high
vol_35h: annualized volatility %, higher = riskier
momentum_147h: 21-day trend, positive = uptrend, negative = downtrend
bb_position: Bollinger Band position, 0.5 = middle, >1 = extended

Assess the structural health of this stock as a position.

Respond in JSON only, no other text:
{{
  "signal": 1 or -1 or 0,
  "confidence": 0.0 to 1.0,
  "structural_health": "strong" or "neutral" or "weak",
  "key_factors": ["factor1", "factor2"],
  "reasoning": "one sentence explanation"
}}"""

    response = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}]
    )

    try:
        text = response.content[0].text.strip()
        if "```" in text:
            text = text.split("```")[1].replace("json","").strip()
        return json.loads(text)
    except:
        return {"signal": 0, "confidence": 0.0, "structural_health": "neutral",
                "key_factors": ["parse_error"], "reasoning": "error"}


def orchestrator_agent(client, ticker, tech, macro, fund,
                        gradboost_pred, gradboost_signal):
    """
    Orchestrator: combines all three specialist agents + GradBoost.
    Can OVERRIDE the statistical model when agents disagree strongly.
    """
    prompt = f"""You are the head portfolio manager for {ticker}.

You have four inputs to synthesize:

1. GradBoost ML model:
   - Predicted 24h return: {gradboost_pred:+.4f}
   - Signal: {gradboost_signal:+d} (+1=long, -1=short, 0=flat)

2. Technical Agent:
   - Signal: {tech.get('signal', 0):+d}
   - Confidence: {tech.get('confidence', 0):.2f}
   - Reasoning: {tech.get('reasoning', 'N/A')}

3. Macro Agent:
   - Signal: {macro.get('signal', 0):+d}
   - Regime: {macro.get('regime', 'neutral')}
   - Confidence: {macro.get('confidence', 0):.2f}
   - Reasoning: {macro.get('reasoning', 'N/A')}

4. Fundamental Agent:
   - Signal: {fund.get('signal', 0):+d}
   - Structural health: {fund.get('structural_health', 'neutral')}
   - Confidence: {fund.get('confidence', 0):.2f}
   - Reasoning: {fund.get('reasoning', 'N/A')}

Your job:
- If all agents agree with GradBoost: strong conviction, position_size = 1.0
- If macro is risk-off but others are bullish: reduce size or override to hold
- If GradBoost says buy but macro regime is bear: consider overriding to flat
- If agents disagree: reduce position_size proportionally

The ML model is statistically strong but blind to regime changes.
Your override should protect against macro regime mismatch.

Respond in JSON only, no other text:
{{
  "final_signal": 1 or -1 or 0,
  "position_size": 0.0 to 1.0,
  "final_confidence": 0.0 to 1.0,
  "overrode_model": true or false,
  "override_reason": "reason if overrode, else null",
  "agent_weights": {{"technical": 0.0-1.0, "macro": 0.0-1.0, "fundamental": 0.0-1.0, "gradboost": 0.0-1.0}},
  "reasoning": "two sentence explanation of final decision"
}}"""

    response = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=400,
        messages=[{"role": "user", "content": prompt}]
    )

    try:
        text = response.content[0].text.strip()
        if "```" in text:
            text = text.split("```")[1].replace("json","").strip()
        return json.loads(text)
    except:
        return {
            "final_signal": gradboost_signal,
            "position_size": 0.5,
            "final_confidence": 0.5,
            "overrode_model": False,
            "override_reason": None,
            "agent_weights": {"technical":0.25,"macro":0.25,
                              "fundamental":0.25,"gradboost":0.25},
            "reasoning": "parse error — defaulting to GradBoost signal"
        }


# ── GradBoost model ───────────────────────────────────────────────────────────
def train_gradboost(ticker, macro_dict):
    """Train GradBoost and return latest prediction."""
    try:
        raw = fetch_stock_data(ticker, period="2y")
        if len(raw) < 500:
            return None, 0

        # Simplified features for speed
        c = raw["close"]; v = raw["volume"]
        log_ret = np.log(c / c.shift(1))

        def rsi_fn(x, n=14):
            d = x.diff()
            g = d.clip(lower=0).rolling(n).mean()
            ls = (-d.clip(upper=0)).rolling(n).mean()
            return 100 - 100 / (1 + g / (ls + 1e-9))

        feat = pd.DataFrame(index=raw.index)
        feat["rsi"]     = rsi_fn(c, 14)
        ema12 = c.ewm(span=12).mean(); ema26 = c.ewm(span=26).mean()
        feat["macd"]    = ema12 - ema26
        feat["mom7"]    = log_ret.rolling(7).sum()
        feat["mom35"]   = log_ret.rolling(35).sum()
        feat["mom147"]  = log_ret.rolling(147).sum()
        feat["vol35"]   = log_ret.rolling(35).std()*np.sqrt(1764)*100
        roll_max = c.rolling(1764, min_periods=441).max()
        feat["pfh"]     = (c-roll_max)/(roll_max+1e-9)
        feat["volr"]    = v/(v.rolling(35).mean()+1)

        for name, s in macro_dict.items():
            if s is not None:
                mu = s.rolling(63,min_periods=21).mean()
                sd = s.rolling(63,min_periods=21).std()
                z  = ((s-mu)/(sd+1e-9)).shift(1)
                feat[f"{name}_z"] = z.reindex(raw.index,method="ffill").fillna(0)

        feat["target"] = log_ret.rolling(24).sum().shift(-24)
        feat = feat.dropna()
        feat_cols = [c for c in feat.columns if c != "target"]
        feat[feat_cols] = feat[feat_cols].fillna(0)

        n = len(feat); split = int(n*0.7)
        X_tr = feat[feat_cols].values[:split]
        y_tr = feat["target"].values[:split]
        X_te = feat[feat_cols].values[split:]
        y_te = feat["target"].values[split:]

        sc = StandardScaler()
        X_tr = sc.fit_transform(X_tr)
        X_te = sc.transform(X_te)

        gb = GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.05,
            max_depth=3, random_state=42
        )
        gb.fit(X_tr, y_tr)

        preds  = gb.predict(X_te)
        ic, _  = spearmanr(preds, y_te)
        latest = float(preds[-1])

        return round(ic, 4), latest

    except Exception as e:
        print(f"    GradBoost error for {ticker}: {e}")
        return None, 0


# ── Main ──────────────────────────────────────────────────────────────────────
def run():
    print("=" * 62)
    print("  MULTI-AGENT TRADING FRAMEWORK")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 62)

    # Check API key
    if not ANTHROPIC_API_KEY:
        print("""
  ERROR: ANTHROPIC_API_KEY not set.

  Get your key from: https://console.anthropic.com
  Then run:
    export ANTHROPIC_API_KEY=sk-ant-your-key-here
    python multi_agent_trading.py
""")
        return

    client = get_claude_client()
    print(f"  Claude API connected")

    # Fetch macro once
    print("\n  Fetching macro data...")
    macro = fetch_macro()
    print(f"  Macro: {list(macro.keys())}")

    results = []
    print(f"\n  Running agents on {len(AGENT_STOCKS)} stocks...\n")

    for ticker in AGENT_STOCKS:
        print(f"  {'─'*58}")
        print(f"  {ticker}")

        # Get latest features
        try:
            raw      = fetch_stock_data(ticker)
            features = compute_latest_features(raw, macro)
        except Exception as e:
            print(f"    Data error: {e}")
            continue

        # Train GradBoost
        print(f"    Training GradBoost...")
        gb_ic, gb_pred = train_gradboost(ticker, macro)
        gb_signal      = int(np.sign(gb_pred))
        print(f"    GradBoost IC={gb_ic}  pred={gb_pred:+.4f}  "
              f"signal={gb_signal:+d}")

        # Run all three specialist agents
        print(f"    Running Technical Agent...")
        tech = technical_agent(client, ticker, features)

        print(f"    Running Macro Agent...")
        mac  = macro_agent(client, ticker, features)

        print(f"    Running Fundamental Agent...")
        fund = fundamental_agent(client, ticker, features)

        # Orchestrator synthesises everything
        print(f"    Running Orchestrator...")
        orch = orchestrator_agent(client, ticker, tech, mac, fund,
                                   gb_pred, gb_signal)

        # Print decision
        overrode = orch.get("overrode_model", False)
        print(f"\n    ┌─ DECISION ─────────────────────────────────────┐")
        print(f"    │ GradBoost signal:  {gb_signal:+d}                          │")
        print(f"    │ Technical agent:   {tech.get('signal',0):+d}  "
              f"({tech.get('confidence',0):.0%} conf)              │")
        print(f"    │ Macro agent:       {mac.get('signal',0):+d}  "
              f"({mac.get('regime','?')})               │")
        print(f"    │ Fundamental agent: {fund.get('signal',0):+d}  "
              f"({fund.get('structural_health','?')})           │")
        print(f"    │ FINAL signal:      {orch.get('final_signal',0):+d}  "
              f"size={orch.get('position_size',0):.1f}               │")
        if overrode:
            print(f"    │ ⚡ MODEL OVERRIDDEN: "
                  f"{orch.get('override_reason','')[:30]}  │")
        print(f"    └──────────────────────────────────────────────────┘")
        print(f"    Reasoning: {orch.get('reasoning','')[:80]}")

        results.append({
            "timestamp":        datetime.now().isoformat(),
            "ticker":           ticker,
            "price":            features.get("current_price"),
            "gb_ic":            gb_ic,
            "gb_pred":          round(gb_pred, 6),
            "gb_signal":        gb_signal,
            "tech_signal":      tech.get("signal", 0),
            "tech_confidence":  tech.get("confidence", 0),
            "macro_signal":     mac.get("signal", 0),
            "macro_regime":     mac.get("regime", "neutral"),
            "fund_signal":      fund.get("signal", 0),
            "fund_health":      fund.get("structural_health", "neutral"),
            "final_signal":     orch.get("final_signal", gb_signal),
            "position_size":    orch.get("position_size", 0.5),
            "overrode_model":   overrode,
            "override_reason":  orch.get("override_reason"),
            "reasoning":        orch.get("reasoning"),
        })

    # Save results
    if results:
        df = pd.DataFrame(results)
        df.to_csv(OUTPUT_FILE, index=False)
        print(f"\n  {'='*58}")
        print(f"  SUMMARY")
        print(f"  {'='*58}")
        print(f"\n  {'Ticker':<8} {'GB':>5} {'Tech':>5} {'Macro':>7} "
              f"{'Final':>7} {'Override':>9}")
        print(f"  {'-'*46}")
        for r in results:
            ov = "⚡ YES" if r["overrode_model"] else "  no"
            print(f"  {r['ticker']:<8} {r['gb_signal']:>+5d} "
                  f"{r['tech_signal']:>+5d} "
                  f"{r['macro_signal']:>+7d} "
                  f"{r['final_signal']:>+7d} "
                  f"{ov:>9}")

        overrides = sum(1 for r in results if r["overrode_model"])
        agreements= sum(1 for r in results
                        if r["gb_signal"] == r["final_signal"])
        print(f"\n  Model overrides:  {overrides} / {len(results)}")
        print(f"  Agent agreements: {agreements} / {len(results)}")
        print(f"\n  Saved: {OUTPUT_FILE}")

        # IC comparison if enough data
        gb_signals    = [r["gb_signal"]    for r in results]
        agent_signals = [r["final_signal"] for r in results]
        gb_preds      = [r["gb_pred"]      for r in results]

        print(f"\n  To measure IC improvement from agents:")
        print(f"  Run on more stocks and longer history,")
        print(f"  then compare spearmanr(gb_signals, actual_returns)")
        print(f"  vs spearmanr(agent_signals, actual_returns)")

    print(f"\n  Done. Results in {OUTPUT_FILE}")


if __name__ == "__main__":
    run()