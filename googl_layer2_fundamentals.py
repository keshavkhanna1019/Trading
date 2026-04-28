"""
googl_layer2_fundamentals.py
-----------------------------
Layer 2 of the GOOGL prediction system.

What this file does:
    1. Pulls GOOGL fundamental data (P/E, FCF, ROE, growth, debt)
    2. Combines fundamentals with Layer 1 technical signals
    3. Runs three ML models on the combined feature matrix:
         - Ridge regression (linear baseline)
         - Random Forest (captures non-linear interactions)
         - LightGBM gradient boosting (best single model before Transformer)
    4. Shows which features matter most (SHAP-style importance)
    5. Plots predicted vs actual price direction

This is the proof of concept that the combined signal approach works.
The Transformer (Layer 6) will do this better — but this tells us
whether the signals have enough combined predictive power to be worth
building the full system.

Run:
    pip install lightgbm scikit-learn
    python googl_layer2_fundamentals.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

from scipy.stats import spearmanr
import yfinance as yf

# ── Fetch hourly price data ───────────────────────────────────────────────────
def fetch_hourly():
    df = yf.download("GOOGL", period="2y", interval="1h",
                     auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open","High","Low","Close","Volume"]].dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df


# ── Fetch fundamental data ────────────────────────────────────────────────────
def fetch_fundamentals():
    """
    Pull GOOGL fundamentals from yfinance.
    Returns a dict of scalar values (latest available).
    These are slow-moving signals — updated quarterly.
    We broadcast them across all hourly bars.
    """
    print("Fetching GOOGL fundamentals from yfinance...\n")
    ticker = yf.Ticker("GOOGL")
    info   = ticker.info

    # Extract what we need with safe fallbacks
    def get(key, default=np.nan):
        return info.get(key, default) or default

    fundamentals = {
        # Valuation
        "pe_ratio":          get("trailingPE"),
        "forward_pe":        get("forwardPE"),
        "peg_ratio":         get("pegRatio"),
        "price_to_book":     get("priceToBook"),
        "price_to_sales":    get("priceToSalesTrailing12Months"),
        "ev_to_ebitda":      get("enterpriseToEbitda"),
        "ev_to_revenue":     get("enterpriseToRevenue"),

        # Profitability
        "profit_margin":     get("profitMargins"),
        "operating_margin":  get("operatingMargins"),
        "roe":               get("returnOnEquity"),
        "roa":               get("returnOnAssets"),

        # Growth
        "revenue_growth":    get("revenueGrowth"),
        "earnings_growth":   get("earningsGrowth"),
        "earnings_qoq":      get("earningsQuarterlyGrowth"),

        # Cash flow
        "fcf_yield":         get("freeCashflow", 0) / max(get("marketCap", 1), 1),
        "operating_cf":      get("operatingCashflow", 0),

        # Financial health
        "debt_to_equity":    get("debtToEquity"),
        "current_ratio":     get("currentRatio"),
        "quick_ratio":       get("quickRatio"),

        # Size / market
        "market_cap_bn":     get("marketCap", 0) / 1e9,
        "beta":              get("beta"),

        # Analyst sentiment
        "analyst_target":    get("targetMeanPrice"),
        "recommendation":    get("recommendationMean"),  # 1=strong buy, 5=strong sell
    }

    print("  Fundamental snapshot (latest available):\n")
    print(f"  {'Metric':<25} {'Value':>12}")
    print(f"  {'-'*40}")
    for k, v in fundamentals.items():
        if isinstance(v, float) and not np.isnan(v):
            print(f"  {k:<25} {v:>12.3f}")
        else:
            print(f"  {k:<25} {'N/A':>12}")

    return fundamentals


# ── Technical signals (from Layer 1) ─────────────────────────────────────────
def compute_technical(df):
    c = df["Close"]; o = df["Open"]
    h = df["High"];  l = df["Low"];  v = df["Volume"]
    out     = pd.DataFrame(index=df.index)
    log_ret = np.log(c / c.shift(1))

    def winsorise(s, q=0.005):
        return s.clip(s.quantile(q), s.quantile(1-q))
    def zscore(s, w=50):
        mu = s.rolling(w, min_periods=10).mean()
        sd = s.rolling(w, min_periods=10).std()
        return (s - mu) / (sd + 1e-9)
    def rsi(close, n=14):
        d = close.diff()
        g = d.clip(lower=0).rolling(n).mean()
        ls = (-d.clip(upper=0)).rolling(n).mean()
        return 100 - 100 / (1 + g / (ls + 1e-9))

    # Momentum
    out["rsi_14"]        = rsi(c, 14)
    out["rsi_50"]        = rsi(c, 50)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd  = ema12 - ema26
    out["macd_signal"]   = macd.ewm(span=9, adjust=False).mean()
    out["macd_hist"]     = winsorise(macd - out["macd_signal"])
    out["ppo"]           = winsorise(((ema12-ema26)/(ema26+1e-9))*100)
    out["momentum_7h"]   = winsorise(log_ret.rolling(7).sum())
    out["momentum_35h"]  = winsorise(log_ret.rolling(35).sum())
    out["momentum_147h"] = winsorise(log_ret.rolling(147).sum())
    out["roc_7h"]        = winsorise(c.pct_change(7)*100)
    out["roc_35h"]       = winsorise(c.pct_change(35)*100)

    # Mean reversion
    ma35  = c.rolling(35).mean()
    ma147 = c.rolling(147).mean()
    ma441 = c.rolling(441).mean()
    out["dist_ma35"]     = winsorise((c-ma35)/(ma35+1e-9))
    out["dist_ma147"]    = winsorise((c-ma147)/(ma147+1e-9))
    out["dist_ma441"]    = winsorise((c-ma441)/(ma441+1e-9))
    bb_std = c.rolling(147).std()
    out["bb_position"]   = winsorise((c-(ma147-2*bb_std))/
                                     (4*bb_std+1e-9))
    roll_max = c.rolling(1764, min_periods=441).max()
    out["pct_from_high"] = winsorise((c-roll_max)/(roll_max+1e-9))

    # Volatility
    out["vol_7h"]        = log_ret.rolling(7).std()*np.sqrt(1764)*100
    out["vol_35h"]       = log_ret.rolling(35).std()*np.sqrt(1764)*100
    out["vol_147h"]      = log_ret.rolling(147).std()*np.sqrt(1764)*100
    out["vol_accel"]     = (out["vol_7h"]/(out["vol_35h"]+1e-9)).clip(0,5)
    tr = pd.concat([h-l,(h-c.shift(1)).abs(),(l-c.shift(1)).abs()],
                   axis=1).max(axis=1)
    out["atr_norm"]      = zscore(tr.rolling(14).mean())
    vol_h = out["vol_35h"]/100/np.sqrt(1764)
    out["vol_norm_ret"]  = winsorise(log_ret/(vol_h+1e-9))
    out["sq_ret_lag1"]   = (log_ret**2).shift(1)

    # OHLC
    out["overnight_gap"] = winsorise((o-c.shift(1))/(c.shift(1)+1e-9))
    out["oc_direction"]  = winsorise((c-o)/(o+1e-9))
    body_top = pd.concat([o,c],axis=1).max(axis=1)
    body_bot = pd.concat([o,c],axis=1).min(axis=1)
    out["upper_wick"]    = winsorise((h-body_top)/(c+1e-9))
    out["lower_wick"]    = winsorise((body_bot-l)/(c+1e-9))
    out["hl_range"]      = winsorise((h-l)/(c+1e-9))

    # Volume
    vol_ma = v.rolling(35).mean()
    out["vol_ratio"]     = winsorise(v/(vol_ma+1))
    obv    = (np.sign(log_ret)*v).cumsum()
    obv_ma = obv.rolling(35).mean()
    out["obv_signal"]    = winsorise((obv-obv_ma)/(obv_ma.abs()+1))
    tp  = (h+l+c)/3
    mf  = tp*v
    pf  = mf.where(tp>tp.shift(1),0).rolling(14).sum()
    nf  = mf.where(tp<tp.shift(1),0).rolling(14).sum()
    out["mfi"]           = 100-100/(1+pf/(nf+1e-9))
    clv = ((c-l)-(h-c))/((h-l)+1e-9)
    out["chaikin_ad"]    = winsorise(zscore((clv*v).cumsum()))
    out["amihud"]        = winsorise(log_ret.abs()/((c*v)+1e-9)*1e9)

    return out


# ── Build combined feature matrix ────────────────────────────────────────────
def build_feature_matrix(df, tech_df, fundamentals, horizon=24):
    """
    Combines:
        - 31 technical signals (time-varying, hourly)
        - Fundamental ratios (static, broadcast across all bars)
        - Time features (hour of day, day of week — capture patterns)
        - Target: horizon-hour forward log return
    """
    log_ret = np.log(df["Close"] / df["Close"].shift(1))
    target  = log_ret.rolling(horizon).sum().shift(-horizon)

    X = tech_df.copy()

    # Add fundamental signals as static features
    # These change quarterly — for now use latest values
    # In the full system these would update on earnings dates
    for name, value in fundamentals.items():
        if isinstance(value, (int, float)) and not np.isnan(value):
            X[f"fund_{name}"] = value

    # Time features — hour of day and day of week capture
    # intraday patterns (open/close effects, Monday effect etc)
    X["hour_of_day"]  = df.index.hour
    X["day_of_week"]  = df.index.dayofweek
    X["hour_sin"]     = np.sin(2 * np.pi * df.index.hour / 24)
    X["hour_cos"]     = np.cos(2 * np.pi * df.index.hour / 24)
    X["dow_sin"]      = np.sin(2 * np.pi * df.index.dayofweek / 5)
    X["dow_cos"]      = np.cos(2 * np.pi * df.index.dayofweek / 5)

    # Combine with target
    combined = X.copy()
    combined["target"] = target
    combined["close"]  = df["Close"]

    # Drop rows with any NaN
    combined = combined.dropna()
    print(f"\n  Feature matrix: {combined.shape[0]} rows × "
          f"{combined.shape[1]-2} features")
    return combined


# ── Train and evaluate ML models ─────────────────────────────────────────────
def run_ml_models(combined):
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import mean_squared_error

    try:
        import lightgbm as lgb
        HAS_LGB = True
    except ImportError:
        HAS_LGB = False
        print("  LightGBM not installed — skipping. Run: pip install lightgbm")

    feature_cols = [c for c in combined.columns
                    if c not in ["target", "close"]]

    X = combined[feature_cols].values
    y = combined["target"].values

    # Walk-forward split — never look at future data
    # Train on first 70%, test on last 30%
    split     = int(len(X) * 0.70)
    X_train   = X[:split];  y_train = y[:split]
    X_test    = X[split:];  y_test  = y[split:]
    dates_test = combined.index[split:]
    close_test = combined["close"].iloc[split:].values

    print(f"\n  Walk-forward split:")
    print(f"    Train: {combined.index[0].date()} → "
          f"{combined.index[split-1].date()}  ({split} bars)")
    print(f"    Test : {combined.index[split].date()} → "
          f"{combined.index[-1].date()}  ({len(X_test)} bars)")

    # Scale features
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    results = {}

    # ── Model 1: Ridge (linear baseline) ─────────────────────────────────────
    print("\n  Training Ridge regression (linear baseline)...")
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    pred_ridge = ridge.predict(X_test)
    ic_ridge, _ = spearmanr(pred_ridge, y_test)
    hit_ridge   = np.mean(np.sign(pred_ridge) == np.sign(y_test)) * 100
    results["Ridge"] = {
        "pred": pred_ridge, "ic": ic_ridge, "hit": hit_ridge,
        "model": ridge, "cols": feature_cols
    }
    print(f"    IC: {ic_ridge:+.4f}   Hit rate: {hit_ridge:.1f}%")

    # ── Model 2: Random Forest ────────────────────────────────────────────────
    print("\n  Training Random Forest...")
    rf = RandomForestRegressor(n_estimators=100, max_depth=6,
                               min_samples_leaf=20, n_jobs=-1,
                               random_state=42)
    rf.fit(X_train, y_train)
    pred_rf   = rf.predict(X_test)
    ic_rf, _  = spearmanr(pred_rf, y_test)
    hit_rf    = np.mean(np.sign(pred_rf) == np.sign(y_test)) * 100
    results["RandomForest"] = {
        "pred": pred_rf, "ic": ic_rf, "hit": hit_rf,
        "model": rf, "cols": feature_cols
    }
    print(f"    IC: {ic_rf:+.4f}   Hit rate: {hit_rf:.1f}%")

    # ── Model 3: LightGBM ─────────────────────────────────────────────────────
    if HAS_LGB:
        print("\n  Training LightGBM...")
        lgb_model = lgb.LGBMRegressor(
            n_estimators=200, learning_rate=0.05,
            max_depth=5, min_child_samples=20,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbose=-1
        )
        lgb_model.fit(X_train, y_train)
        pred_lgb  = lgb_model.predict(X_test)
        ic_lgb, _ = spearmanr(pred_lgb, y_test)
        hit_lgb   = np.mean(np.sign(pred_lgb) == np.sign(y_test)) * 100
        results["LightGBM"] = {
            "pred": pred_lgb, "ic": ic_lgb, "hit": hit_lgb,
            "model": lgb_model, "cols": feature_cols
        }
        print(f"    IC: {ic_lgb:+.4f}   Hit rate: {hit_lgb:.1f}%")

    return results, dates_test, close_test, y_test, feature_cols, scaler


# ── Feature importance ────────────────────────────────────────────────────────
def feature_importance(results, feature_cols):
    print("\n── FEATURE IMPORTANCE ───────────────────────────────────────────────")

    # Use Random Forest importance as proxy (fast, no extra library needed)
    if "RandomForest" in results:
        rf     = results["RandomForest"]["model"]
        imps   = rf.feature_importances_
        ranked = sorted(zip(feature_cols, imps),
                        key=lambda x: x[1], reverse=True)

        print(f"\n  Top 15 features driving GOOGL 24h predictions:\n")
        print(f"  {'Feature':<25} {'Importance':>10}  Bar")
        print(f"  {'-'*55}")
        for name, imp in ranked[:15]:
            bar = "█" * int(imp * 500)
            print(f"  {name:<25} {imp:>10.4f}  {bar}")

    # Linear model coefficients — show which direction each feature pushes
    if "Ridge" in results:
        ridge      = results["Ridge"]["model"]
        coefs      = ridge.coef_
        coef_pairs = sorted(zip(feature_cols, coefs),
                            key=lambda x: abs(x[1]), reverse=True)
        print(f"\n  Top 10 Ridge coefficients (direction of influence):\n")
        print(f"  {'Feature':<25} {'Coefficient':>12}  Interpretation")
        print(f"  {'-'*65}")
        for name, coef in coef_pairs[:10]:
            direction = "↑ predicts UP" if coef > 0 else "↓ predicts DOWN"
            print(f"  {name:<25} {coef:>+12.4f}  {direction}")


# ── Plot results ──────────────────────────────────────────────────────────────
def plot_results(results, dates_test, close_test, y_test):
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle("GOOGL — Layer 1 + 2 Combined ML Prediction",
                 fontsize=13, fontweight="bold")
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.5, wspace=0.3)

    colors = {"Ridge": "#6366f1", "RandomForest": "#16a34a",
              "LightGBM": "#f59e0b"}

    # Panel 1 — actual price
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(dates_test, close_test, lw=1, color="#2563eb",
             label="GOOGL actual")
    ax1.set_title("GOOGL price — test period")
    ax1.set_ylabel("Price ($)")
    ax1.legend(fontsize=8)
    ax1.tick_params(axis="x", rotation=30)

    # Panel 2 — predicted vs actual returns scatter
    ax2 = fig.add_subplot(gs[1, 0])
    best_model = max(results.items(),
                     key=lambda x: abs(x[1]["ic"]))
    name, res  = best_model
    ax2.scatter(res["pred"], y_test, alpha=0.1, s=5,
                color=colors.get(name, "#888"))
    z  = np.polyfit(res["pred"], y_test, 1)
    xs = np.linspace(res["pred"].min(), res["pred"].max(), 100)
    ax2.plot(xs, np.polyval(z, xs), color="red", lw=2)
    ax2.axhline(0, color="gray", lw=0.5, ls="--")
    ax2.axvline(0, color="gray", lw=0.5, ls="--")
    ax2.set_xlabel("Predicted 24h return")
    ax2.set_ylabel("Actual 24h return")
    ax2.set_title(f"{name} — predicted vs actual\nIC={res['ic']:+.4f}")

    # Panel 3 — model comparison
    ax3 = fig.add_subplot(gs[1, 1])
    model_names = list(results.keys())
    ics         = [results[m]["ic"] for m in model_names]
    hits        = [results[m]["hit"] for m in model_names]
    x           = np.arange(len(model_names))
    w           = 0.35
    bars1 = ax3.bar(x - w/2, ics,  w, label="IC",       alpha=0.8,
                    color=[colors.get(m,"#888") for m in model_names])
    ax3b  = ax3.twinx()
    bars2 = ax3b.bar(x + w/2, hits, w, label="Hit rate", alpha=0.5,
                     color=[colors.get(m,"#888") for m in model_names])
    ax3.axhline(0.05,  color="green", lw=1, ls=":", alpha=0.7)
    ax3.axhline(-0.05, color="green", lw=1, ls=":", alpha=0.7)
    ax3.set_xticks(x); ax3.set_xticklabels(model_names)
    ax3.set_ylabel("IC"); ax3b.set_ylabel("Hit rate (%)")
    ax3b.axhline(50, color="gray", lw=0.5, ls="--")
    ax3.set_title("Model comparison — IC and hit rate")
    ax3.legend(loc="upper left", fontsize=8)
    ax3b.legend(loc="upper right", fontsize=8)

    # Panel 4 — cumulative strategy return
    ax4 = fig.add_subplot(gs[2, :])
    log_ret_test = np.log(close_test[1:] / close_test[:-1])
    for name, res in results.items():
        # Simple strategy: long when predicted return > 0, short otherwise
        signal   = np.sign(res["pred"][:-1])
        strat    = (signal * log_ret_test - 0.0001).cumsum()
        ax4.plot(dates_test[1:], strat,
                 lw=1.2, label=f"{name} (IC={res['ic']:+.3f})",
                 color=colors.get(name, "#888"))

    bh = np.log(close_test[1:] / close_test[:-1]).cumsum()
    ax4.plot(dates_test[1:], bh, lw=1, ls="--", color="#2563eb",
             alpha=0.7, label="Buy & hold")
    ax4.axhline(0, color="gray", lw=0.5)
    ax4.set_title("Cumulative log return — ML signal strategy vs buy & hold")
    ax4.set_ylabel("Cumulative log return")
    ax4.legend(fontsize=8)
    ax4.tick_params(axis="x", rotation=30)

    plt.savefig("googl_layer2.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("\n  Saved: googl_layer2.png")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  GOOGL PREDICTION SYSTEM — LAYER 1 + 2")
    print("=" * 60)

    # Fetch data
    df           = fetch_hourly()
    fundamentals = fetch_fundamentals()

    # Compute signals
    print("\nComputing technical signals...")
    tech_df = compute_technical(df)
    print(f"  {tech_df.shape[1]} technical signals computed")

    # Build combined feature matrix
    print("\nBuilding combined feature matrix...")
    combined = build_feature_matrix(df, tech_df, fundamentals, horizon=24)

    # Run ML
    print("\n" + "="*60)
    print("  RUNNING ML MODELS")
    print("="*60)
    results, dates_test, close_test, y_test, feature_cols, scaler = \
        run_ml_models(combined)

    # Summary
    print("\n" + "="*60)
    print("  RESULTS SUMMARY")
    print("="*60)
    print(f"\n  {'Model':<15} {'IC':>8} {'Hit rate':>10}  Verdict")
    print(f"  {'-'*45}")
    for name, res in results.items():
        ic  = res["ic"]
        hit = res["hit"]
        if abs(ic) > 0.05 and hit > 52:
            verdict = "✅ Real edge"
        elif abs(ic) > 0.02:
            verdict = "⚠  Weak edge"
        else:
            verdict = "❌ No edge"
        print(f"  {name:<15} {ic:>+8.4f} {hit:>9.1f}%  {verdict}")

    # Feature importance
    feature_importance(results, feature_cols)

    # Plot
    plot_results(results, dates_test, close_test, y_test)

    print("\n" + "="*60)
    print("  WHAT THIS PROVES")
    print("="*60)
    print("""
  IC > 0.05 with hit rate > 52% means the combined signals
  have genuine predictive power on GOOGL at 24h horizon.

  The feature importance table shows WHICH signals are
  driving the predictions — this tells you where to focus
  when adding Layer 3 (macro) and Layer 4 (earnings NLP).

  The cumulative return chart shows whether the ML signal
  would have made money on the test period vs buy & hold.

  Next: python googl_layer3_macro.py
    Adds VIX, interest rates, DXY, Fed policy signals.
    These explain the big regime shifts in the price chart.
  """)

    # ── Clean summary box ─────────────────────────────────────────────────────
    print("\n── LAYER 2 MODEL SUMMARY ─────────────────────────────────────────")
    best_ic  = max(res["ic"]  for res in results.values())
    best_hit = max(res["hit"] for res in results.values())
    best_mod = max(results, key=lambda k: results[k]["ic"])
    print(f"\n  ┌─────────────────────────────────────────┐")
    print(f"  │  Best model    : {best_mod:<23} │")
    print(f"  │  IC  (Layer 2) : {best_ic:>+.3f}                   │")
    print(f"  │  Hit Rate      : {best_hit:>5.1f}%                  │")
    print(f"  │  (random=0.00, real edge=0.03)          │")
    print(f"  └─────────────────────────────────────────┘")
    print(f"\n  All models:")
    for name, res in results.items():
        print(f"    {name:<15} IC={res['ic']:>+.3f}  Hit={res['hit']:.1f}%")