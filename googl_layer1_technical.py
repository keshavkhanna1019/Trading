"""
googl_layer1_technical.py
--------------------------
Layer 1 of the GOOGL price prediction system.

Computes all technical signals on 1-hour GOOGL bars.
Tests IC at 1h, 4h, 8h, 24h horizons.
Produces a signal dashboard showing which signals are
most predictive of GOOGL's next move.

This is the price structure foundation.
Everything else (fundamentals, macro, NLP) builds on top.

Run:
    python googl_layer1_technical.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

from scipy.stats import spearmanr

# ── Fetch GOOGL hourly data ──────────────────────────────────────────────────
import yfinance as yf

def fetch_googl_hourly():
    print("Fetching GOOGL 1-hour data (last 2 years)...\n")
    df = yf.download("GOOGL", period="2y", interval="1h",
                     auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open","High","Low","Close","Volume"]].dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    print(f"  GOOGL hourly: {len(df)} bars")
    print(f"  From : {df.index[0]}")
    print(f"  To   : {df.index[-1]}")
    print(f"  Current price: ${df['Close'].iloc[-1]:.2f}\n")
    return df


# ── Helpers ──────────────────────────────────────────────────────────────────
def winsorise(s, q=0.005):
    return s.clip(s.quantile(q), s.quantile(1-q))

def zscore(s, w=50):
    mu  = s.rolling(w, min_periods=10).mean()
    std = s.rolling(w, min_periods=10).std()
    return (s - mu) / (std + 1e-9)

def rsi(close, n=14):
    d     = close.diff()
    gain  = d.clip(lower=0).rolling(n).mean()
    loss  = (-d.clip(upper=0)).rolling(n).mean()
    return 100 - 100 / (1 + gain / (loss + 1e-9))


# ── Compute signals on hourly bars ───────────────────────────────────────────
def compute_signals(df):
    """
    All signals adapted for hourly bars.
    Window sizes are scaled down from daily:
        daily 21d  ≈ hourly 147h  (21 × 7 trading hours)
        daily 63d  ≈ hourly 441h
        daily 5d   ≈ hourly 35h
    """
    c = df["Close"]
    o = df["Open"]
    h = df["High"]
    l = df["Low"]
    v = df["Volume"]

    out = pd.DataFrame(index=df.index)
    log_ret = np.log(c / c.shift(1))

    # ── MOMENTUM ─────────────────────────────────────────────────────────────
    out["rsi_14"]        = rsi(c, 14)
    out["rsi_50"]        = rsi(c, 50)   # slower RSI for hourly

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd  = ema12 - ema26
    out["macd_signal"]   = macd.ewm(span=9, adjust=False).mean()
    out["macd_hist"]     = winsorise(macd - out["macd_signal"])

    out["ppo"]           = winsorise(((ema12 - ema26) / (ema26 + 1e-9)) * 100)

    # Short-horizon momentum (hourly equivalents)
    out["momentum_7h"]   = winsorise(log_ret.rolling(7).sum())   # ~1 day
    out["momentum_35h"]  = winsorise(log_ret.rolling(35).sum())  # ~5 days
    out["momentum_147h"] = winsorise(log_ret.rolling(147).sum()) # ~21 days

    out["roc_7h"]        = winsorise(c.pct_change(7)   * 100)
    out["roc_35h"]       = winsorise(c.pct_change(35)  * 100)

    # ── MEAN REVERSION ───────────────────────────────────────────────────────
    ma_35  = c.rolling(35).mean()    # ~5 day MA
    ma_147 = c.rolling(147).mean()   # ~21 day MA
    ma_441 = c.rolling(441).mean()   # ~63 day MA

    out["dist_ma35"]     = winsorise((c - ma_35)  / (ma_35  + 1e-9))
    out["dist_ma147"]    = winsorise((c - ma_147) / (ma_147 + 1e-9))
    out["dist_ma441"]    = winsorise((c - ma_441) / (ma_441 + 1e-9))

    bb_std = c.rolling(147).std()
    bb_up  = ma_147 + 2 * bb_std
    bb_lo  = ma_147 - 2 * bb_std
    out["bb_position"]   = winsorise((c - bb_lo) / (bb_up - bb_lo + 1e-9))

    # 52-week high equivalent (252 trading days × 7 hours = 1764 hours)
    roll_max = c.rolling(1764, min_periods=441).max()
    out["pct_from_high"] = winsorise((c - roll_max) / (roll_max + 1e-9))

    # ── VOLATILITY ───────────────────────────────────────────────────────────
    out["vol_7h"]        = log_ret.rolling(7).std()   * np.sqrt(1764) * 100
    out["vol_35h"]       = log_ret.rolling(35).std()  * np.sqrt(1764) * 100
    out["vol_147h"]      = log_ret.rolling(147).std() * np.sqrt(1764) * 100
    out["vol_accel"]     = (out["vol_7h"] / (out["vol_35h"] + 1e-9)).clip(0, 5)

    # ATR
    tr    = pd.concat([h-l, (h-c.shift(1)).abs(), (l-c.shift(1)).abs()],
                      axis=1).max(axis=1)
    out["atr_norm"]      = zscore(tr.rolling(14).mean())

    # Vol-normalised return (Simons trick)
    vol_h = out["vol_35h"] / 100 / np.sqrt(1764)
    out["vol_norm_ret"]  = winsorise(log_ret / (vol_h + 1e-9))

    # GARCH proxy
    out["sq_ret_lag1"]   = (log_ret ** 2).shift(1)

    # ── OHLC STRUCTURE ───────────────────────────────────────────────────────
    out["overnight_gap"] = winsorise((o - c.shift(1)) / (c.shift(1) + 1e-9))
    out["oc_direction"]  = winsorise((c - o) / (o + 1e-9))

    body_top = pd.concat([o, c], axis=1).max(axis=1)
    body_bot = pd.concat([o, c], axis=1).min(axis=1)
    out["upper_wick"]    = winsorise((h - body_top) / (c + 1e-9))
    out["lower_wick"]    = winsorise((body_bot - l) / (c + 1e-9))
    out["hl_range"]      = winsorise((h - l) / (c + 1e-9))

    # ── VOLUME ───────────────────────────────────────────────────────────────
    vol_ma = v.rolling(35).mean()
    out["vol_ratio"]     = winsorise(v / (vol_ma + 1))

    obv    = (np.sign(log_ret) * v).cumsum()
    obv_ma = obv.rolling(35).mean()
    out["obv_signal"]    = winsorise((obv - obv_ma) / (obv_ma.abs() + 1))

    tp       = (h + l + c) / 3
    mf       = tp * v
    pos_flow = mf.where(tp > tp.shift(1), 0).rolling(14).sum()
    neg_flow = mf.where(tp < tp.shift(1), 0).rolling(14).sum()
    out["mfi"]           = 100 - (100 / (1 + pos_flow / (neg_flow + 1e-9)))

    clv = ((c - l) - (h - c)) / ((h - l) + 1e-9)
    out["chaikin_ad"]    = winsorise(zscore((clv * v).cumsum()))

    out["amihud"]        = winsorise(log_ret.abs() / ((c * v) + 1e-9) * 1e9)

    return out


# ── IC at multiple horizons ───────────────────────────────────────────────────
HORIZONS = [1, 4, 8, 24]   # hours ahead

def measure_ic_multi(df, sig_df):
    log_ret = np.log(df["Close"] / df["Close"].shift(1))
    skip    = set()
    cols    = [c for c in sig_df.columns if c not in skip]
    n       = len(sig_df) // 2   # test half only

    rows = []
    for col in cols:
        ics = {}
        for h in HORIZONS:
            fwd     = log_ret.rolling(h).sum().shift(-h)
            aligned = pd.DataFrame({
                "sig": sig_df[col].iloc[n:],
                "fwd": fwd.reindex(sig_df.index).iloc[n:]
            }).dropna()
            if len(aligned) < 50:
                ics[h] = np.nan
                continue
            ic, _ = spearmanr(aligned["sig"], aligned["fwd"])
            ics[h] = round(ic, 4)

        valid    = {h: v for h, v in ics.items() if not np.isnan(v)}
        best_h   = max(valid, key=lambda h: abs(valid[h])) if valid else None
        best_ic  = valid[best_h] if best_h else np.nan

        rows.append({
            "signal":   col,
            "ic_1h":    ics.get(1,  np.nan),
            "ic_4h":    ics.get(4,  np.nan),
            "ic_8h":    ics.get(8,  np.nan),
            "ic_24h":   ics.get(24, np.nan),
            "best_h":   best_h,
            "best_ic":  best_ic,
        })

    return pd.DataFrame(rows).sort_values("best_ic", key=abs, ascending=False)


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df     = fetch_googl_hourly()
    sig_df = compute_signals(df)
    ic_df  = measure_ic_multi(df, sig_df)

    print("── GOOGL HOURLY — IC BY HORIZON ─────────────────────────────────────")
    print(f"  {'Signal':<18} {'1h':>8} {'4h':>8} {'8h':>8} {'24h':>8} "
          f"{'Best':>6}  {'Pattern'}")
    print(f"  {'-'*72}")

    for _, row in ic_df.iterrows():
        def fmt(v):
            return f"{v:>+8.3f}" if not np.isnan(v) else f"{'---':>8}"
        bh = f"{row['best_h']}h" if row['best_h'] else "—"

        vals = [row[f"ic_{h}h"] for h in HORIZONS]
        v    = [x for x in vals if not np.isnan(x)]
        if len(v) >= 2:
            if v[0] < -0.02 and v[-1] > 0.02:
                pat = "rev→mom"
            elif v[0] > 0.02 and v[-1] < -0.02:
                pat = "mom→rev"
            elif all(x > 0.02 for x in v):
                pat = "always +"
            elif all(x < -0.02 for x in v):
                pat = "always -"
            elif abs(v[-1]) > abs(v[0]) * 1.3:
                pat = "grows"
            else:
                pat = "decays"
        else:
            pat = "—"

        print(f"  {row['signal']:<18} "
              f"{fmt(row['ic_1h'])} {fmt(row['ic_4h'])} "
              f"{fmt(row['ic_8h'])} {fmt(row['ic_24h'])} "
              f"{bh:>6}  {pat}")

    keep = ic_df[ic_df["best_ic"].abs() > 0.02]["signal"].tolist()
    print(f"\n  ✅  {len(keep)} signals confirmed on GOOGL hourly data")
    print(f"\n  Horizon vote:")
    from collections import Counter
    votes = Counter(row["best_h"] for _, row in ic_df.iterrows()
                    if row["best_h"] and abs(row["best_ic"]) > 0.02)
    for h, count in sorted(votes.items()):
        print(f"    {h}h : {count} signals peak here")
    winner = votes.most_common(1)[0][0] if votes else 24
    print(f"\n  → Best prediction horizon for GOOGL hourly: {winner}h")
    print(f"  → This is the target your Transformer will predict\n")

    # ── Plot ─────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle("GOOGL — Layer 1 Technical Signals", fontsize=13,
                 fontweight="bold")
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.5, wspace=0.35)

    # Panel 1 — price
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(df.index, df["Close"], lw=0.8, color="#2563eb")
    ax1.set_title("GOOGL hourly close")
    ax1.set_ylabel("Price ($)")
    ax1.tick_params(axis="x", rotation=30)

    # Panels 2-7 — top 6 signals
    top6 = ic_df.head(6)["signal"].tolist()
    axes_coords = [(1,0),(1,1),(1,2),(2,0),(2,1),(2,2)]

    for i, (sig, (r, c_)) in enumerate(zip(top6, axes_coords)):
        ax = fig.add_subplot(gs[r, c_])
        if sig in sig_df.columns:
            ax.plot(sig_df.index, sig_df[sig], lw=0.6, color="#7c3aed",
                    alpha=0.8)
            ax.axhline(0, color="gray", lw=0.5, ls="--")
            ic_val = ic_df[ic_df["signal"]==sig]["best_ic"].iloc[0]
            ax.set_title(f"{sig}\n(best IC: {ic_val:+.3f})", fontsize=8)
            ax.tick_params(axis="x", rotation=30, labelsize=6)

    plt.savefig("googl_layer1.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("  Saved: googl_layer1.png")

    # ── RandomForest model IC ─────────────────────────────────────────────────
    print("\n── LAYER 1 MODEL RESULTS (RandomForest on all signals) ──────────────")
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import StandardScaler

    feat_cols = [c for c in sig_df.columns if c in df.columns or c in sig_df.columns]
    feat_cols = list(sig_df.columns)

    target = df["Close"].pct_change(24).shift(-24)
    combined = sig_df.copy()
    combined["target"] = target
    combined = combined.dropna()

    # Time-based train/test split (no data leakage)
    split = int(len(combined) * 0.80)
    train = combined.iloc[:split]
    test  = combined.iloc[split:]

    X_train = train[feat_cols].fillna(0)
    y_train = train["target"]
    X_test  = test[feat_cols].fillna(0)
    y_test  = test["target"]

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    rf = RandomForestRegressor(n_estimators=100, max_depth=6,
                               random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    preds = rf.predict(X_test)

    model_ic, _ = spearmanr(preds, y_test)
    hit_rate    = np.mean(np.sign(preds) == np.sign(y_test)) * 100

    print(f"\n  Training rows : {len(train):,}")
    print(f"  Test rows     : {len(test):,}")
    print(f"\n  ┌─────────────────────────────────────┐")
    print(f"  │  RandomForest IC  (Layer 1) : {model_ic:+.3f} │")
    print(f"  │  Hit Rate                   : {hit_rate:.1f}%  │")
    print(f"  │  (random = 0.00, edge = 0.03)        │")
    print(f"  └─────────────────────────────────────┘")
    print(f"\n  Top 5 most important features:")
    importances = pd.Series(rf.feature_importances_,
                            index=feat_cols).sort_values(ascending=False)
    for feat, imp in importances.head(5).items():
        print(f"    {feat:<20} {imp:.3f}")

    print("\n  Layer 1 complete.")
    print("  Next: python googl_layer2_fundamentals.py")