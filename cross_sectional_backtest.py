"""
cross_sectional_backtest.py
----------------------------
Clean cross-sectional long/short backtest.
Reads directly from multi_stock_features.parquet — no downloads,
no timestamp bugs, no external data needed.

Strategy:
    Every hour, rank all 71 stocks by a composite signal score.
    Long top 7 (highest predicted return).
    Short bottom 7 (lowest predicted return).
    Actual return = target column already in parquet file.

Three models compared:
    1. Single signal   — pct_from_high only
    2. Composite score — weighted combination of top 5 signals
    3. GradBoost ML    — trained on all 58 features

Run:
    python cross_sectional_backtest.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import lightgbm as lgb


# ── Load data ─────────────────────────────────────────────────────────────────
def load_data():
    import os
    if os.path.exists("multi_stock_features.parquet"):
        df = pd.read_parquet("multi_stock_features.parquet")
    else:
        raise FileNotFoundError("Run multi_stock_data.py first.")

    meta_cols = ["target", "close", "ticker", "sector"]
    feat_cols = [c for c in df.columns if c not in meta_cols]

    # Drop crypto — very different volatility scale distorts rankings
    df = df[~df["ticker"].isin(["BTC-USD", "ETH-USD"])]

    print(f"  Loaded: {len(df):,} rows, {df['ticker'].nunique()} tickers")
    print(f"  Date range: {df.index.min().date()} → {df.index.max().date()}")
    print(f"  Features: {len(feat_cols)}")
    return df, feat_cols


# ── Cross-sectional rank transform ───────────────────────────────────────────
def cs_rank(df, signal_cols):
    """
    At each timestamp, convert raw signal values to cross-sectional ranks.
    This is the key transformation Simons used — not raw values but
    where each stock sits relative to all others at that moment.

    Output: -1 (worst ranked) to +1 (best ranked)
    """
    ranked = df.copy()
    for col in signal_cols:
        ranked[col] = df.groupby(level=0)[col].rank(pct=True) * 2 - 1
    return ranked


# ── Portfolio construction ────────────────────────────────────────────────────
def run_portfolio(df, score_col, top_n=7, bottom_n=7,
                  cost=0.0001, label="strategy"):
    """
    At each timestamp:
        - Rank stocks by score_col
        - Long top_n, short bottom_n
        - Return = mean(long targets) - mean(short targets) - costs
    Uses the target column already in the parquet file.
    No external data needed.
    """
    timestamps = df.index.unique().sort_values()
    rets  = []
    dates = []
    cs_ic_list = []

    prev_longs  = set()
    prev_shorts = set()

    for ts in timestamps:
        snap = df.loc[ts] if ts in df.index else None
        if snap is None or len(snap) < top_n + bottom_n:
            continue
        if isinstance(snap, pd.Series):
            continue

        # Drop rows with NaN target or score
        snap = snap.dropna(subset=[score_col, "target"])
        if len(snap) < top_n + bottom_n:
            continue

        snap_s  = snap.sort_values(score_col, ascending=False)
        longs   = set(snap_s.head(top_n)["ticker"].values)
        shorts  = set(snap_s.tail(bottom_n)["ticker"].values)

        long_ret  = snap_s.head(top_n)["target"].values
        short_ret = snap_s.tail(bottom_n)["target"].values

        if len(long_ret) == 0 or len(short_ret) == 0:
            continue

        # Cross-sectional IC at this timestamp
        ic, _ = spearmanr(snap_s[score_col].values,
                          snap_s["target"].values)
        if not np.isnan(ic):
            cs_ic_list.append(ic)

        # Transaction costs on changed positions
        new_l = longs - prev_longs
        new_s = shorts - prev_shorts
        n_trades = len(new_l) + len(new_s)
        costs_t  = n_trades * cost

        strat = np.nanmean(long_ret) - np.nanmean(short_ret) - costs_t

        if np.isnan(strat) or np.isinf(strat):
            continue

        rets.append(strat)
        dates.append(ts)
        prev_longs  = longs
        prev_shorts = shorts

    series   = pd.Series(rets, index=pd.DatetimeIndex(dates))
    mean_ic  = np.mean(cs_ic_list) if cs_ic_list else np.nan
    return series, mean_ic


# ── Performance metrics ───────────────────────────────────────────────────────
def metrics(rets, freq=252):
    """
    freq=252: number of INDEPENDENT return periods per year.
    We rebalance hourly but each target is a 24h forward return,
    so independent observations ≈ 252 trading days per year.
    """
    if len(rets) < 10:
        return {}
    cum     = (1 + rets).cumprod()
    total   = cum.iloc[-1] - 1
    # Annualise based on actual calendar time, not observation count
    n_days  = (rets.index[-1] - rets.index[0]).days
    n_years = max(n_days / 365.25, 0.01)
    ann_ret = (1 + total) ** (1 / n_years) - 1
    # Annualise vol using sqrt(252) — daily frequency for hourly observations
    ann_vol = rets.std() * np.sqrt(252)
    sharpe  = ann_ret / (ann_vol + 1e-9)
    max_dd  = ((cum - cum.cummax()) / cum.cummax()).min()
    down    = rets[rets < 0]
    sortino_vol = down.std() * np.sqrt(252) if len(down) > 0 else 1e-9
    sortino = ann_ret / (sortino_vol + 1e-9)
    return {
        "total%":   total   * 100,
        "annual%":  ann_ret * 100,
        "vol%":     ann_vol * 100,
        "sharpe":   sharpe,
        "sortino":  sortino,
        "max_dd%":  max_dd  * 100,
        "win%":     (rets > 0).mean() * 100,
        "n_trades": len(rets),
    }


# ── Train GradBoost + LightGBM on train split ─────────────────────────────────
def train_models(df_train, feat_cols):
    """
    Train ML models on the training period.
    Returns fitted models and scaler.
    """
    print("\n  Training ML models...")

    # Cross-sectional rank transform on training data
    X_raw = df_train[feat_cols].copy()
    for col in feat_cols:
        X_raw[col] = df_train.groupby(level=0)[col].rank(pct=True) * 2 - 1
    X_raw = X_raw.fillna(0)

    y = df_train["target"].values
    X = X_raw.values

    # Remove rows where target is NaN
    mask = ~np.isnan(y)
    X, y = X[mask], y[mask]

    scaler  = StandardScaler()
    X_sc    = scaler.fit_transform(X)

    # LightGBM — fast, strong
    lgb_model = lgb.LGBMRegressor(
        n_estimators=300, learning_rate=0.05,
        max_depth=4, min_child_samples=20,
        subsample=0.8, colsample_bytree=0.7,
        random_state=42, verbose=-1
    )
    lgb_model.fit(X_sc, y)
    print(f"    LightGBM trained on {len(y):,} samples")

    # GradBoost — sklearn baseline
    gb_model = GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.05,
        max_depth=4, min_samples_leaf=20,
        subsample=0.8, random_state=42
    )
    gb_model.fit(X_sc, y)
    print(f"    GradBoost trained on {len(y):,} samples")

    return lgb_model, gb_model, scaler


def add_ml_predictions(df_test, feat_cols, lgb_model, gb_model, scaler):
    """Add ML model predictions as new score columns."""
    X_raw = df_test[feat_cols].copy().fillna(0)
    # Cross-sectional rank transform
    for col in feat_cols:
        X_raw[col] = df_test.groupby(level=0)[col].rank(pct=True) * 2 - 1
    X_raw = X_raw.fillna(0)

    X_sc = scaler.transform(X_raw.values)
    # Clip extreme values that cause NaN in tree models
    X_sc = np.clip(X_sc, -10, 10)

    df_test = df_test.copy()
    lgb_pred = lgb_model.predict(X_sc)
    gb_pred  = gb_model.predict(X_sc)

    df_test["lgbm_score"]     = lgb_pred
    df_test["gb_score"]       = gb_pred
    df_test["ensemble_score"] = (lgb_pred + gb_pred) / 2

    # Cross-sectional rank the ML scores too
    # This ensures ML predictions are comparable across timestamps
    for col in ["lgbm_score", "gb_score", "ensemble_score"]:
        df_test[f"{col}_rank"] = (
            df_test.groupby(level=0)[col].rank(pct=True) * 2 - 1
        )

    return df_test


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  CROSS-SECTIONAL BACKTEST")
    print("  Long top 7 / Short bottom 7 — 71 stocks")
    print("=" * 60)

    print("\nLoading data...")
    df, feat_cols = load_data()

    # ── Walk-forward split ────────────────────────────────────────────────────
    all_dates = df.index.unique().sort_values()
    split_d   = all_dates[int(len(all_dates) * 0.70)]

    df_train = df[df.index <  split_d]
    df_test  = df[df.index >= split_d]

    print(f"\n  Train: {df_train.index.min().date()} → "
          f"{df_train.index.max().date()}  ({len(df_train):,} rows)")
    print(f"  Test : {df_test.index.min().date()} → "
          f"{df_test.index.max().date()}  ({len(df_test):,} rows)")

    # ── Find features with real cross-sectional variance ─────────────────────
    print("\nIdentifying cross-sectionally variable features...")
    # Sample 50 timestamps and check which features vary across stocks
    sample_ts = df_test.index.unique()[::20][:50]
    good_feats = []
    for col in feat_cols:
        variances = []
        for ts in sample_ts:
            if ts in df_test.index:
                snap = df_test.loc[ts]
                if isinstance(snap, pd.DataFrame) and len(snap) > 5:
                    variances.append(snap[col].std())
        mean_var = np.mean(variances) if variances else 0
        if mean_var > 0.001:
            good_feats.append(col)
    print(f"  {len(good_feats)} features with real cross-sectional variance")
    print(f"  (dropped {len(feat_cols)-len(good_feats)} constant/near-zero features)")
    print(f"  Good features: {good_feats[:10]}...")

    # ── Composite signal score (no ML) ────────────────────────────────────────
    print("\nBuilding composite signal score...")
    df_test = df_test.copy()

    # Use only features confirmed to work cross-sectionally
    # These showed IC > 0.02 in the sanity check AND have real variance
    cs_signals = {
        "chaikin_ad":   -1.0,   # IC -0.030, invert: accumulation = better
        "dist_ma35":    -1.0,   # mean reversion: far below MA = bounce
        "rsi_14":       -0.8,   # invert: oversold = better
        "obv_signal":   -0.7,   # volume accumulation
        "mfi":          -0.6,   # money flow
    }

    # Only use signals that have variance in test data
    for col in list(cs_signals.keys()):
        if col not in good_feats:
            del cs_signals[col]
            print(f"  Dropped {col} — no cross-sectional variance")

    for col in cs_signals:
        df_test[f"{col}_rank"] = (
            df_test.groupby(level=0)[col].rank(pct=True) * 2 - 1
        )

    if cs_signals:
        df_test["composite_score"] = sum(
            df_test[f"{col}_rank"] * w
            for col, w in cs_signals.items()
            if f"{col}_rank" in df_test.columns
        )
        # Use chaikin_ad rank as single signal (most reliable)
        df_test["single_signal_rank"] = df_test.get(
            "chaikin_ad_rank",
            df_test[f"{list(cs_signals.keys())[0]}_rank"]
        )
    else:
        df_test["composite_score"]   = 0
        df_test["single_signal_rank"]= 0

    # ── Train ML models on good features only ────────────────────────────────
    lgb_model, gb_model, scaler = train_models(df_train, good_feats)
    df_test = add_ml_predictions(df_test, good_feats,
                                  lgb_model, gb_model, scaler)

    # ── Run all strategies ────────────────────────────────────────────────────
    print("\nRunning backtests...")
    strategies = {
        "Single signal (chaikin_ad)": "single_signal_rank",
        "Composite (5 signals)":      "composite_score",
        "GradBoost ML":               "gb_score_rank",
        "LightGBM ML":                "lgbm_score_rank",
        "Ensemble ML":                "ensemble_score_rank",
    }

    results = {}
    for name, score_col in strategies.items():
        if score_col not in df_test.columns:
            print(f"  Skipping {name} — column missing")
            continue
        port, cs_ic = run_portfolio(df_test, score_col)
        m = metrics(port)
        results[name] = {"port": port, "metrics": m, "cs_ic": cs_ic}
        print(f"  {name:<30} "
              f"Sharpe={m.get('sharpe',0):+.2f}  "
              f"Ann={m.get('annual%',0):+.1f}%  "
              f"CS-IC={cs_ic:+.4f}")

    # ── Feature importance ────────────────────────────────────────────────────
    print(f"\n── TOP 15 FEATURES (LightGBM) ────────────────────────────────────")
    imp = dict(zip(good_feats, lgb_model.feature_importances_))
    ranked_imp = sorted(imp.items(), key=lambda x: x[1], reverse=True)
    print(f"  {'Feature':<25} {'Importance':>10}  Bar")
    print(f"  {'-'*55}")
    for feat, val in ranked_imp[:15]:
        bar = "█" * int(val / max(imp.values()) * 30)
        print(f"  {feat:<25} {val:>10.0f}  {bar}")

    # ── Summary table ─────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  RESULTS SUMMARY — TEST PERIOD")
    print(f"{'='*60}")
    print(f"\n  {'Strategy':<25} {'Sharpe':>8} {'Annual%':>9} "
          f"{'MaxDD%':>9} {'Win%':>7} {'CS-IC':>8}")
    print(f"  {'-'*65}")

    for name, res in results.items():
        m  = res["metrics"]
        ic = res["cs_ic"]
        verdict = "✅" if m.get("sharpe", 0) > 0.5 else \
                  "⚠ " if m.get("sharpe", 0) > 0 else "❌"
        print(f"  {verdict} {name:<28} "
              f"{m.get('sharpe',0):>+8.2f} "
              f"{m.get('annual%',0):>+8.1f}% "
              f"{m.get('max_dd%',0):>+8.1f}% "
              f"{m.get('win%',0):>6.1f}% "
              f"{ic:>+8.4f}")

    best_name = max(results, key=lambda k: results[k]["metrics"].get("sharpe", -99))
    best      = results[best_name]
    print(f"\n  Best model: {best_name}  "
          f"Sharpe {best['metrics'].get('sharpe',0):+.2f}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    colors = {
        "Single signal (chaikin_ad)": "#94a3b8",
        "Composite (5 signals)":      "#f59e0b",
        "GradBoost ML":               "#16a34a",
        "LightGBM ML":                "#2563eb",
        "Ensemble ML":                "#7c3aed",
    }

    fig = plt.figure(figsize=(16, 14))
    fig.suptitle("Cross-Sectional Long/Short Strategy — 71 Stocks",
                 fontsize=13, fontweight="bold")
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.5, wspace=0.35)

    # Cumulative returns
    ax1 = fig.add_subplot(gs[0, :])
    for name, res in results.items():
        port = res["port"]
        if len(port) < 10:
            continue
        cum = (1 + port).cumprod()
        ax1.plot(cum.index, cum.values, lw=1.5,
                 color=colors.get(name, "#888"),
                 label=f"{name} (Sharpe={res['metrics'].get('sharpe',0):+.2f})")
    ax1.axhline(1.0, color="gray", lw=0.5)
    ax1.set_title("Cumulative return — all strategies vs starting capital")
    ax1.set_ylabel("Portfolio value (start=1.0)")
    ax1.legend(fontsize=8, loc="upper left")
    ax1.tick_params(axis="x", rotation=30)

    # Sharpe comparison
    ax2 = fig.add_subplot(gs[1, 0])
    names_clean = [n.replace("\n"," ") for n in results.keys()]
    sharpes     = [results[n]["metrics"].get("sharpe",0) for n in results]
    bar_colors  = ["#16a34a" if s > 0.5 else
                   "#f59e0b" if s > 0 else "#dc2626"
                   for s in sharpes]
    ax2.bar(range(len(names_clean)), sharpes,
            color=bar_colors, alpha=0.85)
    ax2.axhline(0,   color="gray",  lw=0.5)
    ax2.axhline(0.5, color="green", lw=1, ls=":", label="Sharpe 0.5")
    ax2.axhline(1.0, color="green", lw=1.5, ls="--", label="Sharpe 1.0")
    ax2.set_xticks(range(len(names_clean)))
    ax2.set_xticklabels(names_clean, rotation=20, fontsize=7)
    ax2.set_title("Sharpe ratio comparison")
    ax2.set_ylabel("Sharpe")
    ax2.legend(fontsize=8)

    # CS-IC comparison
    ax3 = fig.add_subplot(gs[1, 1])
    cs_ics = [results[n]["cs_ic"] for n in results]
    ax3.bar(range(len(names_clean)), cs_ics,
            color=bar_colors, alpha=0.85)
    ax3.axhline(0,    color="gray",  lw=0.5)
    ax3.axhline(0.03, color="green", lw=1, ls=":", label="IC 0.03")
    ax3.set_xticks(range(len(names_clean)))
    ax3.set_xticklabels(names_clean, rotation=20, fontsize=7)
    ax3.set_title("Cross-sectional IC comparison")
    ax3.set_ylabel("IC")
    ax3.legend(fontsize=8)

    ax4 = fig.add_subplot(gs[2, 0])
    best_port = best["port"]
    if len(best_port) > 10:
        cum   = (1 + best_port).cumprod()
        dd    = (cum - cum.cummax()) / cum.cummax() * 100
        ax4.fill_between(dd.index, dd.values, 0,
                         alpha=0.4, color="#dc2626")
        ax4.set_title(f"Drawdown — {best_name} "
                      f"(max: {best['metrics'].get('max_dd%',0):.1f}%)")
        ax4.set_ylabel("Drawdown %")
        ax4.tick_params(axis="x", rotation=30)

    ax5 = fig.add_subplot(gs[2, 1])
    if len(best_port) > 10:
        monthly = best_port.resample("ME").sum() * 100
        c5 = ["#16a34a" if r > 0 else "#dc2626" for r in monthly.values]
        ax5.bar(monthly.index, monthly.values,
                color=c5, alpha=0.85, width=20)
        ax5.axhline(0, color="gray", lw=0.5)
        ax5.set_title(f"Monthly returns — {best_name} (%)")
        ax5.set_ylabel("Return %")
        ax5.tick_params(axis="x", rotation=30)

    plt.savefig("cross_sectional_results.png", dpi=120,
                bbox_inches="tight")
    plt.close()
    print(f"\n  Saved: cross_sectional_results.png")
    print(f"\n  Run next: python lgbm_ranker.py")