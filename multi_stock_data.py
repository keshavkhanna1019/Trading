"""
multi_stock_data.py
--------------------
Step 1 of the cross-sectional system.

Downloads hourly data for all 74 stocks across 11 sectors,
computes the same 64 features as the GOOGL system for each,
and saves a combined dataset ready for the Transformer.

Output:
    multi_stock_features.parquet  — all features, all stocks
    multi_stock_meta.csv          — ticker metadata (sector, beta etc)

Run:
    pip install pyarrow fastparquet   (for parquet saving)
    python multi_stock_data.py

Takes ~15 minutes on first run (downloading 74 × 2yr hourly bars).
Subsequent runs are fast — data cached by yfinance.
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

import yfinance as yf
from scipy.stats import spearmanr
import time
import os

# ── Universe — 74 stocks across 11 sectors ───────────────────────────────────
UNIVERSE = {
    "technology":    ["AAPL","MSFT","GOOGL","NVDA","META",
                      "AVGO","ORCL","ADBE","CRM","INTC"],
    "healthcare":    ["JNJ","UNH","LLY","PFE","ABBV",
                      "MRK","TMO","ABT","DHR","BMY"],
    "financials":    ["JPM","BAC","WFC","GS","MS",
                      "BLK","C","AXP","USB","TFC"],
    "consumer_disc": ["AMZN","TSLA","HD","MCD","NKE",
                      "SBUX","TJX","LOW","BKNG","GM"],
    "industrials":   ["CAT","GE","BA","HON","UPS",
                      "RTX","LMT","DE","MMM","FDX"],
    "energy":        ["XOM","CVX","COP","SLB","EOG"],
    "utilities":     ["NEE","DUK","SO"],
    "realestate":    ["PLD","AMT","CCI"],
    "materials":     ["LIN","APD","NEM"],
    "etfs":          ["SPY","QQQ","IWM","GLD","TLT"],
    "crypto":        ["BTC-USD","ETH-USD"],
}

# Flat list of all tickers
ALL_TICKERS = [t for tickers in UNIVERSE.values() for t in tickers]

# Macro context tickers (downloaded but not traded)
MACRO_TICKERS = ["^VIX","^TNX","DX-Y.NYB","^IRX","^FVX"]


# ── Fetch hourly data ─────────────────────────────────────────────────────────
def fetch_ticker_hourly(ticker, retries=3):
    for attempt in range(retries):
        try:
            df = yf.download(ticker, period="2y", interval="1h",
                             auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[["Open","High","Low","Close","Volume"]].dropna()
            df.index = pd.to_datetime(df.index).tz_localize(None)
            if len(df) > 500:
                return df
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2)
    return None


def fetch_macro_daily():
    md = {}
    for sym in MACRO_TICKERS + ["SPY","QQQ","GLD","TLT"]:
        try:
            raw = yf.download(sym, start="2023-01-01", interval="1d",
                              auto_adjust=True, progress=False)
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            if not raw.empty:
                s = raw["Close"].copy()
                s.index = pd.to_datetime(s.index).tz_localize(None)
                md[sym] = s
        except:
            pass
    return pd.DataFrame(md)


# ── Feature computation ───────────────────────────────────────────────────────
def compute_features(df, ticker, macro_daily, sector):
    """
    Computes all 64 features for one ticker.
    Returns DataFrame with features + metadata columns.
    """
    c = df["Close"]; o = df["Open"]
    h = df["High"];  l = df["Low"];  v = df["Volume"]
    log_ret = np.log(c / c.shift(1))
    out = pd.DataFrame(index=df.index)

    def w(s, q=0.005):
        lo = s.quantile(q); hi = s.quantile(1-q)
        return s.clip(lo, hi)
    def zs(s, n=50):
        mu = s.rolling(n, min_periods=10).mean()
        sd = s.rolling(n, min_periods=10).std()
        return (s - mu) / (sd + 1e-9)
    def rsi_fn(x, n=14):
        d = x.diff()
        g = d.clip(lower=0).rolling(n).mean()
        ls = (-d.clip(upper=0)).rolling(n).mean()
        return 100 - 100 / (1 + g / (ls + 1e-9))

    # ── Technical ─────────────────────────────────────────────────────────────
    out["rsi_14"]        = rsi_fn(c, 14)
    out["rsi_50"]        = rsi_fn(c, 50)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd  = ema12 - ema26
    out["macd_signal"]   = macd.ewm(span=9, adjust=False).mean()
    out["macd_hist"]     = w(macd - out["macd_signal"])
    out["ppo"]           = w(((ema12-ema26)/(ema26+1e-9))*100)
    out["momentum_7h"]   = w(log_ret.rolling(7).sum())
    out["momentum_35h"]  = w(log_ret.rolling(35).sum())
    out["momentum_147h"] = w(log_ret.rolling(147).sum())
    out["roc_7h"]        = w(c.pct_change(7)*100)
    out["roc_35h"]       = w(c.pct_change(35)*100)
    ma35  = c.rolling(35).mean()
    ma147 = c.rolling(147).mean()
    ma441 = c.rolling(441).mean()
    out["dist_ma35"]     = w((c-ma35)/(ma35+1e-9))
    out["dist_ma147"]    = w((c-ma147)/(ma147+1e-9))
    out["dist_ma441"]    = w((c-ma441)/(ma441+1e-9))
    bb_s = c.rolling(147).std()
    out["bb_position"]   = w((c-(ma147-2*bb_s))/(4*bb_s+1e-9))
    roll_max = c.rolling(1764, min_periods=441).max()
    out["pct_from_high"] = w((c-roll_max)/(roll_max+1e-9))
    out["vol_7h"]        = log_ret.rolling(7).std()*np.sqrt(1764)*100
    out["vol_35h"]       = log_ret.rolling(35).std()*np.sqrt(1764)*100
    out["vol_147h"]      = log_ret.rolling(147).std()*np.sqrt(1764)*100
    out["vol_accel"]     = (out["vol_7h"]/(out["vol_35h"]+1e-9)).clip(0,5)
    tr = pd.concat([h-l,(h-c.shift(1)).abs(),(l-c.shift(1)).abs()],
                   axis=1).max(axis=1)
    out["atr_norm"]      = zs(tr.rolling(14).mean())
    vh = out["vol_35h"]/100/np.sqrt(1764)
    out["vol_norm_ret"]  = w(log_ret/(vh+1e-9))
    out["sq_ret_lag1"]   = (log_ret**2).shift(1)
    out["overnight_gap"] = w((o-c.shift(1))/(c.shift(1)+1e-9))
    out["oc_direction"]  = w((c-o)/(o+1e-9))
    bt  = pd.concat([o,c],axis=1).max(axis=1)
    bb2 = pd.concat([o,c],axis=1).min(axis=1)
    out["upper_wick"]    = w((h-bt)/(c+1e-9))
    out["lower_wick"]    = w((bb2-l)/(c+1e-9))
    out["hl_range"]      = w((h-l)/(c+1e-9))
    vol_ma = v.rolling(35).mean()
    out["vol_ratio"]     = w(v/(vol_ma+1))
    obv    = (np.sign(log_ret)*v).cumsum()
    obv_ma = obv.rolling(35).mean()
    out["obv_signal"]    = w((obv-obv_ma)/(obv_ma.abs()+1))
    tp  = (h+l+c)/3; mf = tp*v
    pf  = mf.where(tp>tp.shift(1),0).rolling(14).sum()
    nf  = mf.where(tp<tp.shift(1),0).rolling(14).sum()
    out["mfi"]           = 100-100/(1+pf/(nf+1e-9))
    clv = ((c-l)-(h-c))/((h-l)+1e-9)
    out["chaikin_ad"]    = w(zs((clv*v).cumsum()))
    out["amihud"]        = w(log_ret.abs()/((c*v)+1e-9)*1e9)

    # ── Macro (aligned from daily) ─────────────────────────────────────────
    def mac(sym, lag=1):
        if sym not in macro_daily.columns:
            return pd.Series(0.0, index=df.index)
        s = macro_daily[sym]
        z = (s - s.rolling(63,min_periods=21).mean()) / \
            (s.rolling(63,min_periods=21).std()+1e-9)
        return z.shift(lag).reindex(df.index,method="ffill").fillna(0)

    def mpc(sym, n, lag=1):
        if sym not in macro_daily.columns:
            return pd.Series(0.0, index=df.index)
        return macro_daily[sym].pct_change(n).shift(lag)\
                .reindex(df.index,method="ffill").fillna(0)

    out["vix_zscore"]    = mac("^VIX")
    out["vix_mom_21d"]   = mpc("^VIX", 21)
    out["vix_high"]      = (out["vix_zscore"] > 1).astype(float)
    out["dxy_mom_5d"]    = mpc("DX-Y.NYB", 5)
    out["dxy_mom_21d"]   = mpc("DX-Y.NYB", 21)
    out["dxy_zscore"]    = mac("DX-Y.NYB")

    if "SPY" in macro_daily.columns:
        spy_r = np.log(macro_daily["SPY"]/macro_daily["SPY"].shift(1))
        out["spy_ret_5d"]  = spy_r.rolling(5).sum().shift(1)\
                              .reindex(df.index,method="ffill").fillna(0)
        out["spy_ret_21d"] = spy_r.rolling(21).sum().shift(1)\
                              .reindex(df.index,method="ffill").fillna(0)
        out["spy_trend"]   = (macro_daily["SPY"] >
                               macro_daily["SPY"].rolling(63).mean())\
                              .astype(int).shift(1)\
                              .reindex(df.index,method="ffill").fillna(0)
        out["spy_vol_z"]   = mac("SPY")

    if "QQQ" in macro_daily.columns and "SPY" in macro_daily.columns:
        ratio = macro_daily["QQQ"]/macro_daily["SPY"]
        out["tech_rs_z"]   = mac("QQQ")   # proxy
        out["tech_rs_mom"] = mpc("QQQ", 21)

    if "TLT" in macro_daily.columns and "SPY" in macro_daily.columns:
        out["bond_eq_z"]   = ((macro_daily["TLT"]/macro_daily["SPY"])\
                               .pipe(lambda s: (s-s.rolling(63).mean())/
                                    (s.rolling(63).std()+1e-9))\
                               .shift(1)\
                               .reindex(df.index,method="ffill").fillna(0))

    if "GLD" in macro_daily.columns and "SPY" in macro_daily.columns:
        out["gold_spy_z"]  = ((macro_daily["GLD"]/macro_daily["SPY"])\
                               .pipe(lambda s: (s-s.rolling(63).mean())/
                                    (s.rolling(63).std()+1e-9))\
                               .shift(1)\
                               .reindex(df.index,method="ffill").fillna(0))

    if "^TNX" in macro_daily.columns:
        out["yield_10y_z"]   = mac("^TNX")
        out["yield_10y_mom"] = mpc("^TNX", 21)

    # ── Beta to SPY (from daily returns for stability) ─────────────────────
    if "SPY" in macro_daily.columns:
        spy_d = np.log(macro_daily["SPY"]/macro_daily["SPY"].shift(1))
        stock_d = np.log(c.resample("1D").last()/
                         c.resample("1D").last().shift(1))
        cov = stock_d.rolling(63,min_periods=21).cov(spy_d)
        var = spy_d.rolling(63,min_periods=21).var()
        beta_daily = (cov/(var+1e-9)).clip(-3,5)
        out["market_beta"] = beta_daily.reindex(
            df.index,method="ffill").fillna(1.0)
    else:
        out["market_beta"] = 1.0

    # ── Interaction features ──────────────────────────────────────────────
    if "momentum_147h" in out and "vix_high" in out:
        out["mom_x_lowvix"]  = out["momentum_147h"]*(1-out["vix_high"])
        out["mom_x_highvix"] = out["momentum_147h"]*out["vix_high"]
    if "market_beta" in out and "spy_trend" in out:
        out["beta_x_trend"]  = out["market_beta"]*out["spy_trend"]
        out["beta_x_novix"]  = out["market_beta"]*(1-out["vix_high"])
    if "pct_from_high" in out and "vix_high" in out:
        out["fall_x_vix"]    = out["pct_from_high"]*out["vix_high"]

    # ── Time features ────────────────────────────────────────────────────
    out["hour_sin"] = np.sin(2*np.pi*df.index.hour/24)
    out["hour_cos"] = np.cos(2*np.pi*df.index.hour/24)
    out["dow_sin"]  = np.sin(2*np.pi*df.index.dayofweek/5)
    out["dow_cos"]  = np.cos(2*np.pi*df.index.dayofweek/5)

    # ── Target: 24h forward log return ────────────────────────────────────
    out["target"]   = log_ret.rolling(24).sum().shift(-24)
    out["close"]    = c
    out["ticker"]   = ticker
    out["sector"]   = sector

    return out.replace([np.inf,-np.inf], np.nan)


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  MULTI-STOCK DATA PIPELINE")
    print(f"  Universe: {len(ALL_TICKERS)} stocks across 11 sectors")
    print("=" * 60)

    # Fetch macro data once
    print("\nFetching macro/context data...")
    macro_daily = fetch_macro_daily()
    print(f"  Macro columns: {list(macro_daily.columns)}")

    # Ticker → sector mapping
    ticker_sector = {t: s for s, tickers in UNIVERSE.items()
                     for t in tickers}

    # Process each ticker
    all_frames  = []
    meta_rows   = []
    failed      = []

    print(f"\nProcessing {len(ALL_TICKERS)} tickers...\n")
    print(f"  {'Ticker':<12} {'Bars':>6} {'Features':>10} {'Non-null target':>16}")
    print(f"  {'-'*48}")

    for i, ticker in enumerate(ALL_TICKERS):
        sector = ticker_sector[ticker]
        df = fetch_ticker_hourly(ticker)

        if df is None or len(df) < 500:
            print(f"  {ticker:<12} FAILED — insufficient data")
            failed.append(ticker)
            continue

        try:
            feat_df = compute_features(df, ticker, macro_daily, sector)

            # Drop rows with NaN target
            feat_df = feat_df.dropna(subset=["target"])

            # Fill remaining feature NaN with 0
            feat_cols = [c for c in feat_df.columns
                         if c not in ["target","close","ticker","sector"]]
            feat_df[feat_cols] = feat_df[feat_cols].fillna(0)

            n_rows    = len(feat_df)
            n_feats   = len(feat_cols)
            n_target  = feat_df["target"].notna().sum()

            print(f"  {ticker:<12} {n_rows:>6} {n_feats:>10} "
                  f"{n_target:>14} ({n_target/n_rows*100:.0f}%)")

            all_frames.append(feat_df)

            # Meta info
            try:
                info  = yf.Ticker(ticker).info
                beta  = info.get("beta", 1.0) or 1.0
                mcap  = info.get("marketCap", 0) or 0
                pe    = info.get("trailingPE", np.nan) or np.nan
            except:
                beta = 1.0; mcap = 0; pe = np.nan

            meta_rows.append({
                "ticker": ticker, "sector": sector,
                "beta": beta, "market_cap_bn": mcap/1e9,
                "pe_ratio": pe, "n_bars": n_rows,
            })

        except Exception as e:
            print(f"  {ticker:<12} ERROR: {e}")
            failed.append(ticker)

        # Small delay to avoid rate limiting
        if (i+1) % 10 == 0:
            time.sleep(1)

    # ── Combine and save ──────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Combining {len(all_frames)} ticker datasets...")

    combined = pd.concat(all_frames, axis=0)
    combined = combined.sort_index()

    print(f"\n  Combined dataset:")
    print(f"    Total rows    : {len(combined):,}")
    print(f"    Tickers       : {combined['ticker'].nunique()}")
    print(f"    Date range    : {combined.index.min().date()} → "
          f"{combined.index.max().date()}")
    print(f"    Features      : {len(feat_cols)}")
    print(f"    Failed tickers: {failed if failed else 'none'}")

    # Rows per sector
    print(f"\n  Rows per sector:")
    for sector, grp in combined.groupby("sector"):
        print(f"    {sector:<16} {len(grp):>8,} rows  "
              f"({grp['ticker'].nunique()} tickers)")

    # Save
    print(f"\n  Saving...")
    try:
        combined.to_parquet("multi_stock_features.parquet")
        print(f"  Saved: multi_stock_features.parquet")
    except ImportError:
        combined.to_pickle("multi_stock_features.pkl")
        print(f"  Saved: multi_stock_features.pkl "
              f"(install pyarrow for parquet format)")

    meta_df = pd.DataFrame(meta_rows)
    meta_df.to_csv("multi_stock_meta.csv", index=False)
    print(f"  Saved: multi_stock_meta.csv")

    # ── Quick IC sanity check ─────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  QUICK IC SANITY CHECK")
    print(f"  (confirms signals are still predictive cross-sectionally)")
    print(f"{'='*60}\n")

    test_signals = ["pct_from_high","momentum_147h","chaikin_ad",
                    "vix_zscore","dxy_mom_21d","vol_147h"]

    # Use last 30% as test
    n      = len(combined)
    test   = combined.iloc[int(n*0.7):]

    print(f"  {'Signal':<20} {'IC':>8}  Verdict")
    print(f"  {'-'*38}")
    for sig in test_signals:
        if sig not in test.columns:
            continue
        aligned = test[[sig,"target"]].dropna()
        if len(aligned) < 100:
            continue
        ic, _ = spearmanr(aligned[sig], aligned["target"])
        verdict = "✅" if abs(ic) > 0.02 else "⚠ "
        print(f"  {sig:<20} {ic:>+8.4f}  {verdict}")

    print(f"\n  Data pipeline complete.")
    print(f"  Next: python multi_stock_transformer.py")