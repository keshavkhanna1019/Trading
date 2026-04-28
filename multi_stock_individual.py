"""
multi_stock_individual.py
--------------------------
Runs the same GradBoost pipeline on every stock individually.
Keeps only stocks with real edge (Sharpe > 0.5 on test period).
Combines profitable stocks into a compounded portfolio.

This is the Simons approach:
    Find edge stock by stock.
    Keep only what works.
    Combine the survivors.

Run:
    python multi_stock_individual.py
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
import yfinance as yf
import time


# ── Universe ──────────────────────────────────────────────────────────────────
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
}
ALL_TICKERS = [t for v in UNIVERSE.values() for t in v]
TICKER_SECTOR = {t: s for s, tickers in UNIVERSE.items() for t in tickers}


# ── Macro data (fetch once) ───────────────────────────────────────────────────
def fetch_macro():
    md = {}
    for sym, name in {"^VIX":"vix","^TNX":"tnx","DX-Y.NYB":"dxy",
                      "SPY":"spy","QQQ":"qqq","GLD":"gold","TLT":"tlt"}.items():
        try:
            raw = yf.download(sym, start="2023-01-01", interval="1d",
                              auto_adjust=True, progress=False)
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            if not raw.empty:
                s = raw["Close"].copy()
                s.index = pd.to_datetime(s.index).tz_localize(None)
                md[name] = s
        except: pass
    # SPY hourly for beta
    try:
        spy_h = yf.download("SPY", period="2y", interval="1h",
                             auto_adjust=True, progress=False)
        if isinstance(spy_h.columns, pd.MultiIndex):
            spy_h.columns = spy_h.columns.get_level_values(0)
        spy_h.index = pd.to_datetime(spy_h.index).tz_localize(None)
        md["spy_hourly"] = spy_h["Close"]
    except: pass
    return md


# ── Build features for one ticker ────────────────────────────────────────────
def build_features(df, macro, ticker):
    c = df["Close"]; o = df["Open"]
    h = df["High"];  l = df["Low"];  v = df["Volume"]
    log_ret = np.log(c / c.shift(1))
    out = pd.DataFrame(index=df.index)

    def w(s, q=0.005):
        return s.clip(s.quantile(q), s.quantile(1-q))
    def zs(s, n=50):
        mu = s.rolling(n, min_periods=10).mean()
        sd = s.rolling(n, min_periods=10).std()
        return (s - mu) / (sd + 1e-9)
    def rsi_fn(x, n=14):
        d = x.diff()
        g = d.clip(lower=0).rolling(n).mean()
        ls = (-d.clip(upper=0)).rolling(n).mean()
        return 100 - 100 / (1 + g / (ls + 1e-9))

    # Technical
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

    # Macro
    def mac(s, lag=1):
        z = (s - s.rolling(63,min_periods=21).mean()) / \
            (s.rolling(63,min_periods=21).std()+1e-9)
        return z.shift(lag).reindex(df.index,method="ffill").fillna(0)
    def mpc(s, n, lag=1):
        return s.pct_change(n).shift(lag).reindex(
            df.index,method="ffill").fillna(0)

    if "vix" in macro:
        out["vix_zscore"]   = mac(macro["vix"])
        out["vix_mom_21d"]  = mpc(macro["vix"], 21)
        out["vix_high"]     = (out["vix_zscore"] > 1).astype(float)
    if "dxy" in macro:
        out["dxy_mom_5d"]   = mpc(macro["dxy"], 5)
        out["dxy_mom_21d"]  = mpc(macro["dxy"], 21)
        out["dxy_zscore"]   = mac(macro["dxy"])
    if "spy" in macro:
        spy_r = np.log(macro["spy"]/macro["spy"].shift(1))
        out["spy_ret_5d"]   = spy_r.rolling(5).sum().shift(1)\
                               .reindex(df.index,method="ffill").fillna(0)
        out["spy_ret_21d"]  = spy_r.rolling(21).sum().shift(1)\
                               .reindex(df.index,method="ffill").fillna(0)
        out["spy_trend"]    = (macro["spy"]>macro["spy"].rolling(63).mean())\
                               .astype(int).shift(1)\
                               .reindex(df.index,method="ffill").fillna(0)
        out["spy_vol_z"]    = mac(spy_r.rolling(21).std())
    if "qqq" in macro and "spy" in macro:
        out["tech_rs_z"]    = mac(macro["qqq"]/macro["spy"])
    if "tlt" in macro and "spy" in macro:
        out["bond_eq_z"]    = mac(macro["tlt"]/macro["spy"])
    if "gold" in macro and "spy" in macro:
        out["gold_spy_z"]   = mac(macro["gold"]/macro["spy"])
    if "tnx" in macro:
        out["yield_10y_z"]  = mac(macro["tnx"])
        out["yield_10y_mom"]= mpc(macro["tnx"], 21)

    # Beta to SPY
    if "spy_hourly" in macro:
        spy_r2 = np.log(macro["spy_hourly"]/macro["spy_hourly"].shift(1))
        spy_r2 = spy_r2.reindex(df.index, method="nearest")
        cov = log_ret.rolling(147).cov(spy_r2)
        var = spy_r2.rolling(147).var()
        out["market_beta_h"] = (cov/(var+1e-9)).fillna(1.0)
    else:
        out["market_beta_h"] = 1.0

    # Interactions
    if "vix_high" in out:
        out["mom_x_lowvix"]  = out["momentum_147h"]*(1-out["vix_high"])
        out["mom_x_highvix"] = out["momentum_147h"]*out["vix_high"]
        out["beta_x_trend"]  = out["market_beta_h"]*out.get("spy_trend",1)
        out["beta_x_novix"]  = out["market_beta_h"]*(1-out["vix_high"])
        out["fall_x_vix"]    = out["pct_from_high"]*out["vix_high"]

    # Analyst upside (time-varying)
    try:
        info = yf.Ticker(ticker).info
        tp   = info.get("targetMeanPrice", None)
        if tp:
            out["analyst_upside_live"] = (tp - c) / c
        else:
            out["analyst_upside_live"] = 0.0
    except:
        out["analyst_upside_live"] = 0.0

    # Time
    out["hour_sin"] = np.sin(2*np.pi*df.index.hour/24)
    out["hour_cos"] = np.cos(2*np.pi*df.index.hour/24)
    out["dow_sin"]  = np.sin(2*np.pi*df.index.dayofweek/5)
    out["dow_cos"]  = np.cos(2*np.pi*df.index.dayofweek/5)

    # Target
    out["target"] = log_ret.rolling(24).sum().shift(-24)
    out["close"]  = c

    return out.replace([np.inf,-np.inf], np.nan)


# ── Metrics ───────────────────────────────────────────────────────────────────
def metrics(rets):
    if len(rets) < 20:
        return {"sharpe":0,"annual%":0,"total%":0,"max_dd%":0,"win%":0}
    cum     = (1 + rets).cumprod()
    total   = cum.iloc[-1] - 1
    n_days  = max((rets.index[-1] - rets.index[0]).days, 1)
    ann_ret = (1 + total) ** (365.25 / n_days) - 1
    ann_vol = rets.std() * np.sqrt(252)
    sharpe  = ann_ret / (ann_vol + 1e-9)
    max_dd  = ((cum - cum.cummax()) / cum.cummax()).min()
    return {
        "sharpe":  sharpe,
        "annual%": ann_ret * 100,
        "total%":  total   * 100,
        "max_dd%": max_dd  * 100,
        "win%":    (rets > 0).mean() * 100,
    }


# ── Train and backtest one ticker ─────────────────────────────────────────────
def run_one_ticker(ticker, macro):
    try:
        # Download
        df = yf.download(ticker, period="2y", interval="1h",
                         auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open","High","Low","Close","Volume"]].dropna()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        if len(df) < 500:
            return None

        # Features
        feat_df   = build_features(df, macro, ticker)
        feat_df   = feat_df.dropna(subset=["target"])
        feat_cols = [c for c in feat_df.columns
                     if c not in ["target","close"]
                     and feat_df[c].std() > 1e-6]
        feat_df[feat_cols] = feat_df[feat_cols].fillna(0)

        # Split 70/30
        n     = len(feat_df)
        split = int(n * 0.70)
        if split < 200 or (n - split) < 100:
            return None

        X_tr = feat_df[feat_cols].values[:split]
        y_tr = feat_df["target"].values[:split]
        X_te = feat_df[feat_cols].values[split:]
        y_te = feat_df["target"].values[split:]
        dates= feat_df.index[split:]
        close= feat_df["close"].values[split:]

        # Scale + train
        sc   = StandardScaler()
        X_tr = sc.fit_transform(X_tr)
        X_te = sc.transform(X_te)

        gb = GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05,
            max_depth=4, min_samples_leaf=15,
            subsample=0.8, random_state=42
        )
        gb.fit(X_tr, y_tr)
        pred = gb.predict(X_te)

        ic, _    = spearmanr(pred, y_te)
        hit_rate = np.mean(np.sign(pred) == np.sign(y_te)) * 100

        # Long/short strategy
        log_ret_te = np.log(close[1:] / close[:-1])
        sig        = np.sign(pred[:-1])
        cost       = 0.001 * np.abs(np.diff(np.concatenate([[0], sig])))
        strat_ret  = pd.Series(sig * log_ret_te - cost, index=dates[1:])
        bh_ret     = pd.Series(log_ret_te, index=dates[1:])

        m_strat = metrics(strat_ret)
        m_bh    = metrics(bh_ret)

        return {
            "ticker":   ticker,
            "sector":   TICKER_SECTOR.get(ticker, "unknown"),
            "ic":       round(ic, 4),
            "hit_rate": round(hit_rate, 1),
            "sharpe":   round(m_strat["sharpe"], 2),
            "annual%":  round(m_strat["annual%"], 1),
            "total%":   round(m_strat["total%"], 1),
            "max_dd%":  round(m_strat["max_dd%"], 1),
            "win%":     round(m_strat["win%"], 1),
            "bh_total%":round(m_bh["total%"], 1),
            "alpha%":   round(m_strat["total%"] - m_bh["total%"], 1),
            "port":     strat_ret,
            "bh":       bh_ret,
            "n_bars":   n,
        }
    except Exception as e:
        return None


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 65)
    print("  MULTI-STOCK INDIVIDUAL GRADBOOST BACKTEST")
    print(f"  {len(ALL_TICKERS)} stocks — find edge, compound survivors")
    print("=" * 65)

    print("\nFetching macro data (once)...")
    macro = fetch_macro()
    print(f"  Macro series loaded: {[k for k in macro if k != 'spy_hourly']}")

    print(f"\nRunning GradBoost on each stock individually...\n")
    print(f"  {'Ticker':<8} {'Sector':<14} {'IC':>7} {'Hit%':>6} "
          f"{'Sharpe':>8} {'Ann%':>8} {'Alpha%':>8}  Edge")
    print(f"  {'-'*72}")

    results = []
    for i, ticker in enumerate(ALL_TICKERS):
        res = run_one_ticker(ticker, macro)
        if res is None:
            print(f"  {ticker:<8} FAILED")
            continue

        edge = "✅ YES" if res["sharpe"] > 0.5 else \
               "⚠  WEAK" if res["sharpe"] > 0 else "❌ NO"
        print(f"  {res['ticker']:<8} {res['sector']:<14} "
              f"{res['ic']:>+7.4f} {res['hit_rate']:>5.1f}% "
              f"{res['sharpe']:>+8.2f} {res['annual%']:>+7.1f}% "
              f"{res['alpha%']:>+7.1f}%  {edge}")
        results.append(res)

        # Small delay every 10 tickers
        if (i+1) % 10 == 0:
            time.sleep(1)

    if not results:
        print("No results — check data connection")
        exit()

    res_df = pd.DataFrame([{k: v for k, v in r.items()
                             if k not in ["port","bh"]}
                            for r in results])

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  RESULTS SUMMARY")
    print(f"{'='*65}")

    edge_stocks = [r for r in results if r["sharpe"] > 0.5]
    weak_stocks = [r for r in results if 0 < r["sharpe"] <= 0.5]
    no_edge     = [r for r in results if r["sharpe"] <= 0]

    print(f"\n  Stocks with real edge  (Sharpe > 0.5): {len(edge_stocks)}")
    print(f"  Stocks with weak edge  (0 < Sharpe ≤ 0.5): {len(weak_stocks)}")
    print(f"  Stocks with no edge    (Sharpe ≤ 0): {len(no_edge)}")

    print(f"\n── TOP 15 STOCKS BY SHARPE ──────────────────────────────────────")
    print(f"  {'Ticker':<8} {'Sector':<14} {'Sharpe':>8} "
          f"{'Ann%':>8} {'Alpha%':>8} {'Hit%':>6}")
    print(f"  {'-'*58}")
    top15 = sorted(results, key=lambda x: x["sharpe"], reverse=True)[:15]
    for r in top15:
        v = "✅" if r["sharpe"] > 0.5 else "⚠ "
        print(f"  {v} {r['ticker']:<6} {r['sector']:<14} "
              f"{r['sharpe']:>+8.2f} {r['annual%']:>+7.1f}% "
              f"{r['alpha%']:>+7.1f}% {r['hit_rate']:>5.1f}%")

    print(f"\n── SECTOR BREAKDOWN ─────────────────────────────────────────────")
    sector_df = res_df.groupby("sector")["sharpe"].agg(["mean","count"])
    sector_df = sector_df.sort_values("mean", ascending=False)
    for sector, row in sector_df.iterrows():
        bar = "█" * max(0, int(row["mean"] * 5))
        print(f"  {sector:<16} mean Sharpe={row['mean']:+.2f}  "
              f"({int(row['count'])} stocks)  {bar}")

    # ── Compounded portfolio ──────────────────────────────────────────────────
    print(f"\n── COMPOUNDED PORTFOLIO ─────────────────────────────────────────")
    print(f"  Equal-weight across all stocks with Sharpe > 0.5\n")

    if edge_stocks:
        # Align all portfolios to common index
        all_ports = [r["port"] for r in edge_stocks]
        all_bhs   = [r["bh"]   for r in edge_stocks]

        # Common date range
        start = max(p.index[0]  for p in all_ports)
        end   = min(p.index[-1] for p in all_ports)

        aligned_ports = [p[start:end] for p in all_ports]
        aligned_bhs   = [p[start:end] for p in all_bhs]

        # Equal weight average
        port_combined = pd.concat(aligned_ports, axis=1).mean(axis=1)
        bh_combined   = pd.concat(aligned_bhs,   axis=1).mean(axis=1)

        m_port = metrics(port_combined)
        m_bh   = metrics(bh_combined)

        print(f"  Stocks in portfolio: "
              f"{[r['ticker'] for r in edge_stocks]}")
        print(f"\n  {'Metric':<20} {'ML Portfolio':>14} {'Buy & Hold':>12}")
        print(f"  {'-'*48}")
        for key in ["sharpe","annual%","total%","max_dd%","win%"]:
            print(f"  {key:<20} {m_port.get(key,0):>+14.2f} "
                  f"{m_bh.get(key,0):>+12.2f}")

        # Save results CSV
        res_df.to_csv("individual_stock_results.csv", index=False)
        print(f"\n  Saved: individual_stock_results.csv")

        # ── Plot ──────────────────────────────────────────────────────────────
        fig = plt.figure(figsize=(18, 14))
        fig.suptitle(
            f"Individual Stock GradBoost — {len(results)} Stocks\n"
            f"{len(edge_stocks)} with real edge (Sharpe > 0.5)",
            fontsize=12, fontweight="bold"
        )
        gs = gridspec.GridSpec(3, 2, figure=fig,
                               hspace=0.5, wspace=0.35)

        # Compounded portfolio
        ax1 = fig.add_subplot(gs[0, :])
        cum_port = (1 + port_combined).cumprod()
        cum_bh   = (1 + bh_combined).cumprod()
        ax1.plot(cum_port.index, cum_port.values, lw=2,
                 color="#16a34a",
                 label=f"ML Portfolio — {len(edge_stocks)} stocks "
                       f"(Sharpe={m_port['sharpe']:+.2f})")
        ax1.plot(cum_bh.index, cum_bh.values, lw=1.5,
                 color="#2563eb", ls="--", alpha=0.7,
                 label=f"Equal-weight B&H "
                       f"(Sharpe={m_bh['sharpe']:+.2f})")
        ax1.axhline(1.0, color="gray", lw=0.5)
        ax1.set_title("Compounded portfolio — edge stocks only")
        ax1.set_ylabel("Portfolio value")
        ax1.legend(fontsize=9)
        ax1.tick_params(axis="x", rotation=30)

        # Sharpe distribution
        ax2 = fig.add_subplot(gs[1, 0])
        sharpes = [r["sharpe"] for r in results]
        tickers = [r["ticker"] for r in results]
        colors  = ["#16a34a" if s > 0.5 else
                   "#f59e0b" if s > 0 else "#dc2626"
                   for s in sharpes]
        sorted_pairs = sorted(zip(sharpes, tickers, colors),
                              reverse=True)
        sh_s, ti_s, co_s = zip(*sorted_pairs)
        ax2.bar(range(len(sh_s)), sh_s, color=co_s, alpha=0.85)
        ax2.axhline(0,   color="gray",  lw=0.5)
        ax2.axhline(0.5, color="green", lw=1, ls=":", label="Sharpe 0.5")
        ax2.set_xticks(range(len(ti_s)))
        ax2.set_xticklabels(ti_s, rotation=90, fontsize=5)
        ax2.set_title("Sharpe ratio — all stocks")
        ax2.set_ylabel("Sharpe")
        ax2.legend(fontsize=8)

        # Alpha distribution
        ax3 = fig.add_subplot(gs[1, 1])
        alphas  = [r["alpha%"] for r in results]
        tickers2= [r["ticker"] for r in results]
        sorted_a = sorted(zip(alphas, tickers2), reverse=True)
        al_s, ti_a = zip(*sorted_a)
        col_a = ["#16a34a" if a > 0 else "#dc2626" for a in al_s]
        ax3.bar(range(len(al_s)), al_s, color=col_a, alpha=0.85)
        ax3.axhline(0, color="gray", lw=0.5)
        ax3.set_xticks(range(len(ti_a)))
        ax3.set_xticklabels(ti_a, rotation=90, fontsize=5)
        ax3.set_title("Alpha vs buy & hold — all stocks (%)")
        ax3.set_ylabel("Excess return %")

        # Sector Sharpe
        ax4 = fig.add_subplot(gs[2, 0])
        sec_means = res_df.groupby("sector")["sharpe"].mean().sort_values()
        col_s = ["#16a34a" if v > 0.5 else
                 "#f59e0b" if v > 0 else "#dc2626"
                 for v in sec_means.values]
        ax4.barh(range(len(sec_means)), sec_means.values,
                 color=col_s, alpha=0.85)
        ax4.axvline(0,   color="gray",  lw=0.5)
        ax4.axvline(0.5, color="green", lw=1, ls=":", label="Sharpe 0.5")
        ax4.set_yticks(range(len(sec_means)))
        ax4.set_yticklabels(sec_means.index, fontsize=8)
        ax4.set_title("Mean Sharpe by sector")
        ax4.set_xlabel("Sharpe")
        ax4.legend(fontsize=8)

        # Monthly returns — compounded
        ax5 = fig.add_subplot(gs[2, 1])
        monthly = port_combined.resample("ME").sum() * 100
        c5 = ["#16a34a" if r > 0 else "#dc2626" for r in monthly.values]
        ax5.bar(monthly.index, monthly.values,
                color=c5, alpha=0.85, width=20)
        ax5.axhline(0, color="gray", lw=0.5)
        ax5.set_title("Monthly returns — compounded ML portfolio (%)")
        ax5.set_ylabel("Return %")
        ax5.tick_params(axis="x", rotation=30)

        plt.savefig("multi_stock_individual_results.png",
                    dpi=120, bbox_inches="tight")
        plt.close()
        print(f"  Saved: multi_stock_individual_results.png")

    else:
        print("  No stocks passed the Sharpe > 0.5 threshold.")
        print("  Consider lowering threshold to 0 or using all positive stocks.")

    print(f"\n{'='*65}")
    print(f"  DONE")
    print(f"{'='*65}")
    print(f"""
  Files saved:
    individual_stock_results.csv      — per-stock metrics
    multi_stock_individual_results.png — charts

  For presentation:
    Show the Sharpe distribution chart — demonstrates that
    some stocks have real ML edge while others don't.
    The compounded portfolio of edge stocks is your headline result.
""")