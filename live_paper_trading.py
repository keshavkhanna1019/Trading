"""
live_paper_trading.py
----------------------
Connects your trained GradBoost models to Alpaca paper trading.

Every hour:
1. Downloads latest hourly bar for each of the 18 edge stocks
2. Computes all 64 features
3. Loads your trained GradBoost model
4. Generates signal: +1 (long), -1 (short), 0 (flat)
5. Places order through Alpaca paper trading API
6. Logs everything to trade_log.csv

Run once manually or schedule with cron every hour at :05 past.

Setup:
    pip install alpaca-py yfinance scikit-learn
    python live_paper_trading.py

Cron (runs every hour at :05):
    5 * * * * cd /Users/khanna/Desktop/Trading2 && python live_paper_trading.py
"""

import numpy as np
import pandas as pd
import yfinance as yf
import warnings
import os
import json
import time
from datetime import datetime, timezone
warnings.filterwarnings("ignore")

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

# ── Alpaca ────────────────────────────────────────────────────────────────────
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, GetAssetsRequest
from alpaca.trading.enums import OrderSide, TimeInForce, AssetClass
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

# ── CONFIG ────────────────────────────────────────────────────────────────────
API_KEY    = "PKA5A4RKPXF72X6OZGOXBJXLPD"
API_SECRET = "97ETrzXt22uVcePgpWHup2g1f2QsN5asrtSQMrwaraY3"
BASE_URL   = "https://paper-api.alpaca.markets"

# 18 edge stocks from the backtest (Sharpe > 0.5)
EDGE_STOCKS = [
    "GOOGL", "NVDA", "ADBE",          # technology
    "LLY",                              # healthcare
    "JPM", "BLK", "AXP",              # financials
    "HD", "TJX", "LOW",               # consumer
    "GE", "BA", "MMM",                # industrials
    "CCI",                              # real estate
    "LIN", "APD", "NEM",              # materials
    "GLD",                              # etf
]

# Position sizing — equal weight across all stocks
# $100,000 paper account / 18 stocks = ~$5,555 per stock
POSITION_VALUE = 5000   # dollars per position
MAX_POSITIONS  = 18
COST_PER_TRADE = 0.001  # 0.1% transaction cost estimate

LOG_FILE = "trade_log.csv"


# ── Alpaca clients ────────────────────────────────────────────────────────────
trading_client = TradingClient(API_KEY, API_SECRET, paper=True)
data_client    = StockHistoricalDataClient(API_KEY, API_SECRET)


# ── Feature computation (same as training) ────────────────────────────────────
def compute_features(df, macro):
    """Compute all 64 features for one ticker from hourly OHLCV data."""
    c = df["close"]; o = df["open"]
    h = df["high"];  l = df["low"];  v = df["volume"]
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

    def mac(s, lag=1):
        if s is None: return pd.Series(0.0, index=df.index)
        z = (s - s.rolling(63,min_periods=21).mean()) / \
            (s.rolling(63,min_periods=21).std()+1e-9)
        return z.shift(lag).reindex(df.index,method="ffill").fillna(0)
    def mpc(s, n, lag=1):
        if s is None: return pd.Series(0.0, index=df.index)
        return s.pct_change(n).shift(lag).reindex(
            df.index,method="ffill").fillna(0)

    vix  = macro.get("vix")
    dxy  = macro.get("dxy")
    spy  = macro.get("spy")
    qqq  = macro.get("qqq")
    tlt  = macro.get("tlt")
    gold = macro.get("gold")
    tnx  = macro.get("tnx")

    out["vix_zscore"]    = mac(vix)
    out["vix_mom_21d"]   = mpc(vix, 21)
    out["vix_high"]      = (out["vix_zscore"] > 1).astype(float)
    out["dxy_mom_5d"]    = mpc(dxy, 5)
    out["dxy_mom_21d"]   = mpc(dxy, 21)
    out["dxy_zscore"]    = mac(dxy)

    if spy is not None:
        spy_r = np.log(spy/spy.shift(1))
        out["spy_ret_5d"]  = spy_r.rolling(5).sum().shift(1)\
                              .reindex(df.index,method="ffill").fillna(0)
        out["spy_ret_21d"] = spy_r.rolling(21).sum().shift(1)\
                              .reindex(df.index,method="ffill").fillna(0)
        out["spy_trend"]   = (spy > spy.rolling(63).mean()).astype(int)\
                              .shift(1).reindex(df.index,method="ffill").fillna(0)
        out["spy_vol_z"]   = mac(spy_r.rolling(21).std())

    if qqq is not None and spy is not None:
        out["tech_rs_z"]   = mac(qqq/spy)
        out["tech_rs_mom"] = mpc(qqq/spy, 21)

    if tlt is not None and spy is not None:
        out["bond_eq_z"]   = mac(tlt/spy)

    if gold is not None and spy is not None:
        out["gold_spy_z"]  = mac(gold/spy)

    if tnx is not None:
        out["yield_10y_z"]   = mac(tnx)
        out["yield_10y_mom"] = mpc(tnx, 21)

    # Beta
    try:
        spy_h = yf.download("SPY", period="6mo", interval="1h",
                             auto_adjust=True, progress=False)
        if isinstance(spy_h.columns, pd.MultiIndex):
            spy_h.columns = spy_h.columns.get_level_values(0)
        spy_h.index = pd.to_datetime(spy_h.index).tz_localize(None)
        spy_r2 = np.log(spy_h["Close"]/spy_h["Close"].shift(1))
        spy_r2 = spy_r2.reindex(df.index, method="nearest")
        cov = log_ret.rolling(147).cov(spy_r2)
        var = spy_r2.rolling(147).var()
        out["market_beta_h"] = (cov/(var+1e-9)).fillna(1.0)
    except:
        out["market_beta_h"] = 1.0

    if "vix_high" in out:
        out["mom_x_lowvix"]  = out["momentum_147h"]*(1-out["vix_high"])
        out["mom_x_highvix"] = out["momentum_147h"]*out["vix_high"]
        out["beta_x_trend"]  = out["market_beta_h"]*out.get("spy_trend", 1)
        out["beta_x_novix"]  = out["market_beta_h"]*(1-out["vix_high"])
        out["fall_x_vix"]    = out["pct_from_high"]*out["vix_high"]

    # Analyst upside live
    try:
        from alpaca.trading.requests import GetAssetsRequest
        info = yf.Ticker(c.name if hasattr(c,'name') else "GOOGL").info
        tp   = info.get("targetMeanPrice", None)
        if tp:
            out["analyst_upside_live"] = (tp - c) / c
        else:
            out["analyst_upside_live"] = 0.0
    except:
        out["analyst_upside_live"] = 0.0

    out["hour_sin"] = np.sin(2*np.pi*df.index.hour/24)
    out["hour_cos"] = np.cos(2*np.pi*df.index.hour/24)
    out["dow_sin"]  = np.sin(2*np.pi*df.index.dayofweek/5)
    out["dow_cos"]  = np.cos(2*np.pi*df.index.dayofweek/5)

    return out.replace([np.inf,-np.inf], np.nan).fillna(0)


# ── Fetch macro data ──────────────────────────────────────────────────────────
def fetch_macro():
    macro = {}
    for sym, name in {"^VIX":"vix","^TNX":"tnx","DX-Y.NYB":"dxy",
                      "SPY":"spy","QQQ":"qqq","GLD":"gold","TLT":"tlt"}.items():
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


# ── Train or load GradBoost per ticker ───────────────────────────────────────
def get_model(ticker, macro):
    """
    Train a fresh GradBoost on the latest 2 years of data.
    In production you would load a pre-trained model from disk.
    Here we retrain each run to use the most recent data.
    """
    try:
        raw = yf.download(ticker, period="2y", interval="1h",
                          auto_adjust=True, progress=False)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw.columns = [c.lower() for c in raw.columns]
        raw.index   = pd.to_datetime(raw.index).tz_localize(None)
        if len(raw) < 500:
            return None, None, None

        feat_df   = compute_features(raw, macro)
        feat_df["target"] = np.log(raw["close"]/raw["close"].shift(1))\
                             .rolling(24).sum().shift(-24)
        feat_df   = feat_df.dropna(subset=["target"])
        feat_cols = [c for c in feat_df.columns
                     if c != "target" and feat_df[c].std() > 1e-6]
        feat_df[feat_cols] = feat_df[feat_cols].fillna(0)

        n     = len(feat_df)
        split = int(n * 0.70)

        X_tr = feat_df[feat_cols].values[:split]
        y_tr = feat_df["target"].values[:split]
        X_te = feat_df[feat_cols].values[split:]

        sc   = StandardScaler()
        X_tr = sc.fit_transform(X_tr)
        X_te = sc.transform(X_te)

        gb = GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05,
            max_depth=4, min_samples_leaf=15,
            subsample=0.8, random_state=42
        )
        gb.fit(X_tr, y_tr)

        # Get prediction on latest bar
        latest_pred = gb.predict(X_te[-1:])
        return gb, sc, float(latest_pred[0])

    except Exception as e:
        print(f"    Model error for {ticker}: {e}")
        return None, None, None


# ── Get current positions ─────────────────────────────────────────────────────
def get_current_positions():
    try:
        positions = trading_client.get_all_positions()
        return {p.symbol: float(p.qty) for p in positions}
    except:
        return {}


# ── Place order ───────────────────────────────────────────────────────────────
def place_order(ticker, side, qty):
    try:
        order = MarketOrderRequest(
            symbol=ticker,
            qty=qty,
            side=side,
            time_in_force=TimeInForce.DAY
        )
        result = trading_client.submit_order(order)
        return result
    except Exception as e:
        print(f"    Order error for {ticker}: {e}")
        return None


# ── Get current price ─────────────────────────────────────────────────────────
def get_price(ticker):
    try:
        raw = yf.download(ticker, period="1d", interval="1h",
                          auto_adjust=True, progress=False)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        return float(raw["Close"].iloc[-1])
    except:
        return None


# ── Log trade ─────────────────────────────────────────────────────────────────
def log_trade(ticker, signal, pred, price, action, qty, reason=""):
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ticker":    ticker,
        "signal":    signal,
        "prediction":round(pred, 6),
        "price":     price,
        "action":    action,
        "qty":       qty,
        "reason":    reason,
    }
    df = pd.DataFrame([row])
    if os.path.exists(LOG_FILE):
        df.to_csv(LOG_FILE, mode="a", header=False, index=False)
    else:
        df.to_csv(LOG_FILE, index=False)
    print(f"    Logged: {action} {qty} {ticker} @ ${price:.2f} "
          f"(signal={signal:+d}, pred={pred:+.4f})")


# ── Main trading loop ─────────────────────────────────────────────────────────
def run():
    print("=" * 60)
    print(f"  LIVE PAPER TRADING — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 60)

    # Check account
    try:
        account = trading_client.get_account()
        print(f"\n  Account: {account.account_number}")
        print(f"  Portfolio value: ${float(account.portfolio_value):,.2f}")
        print(f"  Cash:            ${float(account.cash):,.2f}")
        print(f"  Buying power:    ${float(account.buying_power):,.2f}")
    except Exception as e:
        print(f"  Could not connect to Alpaca: {e}")
        return

    # Check market hours
    try:
        clock = trading_client.get_clock()
        if not clock.is_open:
            print(f"\n  Market is closed. Next open: {clock.next_open}")
            print("  Signals will be computed but no orders placed.")
            market_open = False
        else:
            print(f"\n  Market is OPEN.")
            market_open = True
    except:
        market_open = False

    # Fetch macro once
    print("\n  Fetching macro data...")
    macro = fetch_macro()
    print(f"  Macro series: {list(macro.keys())}")

    # Get current positions
    current_positions = get_current_positions()
    print(f"\n  Current positions: {list(current_positions.keys())}")

    # Generate signals for all edge stocks
    print(f"\n  Generating signals for {len(EDGE_STOCKS)} stocks...\n")
    print(f"  {'Ticker':<8} {'Pred':>10} {'Signal':>8} {'Price':>10}  Action")
    print(f"  {'-'*52}")

    signals = {}
    for ticker in EDGE_STOCKS:
        _, _, pred = get_model(ticker, macro)
        if pred is None:
            print(f"  {ticker:<8} {'ERROR':>10}")
            continue

        signal = int(np.sign(pred))  # +1, -1, or 0
        price  = get_price(ticker)
        if price is None:
            continue

        signals[ticker] = {"pred": pred, "signal": signal, "price": price}

        # Determine action
        current_qty = current_positions.get(ticker, 0)
        if signal > 0 and current_qty <= 0:
            action = "BUY"
        elif signal < 0 and current_qty > 0:
            action = "SELL"
        elif signal < 0 and current_qty <= 0:
            action = "SHORT"
        elif signal == 0:
            action = "FLAT"
        else:
            action = "HOLD"

        print(f"  {ticker:<8} {pred:>+10.4f} {signal:>+8d} "
              f"${price:>8.2f}  {action}")

        # Execute if market is open
        if market_open and action in ["BUY", "SELL", "SHORT"]:
            qty = max(1, int(POSITION_VALUE / price))

            if action == "BUY":
                result = place_order(ticker, OrderSide.BUY, qty)
            elif action in ["SELL", "SHORT"]:
                result = place_order(ticker, OrderSide.SELL, qty)
            else:
                result = None

            if result:
                log_trade(ticker, signal, pred, price, action, qty)

        time.sleep(0.5)  # Rate limiting

    # Summary
    longs  = [t for t, v in signals.items() if v["signal"] > 0]
    shorts = [t for t, v in signals.items() if v["signal"] < 0]
    print(f"\n  Summary:")
    print(f"    Long signals  ({len(longs)}):  {longs}")
    print(f"    Short signals ({len(shorts)}): {shorts}")
    print(f"\n  Trade log saved to: {LOG_FILE}")
    print(f"\n  Run again next hour or set up cron:")
    print(f"  5 * * * * cd /Users/khanna/Desktop/Trading2 "
          f"&& /Users/khanna/Desktop/Trading2/venv/bin/python "
          f"live_paper_trading.py >> trading.log 2>&1")


if __name__ == "__main__":
    run()