"""
googl_layer5_transformer.py
----------------------------
Layer 5 — Regime-aware Transformer for GOOGL price prediction.

Why Transformer over GradBoost (Layer 4's best at IC +0.176):
    GradBoost treats each hourly bar independently.
    It cannot learn: "when analyst upside has been RISING for
    3 days AND VIX has been FALLING for a week AND momentum
    just turned positive — that specific sequence predicts
    a sustained rally."

    The Transformer processes the full sequence of the last
    35 hours simultaneously. Self-attention learns which
    time steps and which features matter most for each
    prediction — dynamically, conditioned on the current
    market regime.

Architecture:
    - Input    : sequence of 35 hourly bars × 67 features
    - Stage 1  : Regime embedding (VIX + beta → regime token)
    - Stage 2  : Transformer encoder (4 heads, 2 layers)
    - Stage 3  : Dual output head
                   → 24h return regression   (MSE loss)
                   → direction classification (BCE loss)
    - Training : walk-forward, 70/30 split, early stopping

Install:
    pip install torch
    python googl_layer5_transformer.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

from scipy.stats import spearmanr
import yfinance as yf

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    TORCH = True
    print(f"PyTorch {torch.__version__} loaded")
except ImportError:
    TORCH = False
    print("PyTorch not installed. Run: pip install torch")
    print("Running GradBoost comparison only.\n")

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler


# ══════════════════════════════════════════════════════════════════════════════
# DATA — same pipeline as Layer 4
# ══════════════════════════════════════════════════════════════════════════════

def fetch_hourly():
    df = yf.download("GOOGL", period="2y", interval="1h",
                     auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open","High","Low","Close","Volume"]].dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df


def build_all_features(df):
    """Full feature pipeline from Layers 1-4."""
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

    # ── Technical ────────────────────────────────────────────────────────────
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
    bt = pd.concat([o,c],axis=1).max(axis=1)
    bb2= pd.concat([o,c],axis=1).min(axis=1)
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

    # ── Macro ─────────────────────────────────────────────────────────────────
    macro_map = {"^VIX":"vix","^TNX":"tnx","DX-Y.NYB":"dxy",
                 "SPY":"spy","QQQ":"qqq","GLD":"gold","TLT":"tlt"}
    md = {}
    for sym, name in macro_map.items():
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

    def mac(series, lag=1):
        z = (series - series.rolling(63,min_periods=21).mean()) / \
            (series.rolling(63,min_periods=21).std()+1e-9)
        return z.shift(lag).reindex(df.index,method="ffill").fillna(0)
    def mpc(series, n, lag=1):
        return series.pct_change(n).shift(lag).reindex(
            df.index,method="ffill").fillna(0)

    if "vix" in md:
        out["vix_zscore"]    = mac(md["vix"])
        out["vix_mom_21d"]   = mpc(md["vix"], 21)
        out["vix_high"]      = (out["vix_zscore"] > 1).astype(float)
    if "dxy" in md:
        out["dxy_mom_5d"]    = mpc(md["dxy"], 5)
        out["dxy_mom_21d"]   = mpc(md["dxy"], 21)
        out["dxy_zscore"]    = mac(md["dxy"])
    if "spy" in md:
        spy_r = np.log(md["spy"]/md["spy"].shift(1))
        out["spy_ret_5d"]    = spy_r.rolling(5).sum().shift(1)\
                                .reindex(df.index,method="ffill").fillna(0)
        out["spy_ret_21d"]   = spy_r.rolling(21).sum().shift(1)\
                                .reindex(df.index,method="ffill").fillna(0)
        out["spy_trend"]     = (md["spy"]>md["spy"].rolling(63).mean())\
                                .astype(int).shift(1)\
                                .reindex(df.index,method="ffill").fillna(0)
        out["spy_vol_z"]     = mac(spy_r.rolling(21).std())
    if "qqq" in md and "spy" in md:
        r = md["qqq"]/md["spy"]
        out["tech_rs_z"]     = mac(r)
        out["tech_rs_mom"]   = mpc(r, 21)
    if "tlt" in md and "spy" in md:
        out["bond_eq_z"]     = mac(md["tlt"]/md["spy"])
    if "gold" in md and "spy" in md:
        out["gold_spy_z"]    = mac(md["gold"]/md["spy"])
    if "tnx" in md:
        out["yield_10y_z"]   = mac(md["tnx"])
        out["yield_10y_mom"] = mpc(md["tnx"], 21)

    # GOOGL hourly beta
    try:
        spy_h = yf.download("SPY", period="2y", interval="1h",
                             auto_adjust=True, progress=False)
        if isinstance(spy_h.columns, pd.MultiIndex):
            spy_h.columns = spy_h.columns.get_level_values(0)
        spy_h.index = pd.to_datetime(spy_h.index).tz_localize(None)
        spy_r2 = np.log(spy_h["Close"]/spy_h["Close"].shift(1))
        spy_r2 = spy_r2.reindex(df.index,method="nearest")
        cov = log_ret.rolling(147).cov(spy_r2)
        var = spy_r2.rolling(147).var()
        out["market_beta_h"] = (cov/(var+1e-9)).fillna(1.0)
    except:
        out["market_beta_h"] = 1.0

    # Interactions
    if "momentum_147h" in out and "vix_high" in out:
        out["mom_x_lowvix"]  = out["momentum_147h"]*(1-out["vix_high"])
        out["mom_x_highvix"] = out["momentum_147h"]*out["vix_high"]
    if "market_beta_h" in out and "spy_trend" in out:
        out["beta_x_trend"]  = out["market_beta_h"]*out["spy_trend"]
        out["beta_x_novix"]  = out["market_beta_h"]*(1-out.get("vix_high",0))
    if "pct_from_high" in out and "vix_high" in out:
        out["fall_x_vix"]    = out["pct_from_high"]*out["vix_high"]

    # ── Earnings (hardcoded) ──────────────────────────────────────────────────
    known_earnings = [
        ("2024-04-25",+0.038), ("2024-07-23",+0.052),
        ("2024-10-29",+0.079), ("2025-02-04",+0.072),
        ("2025-04-29",-0.021), ("2025-07-29",+0.048),
        ("2025-10-28",+0.065), ("2026-02-04",+0.033),
    ]
    events = [(pd.Timestamp(d), s) for d, s in known_earnings]
    surprise_ts   = pd.Series(0.0, index=df.index)
    days_since_ts = pd.Series(90.0, index=df.index)
    days_to_ts    = pd.Series(90.0, index=df.index)
    for h_date in df.index:
        past   = [(d,s) for d,s in events if d <= h_date]
        future = [(d,s) for d,s in events if d > h_date]
        if past:
            last_d, last_s = max(past, key=lambda x: x[0])
            days_ago = (h_date - last_d).days
            days_since_ts[h_date] = min(days_ago, 90)
            if days_ago <= 21:
                surprise_ts[h_date] = last_s
        if future:
            next_d = min(d for d,_ in future)
            days_to_ts[h_date] = min((next_d-h_date).days, 90)
    out["earnings_surprise"]   = surprise_ts
    out["days_since_earnings"] = days_since_ts/90
    out["days_to_earnings"]    = days_to_ts/90
    out["near_earnings"]       = (days_to_ts <= 5).astype(float)
    out["post_earnings_21d"]   = (days_since_ts <= 21).astype(float)

    # ── Analyst upside (time-varying) ─────────────────────────────────────────
    try:
        info = yf.Ticker("GOOGL").info
        tp   = info.get("targetMeanPrice", 376.29)
        out["analyst_upside_live"] = (tp - c) / c
    except:
        out["analyst_upside_live"] = 0.23

    # ── Time ──────────────────────────────────────────────────────────────────
    out["hour_sin"] = np.sin(2*np.pi*df.index.hour/24)
    out["hour_cos"] = np.cos(2*np.pi*df.index.hour/24)
    out["dow_sin"]  = np.sin(2*np.pi*df.index.dayofweek/5)
    out["dow_cos"]  = np.cos(2*np.pi*df.index.dayofweek/5)

    return out


# ══════════════════════════════════════════════════════════════════════════════
# TRANSFORMER ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════

class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding for sequence position."""
    def __init__(self, d_model, max_len=100, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() *
                        (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class RegimeAwareTransformer(nn.Module):
    """
    Two-stage regime-aware Transformer for GOOGL price prediction.

    Stage 1 — Regime encoder:
        Takes VIX z-score + GOOGL beta → produces a regime embedding
        that conditions the main Transformer's attention.

    Stage 2 — Main Transformer:
        Processes sequence of hourly feature vectors.
        Regime embedding is prepended as a special [REGIME] token
        (similar to [CLS] token in BERT) so attention can use it
        to modulate all other positions.

    Output:
        regression_head  → predicted 24h log return
        classification_head → P(return > 0)
    """
    def __init__(self, n_features, seq_len=35,
                 d_model=64, n_heads=4, n_layers=2,
                 d_ff=128, dropout=0.1):
        super().__init__()
        self.seq_len  = seq_len
        self.d_model  = d_model

        # Input projection: n_features → d_model
        self.input_proj = nn.Sequential(
            nn.Linear(n_features, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Regime encoder (VIX + beta → regime token)
        # We extract vix_zscore and market_beta_h as regime signals
        self.regime_proj = nn.Sequential(
            nn.Linear(2, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model),
        )

        # Positional encoding
        self.pos_enc = PositionalEncoding(d_model, max_len=seq_len+1,
                                          dropout=dropout)

        # Transformer encoder
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_ff, dropout=dropout,
            batch_first=True, norm_first=True,   # pre-norm for stability
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        # Dual output heads
        self.regression_head     = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )
        self.classification_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x, regime_signals):
        """
        x              : (batch, seq_len, n_features)
        regime_signals : (batch, 2) — [vix_zscore, market_beta_h]
        """
        # Project features to d_model
        x_proj = self.input_proj(x)                      # (B, T, d_model)

        # Build regime token and prepend
        regime_tok = self.regime_proj(regime_signals)     # (B, d_model)
        regime_tok = regime_tok.unsqueeze(1)              # (B, 1, d_model)
        x_with_regime = torch.cat([regime_tok, x_proj], dim=1)  # (B,T+1,d)

        # Add positional encoding
        x_pe = self.pos_enc(x_with_regime)

        # Transformer
        out = self.transformer(x_pe)                      # (B, T+1, d_model)

        # Use the regime token position (index 0) for prediction
        # This is the BERT [CLS] approach — the regime token aggregates
        # information from the entire sequence through attention
        cls_out = out[:, 0, :]                            # (B, d_model)

        return (self.regression_head(cls_out).squeeze(-1),
                self.classification_head(cls_out).squeeze(-1))


# ══════════════════════════════════════════════════════════════════════════════
# DATASET
# ══════════════════════════════════════════════════════════════════════════════

class GOOGLSequenceDataset(Dataset):
    """
    Sliding window dataset for sequence modelling.
    Each sample is:
        X      : (seq_len, n_features) — last seq_len hourly bars
        regime : (2,) — [vix_zscore, market_beta_h] at current bar
        y_reg  : scalar — 24h forward log return
        y_cls  : scalar — 1 if return > 0
    """
    def __init__(self, X, regime, y, seq_len=35):
        self.X      = torch.FloatTensor(X)
        self.regime = torch.FloatTensor(regime)
        self.y_reg  = torch.FloatTensor(y)
        self.y_cls  = (torch.FloatTensor(y) > 0).float()
        self.seq_len= seq_len

    def __len__(self):
        return len(self.y_reg) - self.seq_len

    def __getitem__(self, idx):
        i = idx + self.seq_len
        return (self.X[idx:i],
                self.regime[i],
                self.y_reg[i],
                self.y_cls[i])


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def train_transformer(X_tr, regime_tr, y_tr,
                      X_val, regime_val, y_val,
                      n_features, seq_len=35, epochs=80,
                      lr=1e-4, batch_size=32, patience=15):
    device = torch.device("mps"  if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available()
                          else "cpu")
    print(f"\n  Device: {device}")

    model = RegimeAwareTransformer(
                n_features=n_features,
                seq_len=seq_len,
                d_model=32,       # smaller: 64→32
                n_heads=4,
                n_layers=2,
                d_ff=64,          # smaller: 128→64
                dropout=0.3,      # stronger dropout
            ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,}")

    optim    = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=1e-3)   # stronger regularisation
    scheduler= torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)
    mse_loss = nn.MSELoss()
    bce_loss = nn.BCELoss()

    tr_ds  = GOOGLSequenceDataset(X_tr,  regime_tr,  y_tr,  seq_len)
    val_ds = GOOGLSequenceDataset(X_val, regime_val, y_val, seq_len)
    tr_dl  = DataLoader(tr_ds,  batch_size=batch_size, shuffle=True,
                        drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    best_val_loss = np.inf
    best_state    = None
    patience_ctr  = 0
    train_losses  = []
    val_losses    = []

    print(f"\n  Training ({len(tr_ds)} train, {len(val_ds)} val samples)")
    print(f"  {'Epoch':>6} {'Train':>10} {'Val':>10} {'Val IC':>10}")
    print(f"  {'-'*40}")

    for epoch in range(1, epochs+1):
        # ── Train ────────────────────────────────────────────────────────────
        model.train()
        tr_loss = 0.0
        for x_b, reg_b, yr_b, yc_b in tr_dl:
            x_b   = x_b.to(device)
            reg_b = reg_b.to(device)
            yr_b  = yr_b.to(device)
            yc_b  = yc_b.to(device)

            optim.zero_grad()
            pred_r, pred_c = model(x_b, reg_b)
            loss = mse_loss(pred_r, yr_b) + 0.3 * bce_loss(pred_c, yc_b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            tr_loss += loss.item()

        tr_loss /= len(tr_dl)
        scheduler.step()

        # ── Validate ─────────────────────────────────────────────────────────
        model.eval()
        val_loss = 0.0
        preds_r  = []
        actuals  = []
        with torch.no_grad():
            for x_b, reg_b, yr_b, yc_b in val_dl:
                x_b   = x_b.to(device)
                reg_b = reg_b.to(device)
                yr_b  = yr_b.to(device)
                yc_b  = yc_b.to(device)
                pred_r, pred_c = model(x_b, reg_b)
                vl = mse_loss(pred_r, yr_b) + 0.3*bce_loss(pred_c, yc_b)
                val_loss += vl.item()
                preds_r.extend(pred_r.cpu().numpy())
                actuals.extend(yr_b.cpu().numpy())

        val_loss /= len(val_dl)
        val_ic, _ = spearmanr(preds_r, actuals)

        train_losses.append(tr_loss)
        val_losses.append(val_loss)

        # Print every 5 epochs
        if epoch % 5 == 0 or epoch == 1:
            print(f"  {epoch:>6} {tr_loss:>10.6f} {val_loss:>10.6f} "
                  f"{val_ic:>+10.4f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = {k: v.clone() for k, v in
                             model.state_dict().items()}
            patience_ctr  = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"\n  Early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    return model, device, train_losses, val_losses


def evaluate_transformer(model, device, X_te, regime_te, y_te, seq_len=35):
    """Run inference on test set and compute IC + hit rate."""
    model.eval()
    ds = GOOGLSequenceDataset(X_te, regime_te, y_te, seq_len)
    dl = DataLoader(ds, batch_size=128, shuffle=False)

    preds_r = []
    preds_c = []
    actuals = []

    with torch.no_grad():
        for x_b, reg_b, yr_b, yc_b in dl:
            pr, pc = model(x_b.to(device), reg_b.to(device))
            preds_r.extend(pr.cpu().numpy())
            preds_c.extend(pc.cpu().numpy())
            actuals.extend(yr_b.numpy())

    preds_r = np.array(preds_r)
    preds_c = np.array(preds_c)
    actuals = np.array(actuals)

    ic, _    = spearmanr(preds_r, actuals)
    hit_rate = np.mean(np.sign(preds_r) == np.sign(actuals)) * 100
    hit_cls  = np.mean((preds_c > 0.5) == (actuals > 0)) * 100

    return preds_r, preds_c, actuals, ic, hit_rate, hit_cls


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  GOOGL PREDICTION SYSTEM — LAYER 5: TRANSFORMER")
    print("=" * 60)

    print("\nFetching and building features...")
    df      = fetch_hourly()
    feat_df = build_all_features(df)
    print(f"  {len(df)} bars, {feat_df.shape[1]} raw features")

    # Target
    log_ret = np.log(df["Close"]/df["Close"].shift(1))
    target  = log_ret.rolling(24).sum().shift(-24)

    # Combine and clean
    X_df = feat_df.copy()
    X_df = X_df.replace([np.inf,-np.inf], np.nan)
    X_df["target"] = target
    X_df["close"]  = df["Close"]
    X_df = X_df.dropna(subset=["target"])
    feat_cols = [c for c in X_df.columns if c not in ["target","close"]]

    # Drop zero-variance features
    zero = [c for c in feat_cols if X_df[c].std() < 1e-6]
    feat_cols = [c for c in feat_cols if c not in zero]
    X_df[feat_cols] = X_df[feat_cols].fillna(0)

    print(f"  {X_df.shape[0]} rows × {len(feat_cols)} features "
          f"({len(zero)} constant dropped)")

    # Identify regime signal columns
    vix_idx  = feat_cols.index("vix_zscore") \
                if "vix_zscore" in feat_cols else 0
    beta_idx = feat_cols.index("market_beta_h") \
                if "market_beta_h" in feat_cols else 1

    # Walk-forward split — 70% train, 15% val, 15% test
    n      = len(X_df)
    split1 = int(n * 0.70)
    split2 = int(n * 0.85)

    X_all     = X_df[feat_cols].values
    y_all     = X_df["target"].values
    close_all = X_df["close"].values
    regime_all= X_all[:, [vix_idx, beta_idx]]

    # Standardise
    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X_all[:split1])
    X_sc   = np.vstack([X_sc,
                        scaler.transform(X_all[split1:])])

    X_tr      = X_sc[:split1];    y_tr  = y_all[:split1]
    X_val     = X_sc[split1:split2]; y_val = y_all[split1:split2]
    X_te      = X_sc[split2:];    y_te  = y_all[split2:]
    reg_tr    = regime_all[:split1]
    reg_val   = regime_all[split1:split2]
    reg_te    = regime_all[split2:]
    dates_te  = X_df.index[split2:]
    close_te  = close_all[split2:]

    print(f"\n  Train : {X_df.index[0].date()} → "
          f"{X_df.index[split1-1].date()}  ({split1} bars)")
    print(f"  Val   : {X_df.index[split1].date()} → "
          f"{X_df.index[split2-1].date()}  ({split2-split1} bars)")
    print(f"  Test  : {X_df.index[split2].date()} → "
          f"{X_df.index[-1].date()}  ({n-split2} bars)")

    # ── GradBoost baseline (no PyTorch needed) ────────────────────────────────
    print(f"\n── GRADBOOST BASELINE ────────────────────────────────────────────")
    X_tr_gb = np.vstack([X_tr, X_val])
    y_tr_gb = np.concatenate([y_tr, y_val])
    gb = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                   max_depth=4, min_samples_leaf=15,
                                   subsample=0.8, random_state=42)
    gb.fit(X_tr_gb, y_tr_gb)
    pred_gb   = gb.predict(X_te)
    ic_gb, _  = spearmanr(pred_gb, y_te)
    hit_gb    = np.mean(np.sign(pred_gb) == np.sign(y_te)) * 100
    print(f"  GradBoost  IC: {ic_gb:+.4f}   Hit: {hit_gb:.1f}%")

    # ── Transformer ───────────────────────────────────────────────────────────
    transformer_results = None
    if TORCH:
        print(f"\n── TRANSFORMER ───────────────────────────────────────────────────")
        SEQ_LEN = 35   # 35 hours = 5 trading days of context

        model, device, tr_losses, val_losses = train_transformer(
            X_tr, reg_tr, y_tr,
            X_val, reg_val, y_val,
            n_features=len(feat_cols),
            seq_len=SEQ_LEN, epochs=80,
            lr=1e-4, batch_size=32, patience=15
        )

        preds_r, preds_c, actuals, ic_tf, hit_tf, hit_cls = \
            evaluate_transformer(model, device, X_te, reg_te, y_te, SEQ_LEN)

        print(f"\n  Transformer results on test set:")
        print(f"    IC (regression head) : {ic_tf:+.4f}")
        print(f"    Hit rate (regression): {hit_tf:.1f}%")
        print(f"    Hit rate (classifier): {hit_cls:.1f}%")
        transformer_results = (preds_r, preds_c, actuals,
                                ic_tf, hit_tf, tr_losses, val_losses)
    else:
        print("\n  PyTorch not installed — Transformer skipped.")
        print("  Install with: pip install torch")
        print("  Then re-run for full Transformer results.")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  FINAL RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"\n  {'Model':<22} {'IC':>8} {'Hit%':>8}  Notes")
    print(f"  {'-'*55}")
    print(f"  {'L1 RF (tech only)':<22} {'+0.1412':>8} {'55.7%':>8}")
    print(f"  {'L3 RF (+ macro)':<22} {'+0.1690':>8} {'57.3%':>8}")
    print(f"  {'L4 GB (+ earnings)':<22} {'+0.1757':>8} {'50.1%':>8}")
    print(f"  {'L5 GB baseline':<22} {ic_gb:>+8.4f} {hit_gb:>7.1f}%  "
          f"same split as Transformer")
    if transformer_results:
        ic_tf  = transformer_results[3]
        hit_tf = transformer_results[4]
        delta  = ic_tf - ic_gb
        print(f"  {'L5 Transformer':<22} {ic_tf:>+8.4f} {hit_tf:>7.1f}%  "
              f"Δ vs GB: {delta:+.4f}")
        if ic_tf > ic_gb:
            print(f"\n  ✅  Transformer outperforms GradBoost by {delta:+.4f} IC")
        else:
            print(f"\n  ⚠   GradBoost competitive — Transformer needs more data")

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(16, 14))
    fig.suptitle("GOOGL — Layer 5: Regime-Aware Transformer vs All Baselines",
                 fontsize=12, fontweight="bold")
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.5, wspace=0.35)

    # Price
    ax1 = fig.add_subplot(gs[0,:])
    ax1.plot(dates_te, close_te, lw=1, color="#2563eb", label="GOOGL")
    if "vix_zscore" in feat_cols:
        vi = X_df["vix_zscore"].reindex(dates_te)
        ax1.fill_between(dates_te, close_te.min(), close_te.max(),
                         where=vi > 1, alpha=0.1, color="red",
                         label="High VIX regime")
        ax1.fill_between(dates_te, close_te.min(), close_te.max(),
                         where=vi < -0.5, alpha=0.1, color="green",
                         label="Low VIX regime")
    ax1.set_title("GOOGL — test period with VIX regime overlay")
    ax1.set_ylabel("Price ($)")
    ax1.legend(fontsize=8)
    ax1.tick_params(axis="x", rotation=30)

    # Training loss (Transformer only)
    ax2 = fig.add_subplot(gs[1,0])
    if transformer_results:
        tr_l, va_l = transformer_results[5], transformer_results[6]
        ax2.plot(tr_l, lw=1.5, color="#2563eb", label="Train loss")
        ax2.plot(va_l, lw=1.5, color="#dc2626", label="Val loss", ls="--")
        ax2.set_title("Transformer training curve")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Loss")
        ax2.legend(fontsize=8)
    else:
        ax2.text(0.5, 0.5, "PyTorch not installed\npip install torch",
                 ha="center", va="center", transform=ax2.transAxes,
                 fontsize=12, color="gray")
        ax2.set_title("Transformer training curve")

    # IC comparison bar chart
    ax3 = fig.add_subplot(gs[1,1])
    model_names = ["L1 RF", "L3 RF", "L4 GB", "L5 GB"]
    ic_vals     = [0.1412, 0.1690, 0.1757, ic_gb]
    colors3     = ["#93c5fd","#86efac","#fde68a","#f59e0b"]
    if transformer_results:
        model_names.append("L5 TF")
        ic_vals.append(transformer_results[3])
        colors3.append("#ef4444")
    bars = ax3.bar(model_names, ic_vals, color=colors3, alpha=0.9)
    for bar, ic in zip(bars, ic_vals):
        ax3.text(bar.get_x()+bar.get_width()/2,
                 bar.get_height()+0.002,
                 f"{ic:+.3f}", ha="center", va="bottom", fontsize=8)
    ax3.set_title("IC progression — all models")
    ax3.set_ylabel("Information Coefficient")
    ax3.axhline(0.05, color="gray", lw=0.8, ls=":", label="IC 0.05")
    ax3.legend(fontsize=8)

    # Cumulative returns
    ax4 = fig.add_subplot(gs[2,:])
    lrt = np.log(close_te[1:]/close_te[:-1])

    # GradBoost strategy
    min_len_gb = min(len(pred_gb), len(lrt))
    pred_gb_aligned = pred_gb[-min_len_gb:]
    lrt_gb = lrt[-min_len_gb:]
    sig_gb  = np.sign(pred_gb_aligned)
    str_gb  = (sig_gb * lrt_gb - 0.0001).cumsum()
    ax4.plot(dates_te[1:min_len_gb+1], str_gb,
             lw=1.5, color="#f59e0b", label=f"GradBoost (IC={ic_gb:+.3f})")

    # Transformer strategy
    if transformer_results:
        pr = transformer_results[0]
        # align prediction length to lrt exactly
        min_len = min(len(pr), len(lrt))
        pr_aligned = pr[-min_len:]
        lrt_aligned = lrt[-min_len:]
        sig_tf = np.sign(pr_aligned)
        str_tf = (sig_tf * lrt_aligned - 0.0001).cumsum()
        ic_tf  = transformer_results[3]
        ax4.plot(dates_te[1:min_len+1], str_tf,
                 lw=2, color="#ef4444",
                 label=f"Transformer (IC={ic_tf:+.3f})")

    # Buy and hold
    bh = lrt.cumsum()
    ax4.plot(dates_te[1:], bh, lw=1, ls="--",
             color="#2563eb", alpha=0.7, label="Buy & hold")
    ax4.axhline(0, color="gray", lw=0.5)
    ax4.set_title("Cumulative returns — Layer 5 models vs buy & hold")
    ax4.set_ylabel("Cumulative log return")
    ax4.legend(fontsize=9)
    ax4.tick_params(axis="x", rotation=30)

    plt.savefig("googl_layer5.png", dpi=120, bbox_inches="tight")
    plt.close()
    print(f"\n  Saved: googl_layer5.png")

    # ── Clean summary box ─────────────────────────────────────────────────────
    print(f"\n── LAYER 5 FINAL SUMMARY ─────────────────────────────────────────")
    print(f"\n  {'Model':<25} {'IC':>8}  {'Hit%':>7}")
    print(f"  {'-'*45}")
    print(f"  {'L1 RF (technical)':<25} {'+0.141':>8}  {'59.3%':>7}")
    print(f"  {'L3 RF (+ macro)':<25} {'+0.169':>8}  {'57.3%':>7}")
    print(f"  {'L4 RF (+ earnings)':<25} {'+0.176':>8}  {'—':>7}")
    print(f"  {'L5 GradBoost baseline':<25} {ic_gb:>+8.3f}  {hit_gb:>6.1f}%")
    if transformer_results:
        ic_tf  = transformer_results[3]
        hit_tf = transformer_results[4]
        print(f"  {'L5 Transformer':<25} {ic_tf:>+8.3f}  {hit_tf:>6.1f}%")
        print(f"\n  ┌─────────────────────────────────────────────┐")
        print(f"  │  DEEP LEARNING RESULT (Layer 5 Transformer) │")
        print(f"  │  IC       : {ic_tf:>+.3f}                        │")
        print(f"  │  Hit Rate : {hit_tf:>5.1f}%                       │")
        if ic_tf > 0.03:
            print(f"  │  ✅ Above 0.03 real-edge threshold           │")
        else:
            print(f"  │  ⚠  Below 0.03 — regime mismatch likely     │")
        print(f"  └─────────────────────────────────────────────┘")

    if not TORCH:
        print(f"\n  To run the full Transformer:")
        print(f"    pip install torch")
        print(f"    python googl_layer5_transformer.py")
    else:
        print(f"\n  Layer 5 complete.")
        print(f"  Next: python multi_stock_transformer_v2.py  (scale to 74 stocks)")