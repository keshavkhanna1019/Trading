"""
multi_stock_transformer.py
---------------------------
Step 2 — shared Transformer trained on all 74 stocks.

Run AFTER multi_stock_data.py:
    python multi_stock_transformer.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
import os

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    TORCH = True
    print(f"PyTorch {torch.__version__} loaded")
except ImportError:
    TORCH = False
    print("PyTorch not installed — run: pip install torch")


def load_data():
    if os.path.exists("multi_stock_features.parquet"):
        df = pd.read_parquet("multi_stock_features.parquet")
    elif os.path.exists("multi_stock_features.pkl"):
        df = pd.read_pickle("multi_stock_features.pkl")
    else:
        raise FileNotFoundError("Run multi_stock_data.py first.")
    print(f"  Loaded: {len(df):,} rows, {df['ticker'].nunique()} tickers")
    return df


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() *
                        (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class MultiStockTransformer(nn.Module):
    def __init__(self, n_features, n_stocks, seq_len=35,
                 d_model=64, n_heads=4, n_layers=3,
                 d_ff=128, dropout=0.2, embed_dim=16):
        super().__init__()
        self.seq_len = seq_len
        self.d_model = d_model

        self.stock_embed_table = nn.Embedding(n_stocks, embed_dim)
        self.stock_embed_proj  = nn.Sequential(
            nn.Linear(embed_dim, d_model),
            nn.LayerNorm(d_model),
        )

        self.regime_proj = nn.Sequential(
            nn.Linear(2, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model),
            nn.LayerNorm(d_model),
        )

        self.feat_proj = nn.Linear(n_features, d_model)
        self.feat_norm = nn.LayerNorm(d_model)
        self.feat_drop = nn.Dropout(dropout)

        self.pos_enc = PositionalEncoding(d_model, max_len=seq_len + 2, dropout=dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_ff, dropout=dropout,
            batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer, num_layers=n_layers,
            norm=nn.LayerNorm(d_model),
        )

        self.regression_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )
        self.classification_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x, stock_ids, regime):
        B, T, F = x.shape

        # Project features via flatten/reshape to guarantee (B, T, d_model)
        x_flat = x.reshape(B * T, F)
        x_proj = self.feat_proj(x_flat)
        x_proj = self.feat_norm(x_proj)
        x_proj = self.feat_drop(torch.relu(x_proj))
        x_proj = x_proj.reshape(B, T, self.d_model)

        # Stock token
        stock_emb = self.stock_embed_table(stock_ids)
        stock_tok = self.stock_embed_proj(stock_emb).unsqueeze(1)

        # Regime token
        if regime.dim() == 3:
            regime = regime.squeeze(1)
        regime_tok = self.regime_proj(regime).unsqueeze(1)

        full_seq = torch.cat([stock_tok, regime_tok, x_proj], dim=1)
        out = self.transformer(self.pos_enc(full_seq))
        cls = out[:, 0, :]

        return (self.regression_head(cls).squeeze(-1),
                self.classification_head(cls).squeeze(-1))


class MultiStockDataset(Dataset):
    def __init__(self, X, stock_ids, regime, y, seq_len=35):
        self.X         = torch.FloatTensor(X)        # (N, seq_len, n_features)
        self.stock_ids = torch.LongTensor(stock_ids) # (N,)
        self.regime    = torch.FloatTensor(regime)   # (N, 2)
        self.y_reg     = torch.FloatTensor(y)        # (N,)
        self.y_cls     = (torch.FloatTensor(y) > 0).float()

    def __len__(self):
        return len(self.y_reg)

    def __getitem__(self, idx):
        return (self.X[idx],          # (seq_len, n_features) — already built
                self.stock_ids[idx],  # scalar
                self.regime[idx],     # (2,)
                self.y_reg[idx],      # scalar
                self.y_cls[idx])      # scalar


def build_sequences(df, feat_cols, stock_to_idx, vix_col, beta_col, seq_len=35):
    X_list = []; sid_list = []; reg_list = []
    y_list = []; idx_list = []

    for ticker, grp in df.groupby("ticker", sort=False):
        grp    = grp.sort_index()
        sid    = stock_to_idx[ticker]
        X_t    = grp[feat_cols].values.astype(np.float32)
        y_t    = grp["target"].values.astype(np.float32)
        vix_t  = grp[vix_col].values  if vix_col  in grp.columns else np.zeros(len(grp))
        beta_t = grp[beta_col].values if beta_col in grp.columns else np.ones(len(grp))

        for i in range(seq_len, len(grp)):
            X_list.append(X_t[i - seq_len:i])
            sid_list.append(sid)
            reg_list.append([float(vix_t[i]), float(beta_t[i])])
            y_list.append(float(y_t[i]))
            idx_list.append(grp.index[i])

    return (np.array(X_list,   dtype=np.float32),
            np.array(sid_list, dtype=np.int64),
            np.array(reg_list, dtype=np.float32),
            np.array(y_list,   dtype=np.float32),
            idx_list)


def train(model, tr_dl, val_dl, epochs=60, lr=1e-4, patience=12, device="cpu"):
    optim     = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs, eta_min=1e-5)
    mse = nn.MSELoss()
    bce = nn.BCELoss()

    best_val = np.inf; best_st = None; pat_ctr = 0
    tr_hist = []; val_hist = []

    print(f"\n  {'Epoch':>6} {'Train':>10} {'Val':>10} {'Val IC':>10}")
    print(f"  {'-'*40}")

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for x_b, sid_b, reg_b, yr_b, yc_b in tr_dl:
            x_b = x_b.to(device); sid_b = sid_b.to(device)
            reg_b = reg_b.to(device); yr_b = yr_b.to(device); yc_b = yc_b.to(device)
            optim.zero_grad()
            pr, pc = model(x_b, sid_b, reg_b)
            loss = mse(pr, yr_b) + 0.3 * bce(pc, yc_b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            tr_loss += loss.item()
        tr_loss /= len(tr_dl)
        scheduler.step()

        model.eval()
        val_loss = 0.0; preds_r = []; acts = []
        with torch.no_grad():
            for x_b, sid_b, reg_b, yr_b, yc_b in val_dl:
                x_b = x_b.to(device); sid_b = sid_b.to(device)
                reg_b = reg_b.to(device); yr_b = yr_b.to(device); yc_b = yc_b.to(device)
                pr, pc = model(x_b, sid_b, reg_b)
                val_loss += (mse(pr, yr_b) + 0.3 * bce(pc, yc_b)).item()
                preds_r.extend(pr.cpu().numpy()); acts.extend(yr_b.cpu().numpy())
        val_loss /= len(val_dl)
        val_ic, _ = spearmanr(preds_r, acts)
        tr_hist.append(tr_loss); val_hist.append(val_loss)

        if epoch % 5 == 0 or epoch == 1:
            print(f"  {epoch:>6} {tr_loss:>10.6f} {val_loss:>10.6f} {val_ic:>+10.4f}")

        if val_loss < best_val:
            best_val = val_loss
            best_st  = {k: v.clone() for k, v in model.state_dict().items()}
            pat_ctr  = 0
        else:
            pat_ctr += 1
            if pat_ctr >= patience:
                print(f"\n  Early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_st)
    return model, tr_hist, val_hist


if __name__ == "__main__":
    print("=" * 60)
    print("  MULTI-STOCK TRANSFORMER")
    print("=" * 60)

    print("\nLoading dataset...")
    df = load_data()

    meta_cols = ["target", "close", "ticker", "sector"]
    feat_cols = [c for c in df.columns if c not in meta_cols]
    zero      = [c for c in feat_cols if df[c].std() < 1e-6]
    feat_cols = [c for c in feat_cols if c not in zero]
    print(f"  Features: {len(feat_cols)} ({len(zero)} constant dropped)")

    print("  Standardising...")
    scaler = StandardScaler()
    df[feat_cols] = scaler.fit_transform(df[feat_cols].fillna(0))

    tickers      = sorted(df["ticker"].unique())
    stock_to_idx = {t: i for i, t in enumerate(tickers)}
    n_stocks     = len(tickers)
    print(f"  Stocks: {n_stocks}")

    vix_col  = "vix_zscore"  if "vix_zscore"  in feat_cols else feat_cols[0]
    beta_col = "market_beta" if "market_beta" in feat_cols else feat_cols[1]

    all_dates = df.index.unique().sort_values()
    split1_d  = all_dates[int(len(all_dates) * 0.70)]
    split2_d  = all_dates[int(len(all_dates) * 0.85)]

    df_tr  = df[df.index <  split1_d]
    df_val = df[(df.index >= split1_d) & (df.index < split2_d)]
    df_te  = df[df.index >= split2_d]

    print(f"\n  Train : {df_tr.index.min().date()} → {df_tr.index.max().date()}  ({len(df_tr):,})")
    print(f"  Val   : {df_val.index.min().date()} → {df_val.index.max().date()}  ({len(df_val):,})")
    print(f"  Test  : {df_te.index.min().date()} → {df_te.index.max().date()}  ({len(df_te):,})")

    SEQ_LEN = 35
    print("\nBuilding sequences...")
    X_tr,  sid_tr,  reg_tr,  y_tr,  _      = build_sequences(df_tr,  feat_cols, stock_to_idx, vix_col, beta_col, SEQ_LEN)
    X_val, sid_val, reg_val, y_val, _      = build_sequences(df_val, feat_cols, stock_to_idx, vix_col, beta_col, SEQ_LEN)
    X_te,  sid_te,  reg_te,  y_te,  idx_te = build_sequences(df_te,  feat_cols, stock_to_idx, vix_col, beta_col, SEQ_LEN)
    print(f"  Train: {len(y_tr):,}  Val: {len(y_val):,}  Test: {len(y_te):,}")
    print(f"  reg shape: {reg_tr.shape}  x shape: {X_tr.shape}")

    if not TORCH:
        print("PyTorch not available."); exit()

    device = torch.device("mps"  if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")

    model = MultiStockTransformer(
        n_features=len(feat_cols), n_stocks=n_stocks, seq_len=SEQ_LEN,
        d_model=64, n_heads=4, n_layers=3, d_ff=128, dropout=0.2, embed_dim=16,
    ).to(device)
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    tr_ds  = MultiStockDataset(X_tr,  sid_tr,  reg_tr,  y_tr)
    val_ds = MultiStockDataset(X_val, sid_val, reg_val, y_val)
    te_ds  = MultiStockDataset(X_te,  sid_te,  reg_te,  y_te)
    tr_dl  = DataLoader(tr_ds,  batch_size=256, shuffle=True,  drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=256, shuffle=False)
    te_dl  = DataLoader(te_ds,  batch_size=256, shuffle=False)

    print(f"\n  Training...")
    model, tr_hist, val_hist = train(model, tr_dl, val_dl, epochs=60, lr=1e-4, patience=12, device=device)

    print(f"\n  Evaluating...")
    model.eval()
    preds_r = []; preds_c = []; actuals = []
    with torch.no_grad():
        for x_b, sid_b, reg_b, yr_b, yc_b in te_dl:
            pr, pc = model(x_b.to(device), sid_b.to(device), reg_b.to(device))
            preds_r.extend(pr.cpu().numpy())
            preds_c.extend(pc.cpu().numpy())
            actuals.extend(yr_b.numpy())

    preds_r = np.array(preds_r); actuals = np.array(actuals)
    ic_overall, _ = spearmanr(preds_r, actuals)
    hit_rate      = np.mean(np.sign(preds_r) == np.sign(actuals)) * 100

    results_df = pd.DataFrame({"pred": preds_r, "actual": actuals, "idx": idx_te[:len(preds_r)]})
    results_df["ticker"] = [
        df_te.iloc[df_te.index.searchsorted(i)]["ticker"]
        if i in df_te.index else "unknown"
        for i in results_df["idx"]
    ]

    cs_ics = []
    for dt, grp in results_df.groupby("idx"):
        if len(grp) >= 5:
            ic, _ = spearmanr(grp["pred"], grp["actual"])
            if not np.isnan(ic): cs_ics.append(ic)
    cs_ic_mean = np.mean(cs_ics) if cs_ics else np.nan

    print(f"\n{'='*60}")
    print(f"  Overall IC         : {ic_overall:+.4f}")
    print(f"  Hit rate           : {hit_rate:.1f}%")
    print(f"  Cross-sectional IC : {cs_ic_mean:+.4f}  (>0.03 = real edge)")

    ticker_ics = []
    for ticker, grp in results_df.groupby("ticker"):
        if len(grp) >= 20:
            ic, _ = spearmanr(grp["pred"], grp["actual"])
            ticker_ics.append((ticker, ic, len(grp)))
    ticker_ics.sort(key=lambda x: abs(x[1]), reverse=True)
    print(f"\n  Top 10 tickers by |IC|:")
    print(f"  {'Ticker':<12} {'IC':>8} {'N':>8}")
    for t, ic, n in ticker_ics[:10]:
        print(f"  {t:<12} {ic:>+8.4f} {n:>8}")

    torch.save(model.state_dict(), "multi_stock_model.pt")
    torch.save({"stock_to_idx": stock_to_idx, "feat_cols": feat_cols,
                "scaler_mean": scaler.mean_, "scaler_std": scaler.scale_,
                "n_stocks": n_stocks, "seq_len": SEQ_LEN,
                "vix_col": vix_col, "beta_col": beta_col}, "multi_stock_config.pt")
    results_df.to_csv("multi_stock_predictions.csv", index=False)
    print(f"\n  Saved model, config, predictions.")

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("Multi-Stock Transformer", fontsize=12, fontweight="bold")
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.3)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(tr_hist, lw=1.5, color="#2563eb", label="Train")
    ax1.plot(val_hist, lw=1.5, color="#dc2626", ls="--", label="Val")
    ax1.set_title("Training curve"); ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.legend(fontsize=8)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.scatter(preds_r, actuals, alpha=0.05, s=2, color="#7c3aed")
    z  = np.polyfit(preds_r, actuals, 1); xs = np.linspace(preds_r.min(), preds_r.max(), 100)
    ax2.plot(xs, np.polyval(z, xs), color="red", lw=2)
    ax2.axhline(0, color="gray", lw=0.5, ls="--"); ax2.axvline(0, color="gray", lw=0.5, ls="--")
    ax2.set_title(f"Predicted vs actual — IC={ic_overall:+.4f}  CS-IC={cs_ic_mean:+.4f}")

    ax3 = fig.add_subplot(gs[1, :])
    t_names = [x[0] for x in ticker_ics[:30]]; t_ics = [x[1] for x in ticker_ics[:30]]
    colors  = ["#16a34a" if ic > 0 else "#dc2626" for ic in t_ics]
    ax3.bar(range(len(t_names)), t_ics, color=colors, alpha=0.8)
    ax3.axhline(0, color="gray", lw=0.5); ax3.axhline(0.03, color="green", lw=1, ls=":", label="IC 0.03")
    ax3.set_xticks(range(len(t_names))); ax3.set_xticklabels(t_names, rotation=45, fontsize=7)
    ax3.set_title("Per-ticker IC"); ax3.set_ylabel("IC"); ax3.legend(fontsize=8)

    plt.savefig("multi_stock_transformer.png", dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved: multi_stock_transformer.png")
    print(f"\n  Next: python multi_stock_backtest.py")