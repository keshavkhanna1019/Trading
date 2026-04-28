"""
multi_stock_transformer_v2.py
------------------------------
Improved version of the multi-stock Transformer.

Key fixes over v1:
  Fix 1 — Data leakage:      StandardScaler now fit on train-only,
                              applied to val/test without refitting.
  Fix 2 — CS target norm:    24h returns rank-normalised within each
                              timestamp cross-section so the model
                              predicts relative outperformance, not
                              absolute magnitude (fixes negative transfer).
  Fix 3 — Per-ticker scale:  Each ticker's features are z-scored with its
                              own scaler so NVDA (vol ~60%) and JNJ
                              (vol ~15%) live on the same input scale.

Improvements:
  Imp 1 — Larger model:      d_model 64→128, layers 3→4, d_ff 128→256,
                              embed_dim 16→32, dropout 0.2→0.3
  Imp 2 — Ranking loss:      ListMLE loss added alongside MSE so the
                              training objective aligns with Spearman IC.
  Imp 3 — LR warm-up:        5-epoch linear warm-up before cosine decay
                              prevents destabilising updates at epoch 1.
  Imp 4 — Label smoothing:   BCE replaced with BCEWithLogits + ε=0.1
                              smoothing for calibrated direction head.

Run:
    python multi_stock_transformer_v2.py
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
    from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
    TORCH = True
    print(f"PyTorch {torch.__version__} loaded")
except ImportError:
    TORCH = False
    print("PyTorch not installed — run: pip install torch")


# ── Data loading ──────────────────────────────────────────────────────────────

def load_data():
    if os.path.exists("multi_stock_features.parquet"):
        df = pd.read_parquet("multi_stock_features.parquet")
    elif os.path.exists("multi_stock_features.pkl"):
        df = pd.read_pickle("multi_stock_features.pkl")
    else:
        raise FileNotFoundError("Run multi_stock_data.py first.")
    print(f"  Loaded: {len(df):,} rows, {df['ticker'].nunique()} tickers")
    return df


# ── Fix 2: Cross-sectional target normalisation ───────────────────────────────

def cs_normalize_target(df_split: pd.DataFrame) -> pd.DataFrame:
    """
    For each hourly timestamp, replace raw 24h log-return targets with their
    cross-sectional z-score across all stocks alive at that time.

    WHY: The model is evaluated by Spearman IC — rank correlation between
    predicted and actual returns.  MSE on raw returns optimises for predicting
    *magnitude* (NVDA > 3% vs JNJ > 0.3%).  CS z-scoring converts targets to
    'who will outperform the cross-section today', which is exactly what a
    long/short portfolio exploits and what IC measures.
    """
    df_out = df_split.copy()
    grp = df_out.groupby(df_out.index)["target"]
    cs_mean = grp.transform("mean")
    cs_std  = grp.transform("std").clip(lower=1e-8)
    df_out["target"] = (df_out["target"] - cs_mean) / cs_std
    return df_out


# ── Fix 3: Per-ticker feature scaling ────────────────────────────────────────

def scale_per_ticker(df_split: pd.DataFrame,
                     feat_cols: list,
                     scaler_dict: dict = None,
                     fit: bool = False):
    """
    Fit a separate StandardScaler for each ticker on the training split,
    then transform val/test with those fitted scalers.

    WHY: A global scaler conflates cross-ticker volatility differences with
    meaningful signal. After global scaling NVDA's 'high vol_35h' looks the
    same as JNJ's 'high vol_35h', but they mean very different things.
    Per-ticker scaling means each feature is z-scored relative to that
    ticker's own history, so the Transformer learns patterns, not levels.

    Uses integer positional indexing to avoid duplicate-timestamp ambiguity
    when multiple tickers share the same hourly timestamp.
    """
    # Work on a copy with integer positions so .iloc assignment is unambiguous
    arr = df_split[feat_cols].fillna(0).values.copy().astype(np.float64)
    ticker_col = df_split["ticker"].values

    if fit:
        scaler_dict = {}

    for ticker in df_split["ticker"].unique():
        mask = ticker_col == ticker
        vals = arr[mask]
        if fit:
            sc = StandardScaler()
            arr[mask] = sc.fit_transform(vals)
            scaler_dict[ticker] = sc
        else:
            if ticker in scaler_dict:
                arr[mask] = scaler_dict[ticker].transform(vals)
            # unknown ticker → leave as-is (already mean-centred from data.py)

    df_out = df_split.copy()
    df_out[feat_cols] = arr
    return df_out, scaler_dict


# ── Model ─────────────────────────────────────────────────────────────────────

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


class MultiStockTransformerV2(nn.Module):
    """
    Improvements over v1:
      - embed_dim 16 → 32  (more expressive stock identity)
      - d_model   64 → 96  (balanced: bigger than v1 but not overparameterised)
      - n_layers   3 → 4
      - d_ff     128 → 192
      - dropout  0.2 → 0.35 (stronger regularisation for low-SNR CS targets)
      - classification_head outputs logits (Sigmoid removed) so we can use
        BCEWithLogitsLoss + label smoothing
    """
    def __init__(self, n_features, n_stocks, seq_len=35,
                 d_model=96, n_heads=4, n_layers=4,
                 d_ff=192, dropout=0.35, embed_dim=32):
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

        self.pos_enc = PositionalEncoding(d_model, max_len=seq_len + 2,
                                          dropout=dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_ff, dropout=dropout,
            batch_first=True, norm_first=True,  # pre-norm (GPT/LLaMA style)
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
        # NOTE: no Sigmoid here — outputs raw logits for BCEWithLogitsLoss
        self.classification_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x, stock_ids, regime):
        B, T, F = x.shape

        x_flat = x.reshape(B * T, F)
        x_proj = self.feat_proj(x_flat)
        x_proj = self.feat_norm(x_proj)
        x_proj = self.feat_drop(torch.relu(x_proj))
        x_proj = x_proj.reshape(B, T, self.d_model)

        stock_emb = self.stock_embed_table(stock_ids)
        stock_tok = self.stock_embed_proj(stock_emb).unsqueeze(1)

        if regime.dim() == 3:
            regime = regime.squeeze(1)
        regime_tok = self.regime_proj(regime).unsqueeze(1)

        full_seq = torch.cat([stock_tok, regime_tok, x_proj], dim=1)
        out = self.transformer(self.pos_enc(full_seq))
        cls = out[:, 0, :]  # CLS = stock token position

        return (self.regression_head(cls).squeeze(-1),
                self.classification_head(cls).squeeze(-1))   # logits


# ── Imp 2: ListMLE ranking loss ───────────────────────────────────────────────

class ListMLELoss(nn.Module):
    """
    Listwise ranking loss that directly maximises the log-likelihood of the
    correct ordering.

    WHY: Spearman IC measures rank correlation, but MSE measures squared error
    on levels.  A model can get low MSE by predicting that 'NVDA always
    returns ~0.2%' without learning any ranking signal.  ListMLE penalises
    whenever the predicted ranking disagrees with the true ranking, making the
    training objective match the evaluation metric.

    Temperature τ controls sharpness: lower τ → harder focus on top ranks.
    """
    def __init__(self, temperature: float = 0.5):
        super().__init__()
        self.tau = temperature

    def forward(self, preds: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        # Sort by true target descending (best stock first)
        _, sort_idx    = targets.sort(descending=True)
        sorted_preds   = preds[sort_idx] / self.tau

        # Log-likelihood of the correct top-1, then top-2, ... permutation
        # Using log-sum-exp trick for numerical stability
        max_pred  = sorted_preds.max()
        log_cumsum = torch.log(
            torch.cumsum(torch.exp(sorted_preds - max_pred), dim=0)
        ) + max_pred
        return -(sorted_preds - log_cumsum).mean()


def smooth_bce(logits: torch.Tensor,
               targets: torch.Tensor,
               eps: float = 0.1) -> torch.Tensor:
    """
    BCE with label smoothing: replaces hard 0/1 with ε/2 and 1−ε/2.
    Prevents the classification head from becoming overconfident, which
    would otherwise dominate gradients and destabilise the regression head.
    """
    targets_s = targets * (1 - eps) + 0.5 * eps
    return nn.functional.binary_cross_entropy_with_logits(logits, targets_s)


# ── Dataset ───────────────────────────────────────────────────────────────────

class MultiStockDataset(Dataset):
    def __init__(self, X, stock_ids, regime, y, seq_len=35):
        self.X         = torch.FloatTensor(X)
        self.stock_ids = torch.LongTensor(stock_ids)
        self.regime    = torch.FloatTensor(regime)
        self.y_reg     = torch.FloatTensor(y)
        self.y_cls     = (torch.FloatTensor(y) > 0).float()

    def __len__(self):
        return len(self.y_reg)

    def __getitem__(self, idx):
        return (self.X[idx], self.stock_ids[idx],
                self.regime[idx], self.y_reg[idx], self.y_cls[idx])


class TimestampGroupedSampler(torch.utils.data.Sampler):
    """
    Each batch = all stocks available at a single timestamp.

    WHY: ListMLE ranks predictions within a batch. If the batch mixes
    stocks from different timestamps, the ranking is meaningless — you'd
    be comparing GOOGL at Monday 9am vs BTC at Wednesday 3pm.
    Grouping by timestamp means each batch is a complete cross-section:
    all 74 stocks at one point in time, which is exactly what IC measures.
    """
    def __init__(self, timestamps, shuffle: bool = True):
        ts_arr = np.array([str(t) for t in timestamps])
        unique_ts = np.unique(ts_arr)
        self.groups = [np.where(ts_arr == ts)[0].tolist() for ts in unique_ts]
        self.shuffle = shuffle

    def __iter__(self):
        order = (np.random.permutation(len(self.groups))
                 if self.shuffle else np.arange(len(self.groups)))
        for i in order:
            yield self.groups[i]

    def __len__(self):
        return len(self.groups)


def build_sequences(df, feat_cols, stock_to_idx, vix_col, beta_col, seq_len=35):
    """
    Fast sequence builder using numpy stride tricks.
    Avoids per-row Python loops — ~10-20x faster than list appending.
    """
    X_parts   = []; sid_parts = []; reg_parts = []
    y_parts   = []; idx_parts = []

    for ticker, grp in df.groupby("ticker", sort=False):
        grp   = grp.sort_index()
        n     = len(grp)
        if n <= seq_len:
            continue
        sid   = stock_to_idx[ticker]
        X_t   = grp[feat_cols].values.astype(np.float32)   # (n, F)
        y_t   = grp["target"].values.astype(np.float32)    # (n,)
        vix_t = grp[vix_col].values.astype(np.float32)  if vix_col  in grp.columns else np.zeros(n, np.float32)
        bet_t = grp[beta_col].values.astype(np.float32) if beta_col in grp.columns else np.ones(n,  np.float32)

        # Sliding windows via stride tricks — zero-copy view
        from numpy.lib.stride_tricks import as_strided
        s0, s1 = X_t.strides
        n_win  = n - seq_len
        X_wins = as_strided(X_t,
                            shape=(n_win, seq_len, X_t.shape[1]),
                            strides=(s0, s0, s1)).copy()   # copy to own memory

        X_parts.append(X_wins)
        sid_parts.append(np.full(n_win, sid, dtype=np.int64))
        reg_parts.append(np.stack([vix_t[seq_len:], bet_t[seq_len:]], axis=1))
        y_parts.append(y_t[seq_len:])
        idx_parts.extend(grp.index[seq_len:].tolist())

    return (np.concatenate(X_parts,   axis=0),
            np.concatenate(sid_parts, axis=0),
            np.concatenate(reg_parts, axis=0),
            np.concatenate(y_parts,   axis=0),
            idx_parts)


# ── Training loop ─────────────────────────────────────────────────────────────

def train(model, tr_dl, val_dl, epochs=100, lr=1e-4,
          patience=20, device="cpu"):
    """
    Imp 3: 5-epoch linear warm-up → cosine annealing.

    Loss: 0.55 * MSE + 0.25 * BCE + 0.20 * ListMLE
    ListMLE is applied ONLY when batch has >= 5 stocks (timestamp-grouped
    batches guarantee all stocks in the batch are from the same timestamp,
    making the ranking meaningful).
    """
    optim   = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    warmup  = LinearLR(optim, start_factor=0.1, end_factor=1.0, total_iters=5)
    cosine  = CosineAnnealingLR(optim, T_max=max(epochs - 5, 1), eta_min=1e-6)
    sched   = SequentialLR(optim, schedulers=[warmup, cosine], milestones=[5])

    mse      = nn.MSELoss()
    list_mle = ListMLELoss(temperature=0.5)

    best_val = np.inf; best_st = None; pat_ctr = 0
    tr_hist  = []; val_hist = []

    print(f"\n  {'Epoch':>6} {'Train':>10} {'Val':>10} {'Val IC':>10} {'LR':>12}")
    print(f"  {'-'*52}")

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for x_b, sid_b, reg_b, yr_b, yc_b in tr_dl:
            x_b   = x_b.to(device);   sid_b = sid_b.to(device)
            reg_b = reg_b.to(device); yr_b  = yr_b.to(device)
            yc_b  = yc_b.to(device)

            optim.zero_grad()
            pr, pc = model(x_b, sid_b, reg_b)

            # Base loss: MSE + smoothed BCE
            loss = 0.55 * mse(pr, yr_b) + 0.25 * smooth_bce(pc, yc_b)

            # ListMLE: only meaningful when batch = one full cross-section
            # (timestamp-grouped sampler guarantees this)
            if len(yr_b) >= 5:
                loss = loss + 0.20 * list_mle(pr, yr_b)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            tr_loss += loss.item()
        tr_loss /= len(tr_dl)
        sched.step()

        model.eval()
        val_loss = 0.0; preds_r = []; acts = []
        with torch.no_grad():
            for x_b, sid_b, reg_b, yr_b, yc_b in val_dl:
                x_b   = x_b.to(device);   sid_b = sid_b.to(device)
                reg_b = reg_b.to(device); yr_b  = yr_b.to(device)
                yc_b  = yc_b.to(device)
                pr, pc = model(x_b, sid_b, reg_b)
                val_loss += (0.7 * mse(pr, yr_b)
                             + 0.3 * smooth_bce(pc, yc_b)).item()
                preds_r.extend(pr.cpu().numpy())
                acts.extend(yr_b.cpu().numpy())
        val_loss /= len(val_dl)
        val_ic, _ = spearmanr(preds_r, acts)
        tr_hist.append(tr_loss); val_hist.append(val_loss)

        cur_lr = optim.param_groups[0]["lr"]
        if epoch % 5 == 0 or epoch == 1:
            print(f"  {epoch:>6} {tr_loss:>10.6f} {val_loss:>10.6f}"
                  f" {val_ic:>+10.4f} {cur_lr:>12.2e}")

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


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  MULTI-STOCK TRANSFORMER  v2")
    print("  Fixes: leakage, CS-norm, per-ticker scale")
    print("  Improvements: larger model, ListMLE, LR warm-up")
    print("=" * 60)

    print("\nLoading dataset...")
    df = load_data()

    meta_cols = ["target", "close", "ticker", "sector"]
    feat_cols = [c for c in df.columns if c not in meta_cols]
    zero      = [c for c in feat_cols if df[c].std() < 1e-6]
    feat_cols = [c for c in feat_cols if c not in zero]
    print(f"  Features: {len(feat_cols)} ({len(zero)} constant dropped)")

    tickers      = sorted(df["ticker"].unique())
    stock_to_idx = {t: i for i, t in enumerate(tickers)}
    n_stocks     = len(tickers)
    print(f"  Stocks: {n_stocks}")

    vix_col  = "vix_zscore"  if "vix_zscore"  in feat_cols else feat_cols[0]
    beta_col = "market_beta" if "market_beta" in feat_cols else feat_cols[1]

    # ── Fix 1: Split BEFORE scaling ──────────────────────────────────────────
    # v1 called scaler.fit_transform(df) on the full dataset, letting the
    # scaler see val/test statistics. We split first so the scaler only ever
    # sees training data.
    all_dates = df.index.unique().sort_values()
    split1_d  = all_dates[int(len(all_dates) * 0.70)]
    split2_d  = all_dates[int(len(all_dates) * 0.85)]

    df_tr  = df[df.index <  split1_d].copy()
    df_val = df[(df.index >= split1_d) & (df.index < split2_d)].copy()
    df_te  = df[df.index >= split2_d].copy()

    print(f"\n  Train : {df_tr.index.min().date()} → {df_tr.index.max().date()}"
          f"  ({len(df_tr):,})")
    print(f"  Val   : {df_val.index.min().date()} → {df_val.index.max().date()}"
          f"  ({len(df_val):,})")
    print(f"  Test  : {df_te.index.min().date()} → {df_te.index.max().date()}"
          f"  ({len(df_te):,})")

    # ── Fix 3: Per-ticker feature scaling ────────────────────────────────────
    print("\n  Scaling features per-ticker (fit on train only)...")
    df_tr,  scaler_dict = scale_per_ticker(df_tr,  feat_cols, fit=True)
    df_val, _           = scale_per_ticker(df_val, feat_cols,
                                           scaler_dict=scaler_dict)
    df_te,  _           = scale_per_ticker(df_te,  feat_cols,
                                           scaler_dict=scaler_dict)

    # ── Fix 2: Cross-sectional target normalisation ───────────────────────────
    print("  Normalising targets cross-sectionally...")
    df_tr  = cs_normalize_target(df_tr)
    df_val = cs_normalize_target(df_val)
    df_te  = cs_normalize_target(df_te)
    print(f"  CS target stats (train) — mean: "
          f"{df_tr['target'].mean():.4f}  std: {df_tr['target'].std():.4f}")

    SEQ_LEN = 35
    print("\nBuilding sequences...")
    X_tr,  sid_tr,  reg_tr,  y_tr,  idx_tr  = build_sequences(
        df_tr,  feat_cols, stock_to_idx, vix_col, beta_col, SEQ_LEN)
    X_val, sid_val, reg_val, y_val, _       = build_sequences(
        df_val, feat_cols, stock_to_idx, vix_col, beta_col, SEQ_LEN)
    X_te,  sid_te,  reg_te,  y_te,  idx_te = build_sequences(
        df_te,  feat_cols, stock_to_idx, vix_col, beta_col, SEQ_LEN)
    print(f"  Train: {len(y_tr):,}  Val: {len(y_val):,}  Test: {len(y_te):,}")

    if not TORCH:
        print("PyTorch not available."); exit()

    device = torch.device("mps"  if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")

    # ── Imp 1: Balanced model (d_model=96, 4 layers, dropout=0.35) ───────────
    # v1 (d_model=64, 3 layers): too small, couldn't learn cross-sectional rank
    # v2-attempt1 (d_model=128, 4 layers): too large, overfits in epoch 1
    # v2-final (d_model=96, 4 layers): balanced capacity + stronger regularisation
    model = MultiStockTransformerV2(
        n_features=len(feat_cols), n_stocks=n_stocks, seq_len=SEQ_LEN,
        d_model=96, n_heads=4, n_layers=4, d_ff=192,
        dropout=0.35, embed_dim=32,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,}")

    tr_ds  = MultiStockDataset(X_tr,  sid_tr,  reg_tr,  y_tr)
    val_ds = MultiStockDataset(X_val, sid_val, reg_val, y_val)
    te_ds  = MultiStockDataset(X_te,  sid_te,  reg_te,  y_te)

    # Timestamp-grouped sampler: each batch = all stocks at one timestamp
    # This makes ListMLE meaningful — ranking within a true cross-section
    tr_sampler = TimestampGroupedSampler(idx_tr, shuffle=True)
    tr_dl  = DataLoader(tr_ds,  batch_sampler=tr_sampler)
    val_dl = DataLoader(val_ds, batch_size=256, shuffle=False)
    te_dl  = DataLoader(te_ds,  batch_size=256, shuffle=False)
    print(f"  Training batches (timestamps): {len(tr_sampler):,}"
          f"  avg stocks/batch: {len(y_tr)/len(tr_sampler):.1f}")

    print(f"\n  Training...")
    model, tr_hist, val_hist = train(
        model, tr_dl, val_dl,
        epochs=100, lr=1e-4, patience=20, device=device,
    )

    # ── Evaluation ────────────────────────────────────────────────────────────
    print(f"\n  Evaluating...")
    model.eval()
    preds_r = []; preds_c = []; actuals = []
    with torch.no_grad():
        for x_b, sid_b, reg_b, yr_b, yc_b in te_dl:
            pr, pc = model(x_b.to(device), sid_b.to(device), reg_b.to(device))
            preds_r.extend(pr.cpu().numpy())
            preds_c.extend(torch.sigmoid(pc).cpu().numpy())
            actuals.extend(yr_b.numpy())

    preds_r = np.array(preds_r); actuals = np.array(actuals)
    ic_overall, _ = spearmanr(preds_r, actuals)
    hit_rate      = np.mean(np.sign(preds_r) == np.sign(actuals)) * 100

    # Build results df with ticker labels
    results_df = pd.DataFrame({
        "pred":   preds_r,
        "actual": actuals,
        "idx":    idx_te[:len(preds_r)],
    })
    # Robust ticker lookup
    te_ticker_map = df_te[["ticker"]].reset_index()
    te_ticker_map.columns = ["idx", "ticker"]
    results_df = results_df.merge(te_ticker_map, on="idx", how="left")
    results_df["ticker"] = results_df["ticker"].fillna("unknown")

    # Cross-sectional IC (per timestamp, averaged)
    cs_ics = []
    for dt, grp in results_df.groupby("idx"):
        if len(grp) >= 5:
            ic, _ = spearmanr(grp["pred"], grp["actual"])
            if not np.isnan(ic):
                cs_ics.append(ic)
    cs_ic_mean = np.mean(cs_ics) if cs_ics else np.nan

    print(f"\n{'='*60}")
    print(f"  v2 results:")
    print(f"  Overall IC         : {ic_overall:+.4f}  (v1: +0.0894)")
    print(f"  Hit rate           : {hit_rate:.1f}%   (v1: ~51%)")
    print(f"  Cross-sectional IC : {cs_ic_mean:+.4f}  (v1: +0.0366, >0.03 = real edge)")

    # Per-ticker IC
    ticker_ics = []
    for ticker, grp in results_df.groupby("ticker"):
        if len(grp) >= 20:
            ic, _ = spearmanr(grp["pred"], grp["actual"])
            ticker_ics.append((ticker, ic, len(grp)))
    ticker_ics.sort(key=lambda x: abs(x[1]), reverse=True)

    n_pos = sum(1 for _, ic, _ in ticker_ics if ic > 0)
    n_neg = sum(1 for _, ic, _ in ticker_ics if ic <= 0)
    print(f"\n  Per-ticker IC distribution: {n_pos} positive / {n_neg} negative"
          f"  (v1: 1 / 73)")
    print(f"\n  Top 15 tickers by |IC|:")
    print(f"  {'Ticker':<12} {'IC':>8} {'N':>8}")
    for t, ic, n in ticker_ics[:15]:
        flag = "+" if ic > 0 else " "
        print(f"  {flag}{t:<11} {ic:>+8.4f} {n:>8}")

    # Save
    torch.save(model.state_dict(), "multi_stock_model_v2.pt")
    torch.save({
        "stock_to_idx":  stock_to_idx,
        "feat_cols":     feat_cols,
        "scaler_dict":   scaler_dict,
        "n_stocks":      n_stocks,
        "seq_len":       SEQ_LEN,
        "vix_col":       vix_col,
        "beta_col":      beta_col,
        "cs_normalized": True,
    }, "multi_stock_config_v2.pt")
    results_df.to_csv("multi_stock_predictions_v2.csv", index=False)
    print(f"\n  Saved: multi_stock_model_v2.pt  multi_stock_predictions_v2.csv")

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle("Multi-Stock Transformer v2 — Fixed + Improved",
                 fontsize=12, fontweight="bold")
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.5, wspace=0.3)

    # Training curve
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(tr_hist,  lw=1.5, color="#2563eb", label="Train")
    ax1.plot(val_hist, lw=1.5, color="#dc2626", ls="--", label="Val")
    ax1.set_title("Training curve (v2 — warm-up + cosine)")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.legend(fontsize=8)

    # Predicted vs actual
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.scatter(preds_r, actuals, alpha=0.05, s=2, color="#7c3aed")
    z  = np.polyfit(preds_r, actuals, 1)
    xs = np.linspace(preds_r.min(), preds_r.max(), 100)
    ax2.plot(xs, np.polyval(z, xs), color="red", lw=2)
    ax2.axhline(0, color="gray", lw=0.5, ls="--")
    ax2.axvline(0, color="gray", lw=0.5, ls="--")
    ax2.set_title(f"Predicted vs actual\nIC={ic_overall:+.4f}  "
                  f"CS-IC={cs_ic_mean:+.4f}  Hit={hit_rate:.1f}%")
    ax2.set_xlabel("Predicted CS-z score"); ax2.set_ylabel("Actual CS-z score")

    # Per-ticker IC comparison (all tickers sorted)
    all_ticker_ics = sorted(ticker_ics, key=lambda x: x[1])
    ax3 = fig.add_subplot(gs[1, :])
    names  = [x[0] for x in all_ticker_ics]
    ics    = [x[1] for x in all_ticker_ics]
    colors = ["#16a34a" if ic > 0 else "#dc2626" for ic in ics]
    ax3.bar(range(len(names)), ics, color=colors, alpha=0.8)
    ax3.axhline(0,    color="gray",   lw=0.5)
    ax3.axhline(0.03, color="green",  lw=1, ls=":", label="IC 0.03 threshold")
    ax3.axhline(-0.03,color="orange", lw=1, ls=":", alpha=0.6)
    ax3.set_xticks(range(len(names)))
    ax3.set_xticklabels(names, rotation=45, fontsize=6)
    ax3.set_title(f"Per-ticker IC — {n_pos} positive (green) / {n_neg} negative (red)")
    ax3.set_ylabel("Spearman IC"); ax3.legend(fontsize=8)

    # v1 vs v2 comparison bar chart
    ax4 = fig.add_subplot(gs[2, 0])
    metrics = ["Overall IC", "CS-IC", "Hit% / 100"]
    v1_vals = [0.0894, 0.0366, 0.51]
    v2_vals = [ic_overall, cs_ic_mean, hit_rate / 100]
    x = np.arange(len(metrics))
    ax4.bar(x - 0.2, v1_vals, 0.4, label="v1", color="#94a3b8", alpha=0.8)
    ax4.bar(x + 0.2, v2_vals, 0.4, label="v2", color="#2563eb", alpha=0.8)
    ax4.set_xticks(x); ax4.set_xticklabels(metrics, fontsize=9)
    ax4.axhline(0, color="gray", lw=0.5)
    ax4.set_title("v1 vs v2 — key metrics")
    ax4.set_ylabel("Value"); ax4.legend(fontsize=8)
    for xi, (v1, v2) in zip(x, zip(v1_vals, v2_vals)):
        ax4.text(xi - 0.2, v1 + 0.002, f"{v1:.3f}", ha="center", fontsize=7)
        ax4.text(xi + 0.2, v2 + 0.002, f"{v2:.3f}", ha="center", fontsize=7,
                 color="#1d4ed8", fontweight="bold")

    # Loss breakdown annotation
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.axis("off")
    summary = (
        "v2 Changes Summary\n"
        "─────────────────────────────\n"
        "Fix 1  Split before scaling\n"
        "       → no test-set leakage\n\n"
        "Fix 2  CS z-score targets\n"
        "       → predicts relative rank\n"
        "       → fixes negative transfer\n\n"
        "Fix 3  Per-ticker StandardScaler\n"
        "       → NVDA ≠ JNJ baseline vol\n\n"
        "Imp 1  d_model 64→128, layers 3→4\n"
        "       embed_dim 16→32\n\n"
        "Imp 2  +ListMLE ranking loss\n"
        "       training ↔ IC objective\n\n"
        "Imp 3  Warm-up + cosine LR\n"
        "       → stable early training\n\n"
        "Imp 4  Label-smoothed BCE\n"
        "       → calibrated direction head"
    )
    ax5.text(0.05, 0.95, summary, transform=ax5.transAxes,
             fontsize=8, verticalalignment="top", fontfamily="monospace",
             bbox=dict(boxstyle="round", facecolor="#f0f9ff", alpha=0.8))

    plt.savefig("multi_stock_transformer_v2.png", dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved: multi_stock_transformer_v2.png")
    print(f"\n  Next: python multi_stock_agents.py")
