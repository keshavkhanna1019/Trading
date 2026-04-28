"""
multi_stock_regime_v3.py
-------------------------
Dual Regime Transformer — separate bull and bear models.

Architecture:
    1. Regime Classifier  — logistic regression on macro features
                            labels each timestamp bull / bear / neutral
    2. Bull Transformer   — trained only on bull-market hours
    3. Bear Transformer   — trained only on bear-market hours
    4. Switcher           — at inference, classifier picks which model runs

WHY: A single Transformer trained across both regimes learns a compromise.
Momentum signals that work in bull markets invert in bear markets. Giving
each regime its own model lets it specialise — the bear model learns that
oversold bounces fail, the bull model learns that momentum continues.

Run:
    python multi_stock_regime_v3.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Reuse everything from v2
from multi_stock_transformer_v2 import (
    load_data,
    cs_normalize_target,
    scale_per_ticker,
    build_sequences,
    MultiStockDataset,
    TimestampGroupedSampler,
    MultiStockTransformerV2,
    ListMLELoss,
    smooth_bce,
)


# ── Regime labelling ──────────────────────────────────────────────────────────

REGIME_FEATURES = [
    "vix_zscore", "spy_trend", "spy_ret_5d", "spy_ret_21d",
    "vix_mom_21d", "vix_high", "spy_vol_z",
]

def label_regime(df: pd.DataFrame) -> pd.Series:
    """
    Label each timestamp as bull / bear / neutral using VIX z-score
    and SPY trend.

    bull   : low fear  (vix_zscore < -0.3)  AND market uptrend (spy_trend > 0)
    bear   : high fear (vix_zscore >  0.5)  OR  market downtrend (spy_trend < 0)
    neutral: everything in between
    """
    vix = df["vix_zscore"] if "vix_zscore" in df.columns else pd.Series(0, index=df.index)
    spy = df["spy_trend"]  if "spy_trend"  in df.columns else pd.Series(0, index=df.index)

    regime = pd.Series("neutral", index=df.index)
    regime[(vix > 0.5) | (spy < 0)]          = "bear"
    regime[(vix < -0.3) & (spy > 0)]         = "bull"
    return regime


# ── Regime classifier ─────────────────────────────────────────────────────────

class RegimeClassifier:
    """
    Logistic regression on macro features.
    Predicts bull / bear / neutral for each timestamp.
    Simple and interpretable — no need for a neural net here.
    """
    def __init__(self):
        self.clf   = LogisticRegression(max_iter=500, C=1.0,
                                        class_weight="balanced")
        self.cols  = None
        self.label_map = {"bull": 0, "neutral": 1, "bear": 2}
        self.inv_map   = {v: k for k, v in self.label_map.items()}

    def _get_features(self, df: pd.DataFrame) -> np.ndarray:
        cols = [c for c in REGIME_FEATURES if c in df.columns]
        self.cols = cols
        return df[cols].fillna(0).values

    def fit(self, df_tr: pd.DataFrame, labels_tr: pd.Series):
        X = self._get_features(df_tr)
        y = labels_tr.map(self.label_map).values
        self.clf.fit(X, y)
        print(f"  Regime classifier trained on {len(X):,} rows")
        print(f"  Features used: {self.cols}")

    def predict(self, df: pd.DataFrame) -> pd.Series:
        cols = [c for c in REGIME_FEATURES if c in df.columns]
        X = df[cols].fillna(0).values
        preds = self.clf.predict(X)
        return pd.Series([self.inv_map[p] for p in preds], index=df.index)

    def evaluate(self, df: pd.DataFrame, true_labels: pd.Series):
        preds = self.predict(df)
        print(classification_report(true_labels, preds,
                                    target_names=["bull","neutral","bear"]))
        acc = (preds == true_labels).mean()
        print(f"  Accuracy: {acc*100:.1f}%")
        return preds


# ── Training ──────────────────────────────────────────────────────────────────

def train_one_model(model, tr_dl, val_dl, epochs=50, lr=1e-4,
                    patience=10, device="cpu", label="",
                    checkpoint_path=None, max_batches=500):
    optim  = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
    warmup = LinearLR(optim, start_factor=0.1, end_factor=1.0, total_iters=5)
    cosine = CosineAnnealingLR(optim, T_max=max(epochs-5,1), eta_min=1e-6)
    sched  = SequentialLR(optim, schedulers=[warmup,cosine], milestones=[5])

    mse      = nn.MSELoss()
    list_mle = ListMLELoss(temperature=0.5)

    # ── Load checkpoint if it exists (skip training) ──────────────────────────
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"  [{label}] Checkpoint found — loading {checkpoint_path}")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        return model

    best_val = np.inf; best_st = None; pat_ctr = 0

    print(f"\n  [{label}] {'Epoch':>6} {'Train':>10} {'Val':>10} {'Val IC':>10}")
    print(f"  {'-'*46}")

    tr_iter = iter(tr_dl)
    for epoch in range(1, epochs+1):
        model.train()
        tr_loss = 0.0; n_batches = 0
        for _ in range(max_batches):
            try:
                x_b, sid_b, reg_b, yr_b, yc_b = next(tr_iter)
            except StopIteration:
                tr_iter = iter(tr_dl)
                x_b, sid_b, reg_b, yr_b, yc_b = next(tr_iter)
            x_b   = x_b.to(device);  sid_b = sid_b.to(device)
            reg_b = reg_b.to(device); yr_b = yr_b.to(device)
            yc_b  = yc_b.to(device)
            optim.zero_grad()
            pr, pc = model(x_b, sid_b, reg_b)
            loss = 0.55*mse(pr,yr_b) + 0.25*smooth_bce(pc,yc_b)
            if len(yr_b) >= 5:
                loss = loss + 0.20*list_mle(pr,yr_b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            tr_loss += loss.item(); n_batches += 1
        tr_loss /= max(n_batches, 1)
        sched.step()

        model.eval()
        val_loss = 0.0; preds_r = []; acts = []
        with torch.no_grad():
            for x_b, sid_b, reg_b, yr_b, yc_b in val_dl:
                x_b   = x_b.to(device);  sid_b = sid_b.to(device)
                reg_b = reg_b.to(device); yr_b = yr_b.to(device)
                yc_b  = yc_b.to(device)
                pr, pc = model(x_b, sid_b, reg_b)
                val_loss += (0.55*mse(pr,yr_b)+0.25*smooth_bce(pc,yc_b)).item()
                preds_r.extend(pr.cpu().numpy())
                acts.extend(yr_b.cpu().numpy())
        val_loss /= max(len(val_dl), 1)
        val_ic, _ = spearmanr(preds_r, acts) if len(preds_r) > 10 else (0,0)

        if epoch % 5 == 0 or epoch == 1:
            print(f"  [{label}] {epoch:>6} {tr_loss:>10.6f}"
                  f" {val_loss:>10.6f} {val_ic:>+10.4f}")

        if val_loss < best_val:
            best_val = val_loss
            best_st  = {k: v.clone() for k,v in model.state_dict().items()}
            # Save best weights immediately so crash = no lost work
            if checkpoint_path:
                torch.save(best_st, checkpoint_path)
            pat_ctr  = 0
        else:
            pat_ctr += 1
            if pat_ctr >= patience:
                print(f"  [{label}] Early stopping at epoch {epoch}"
                      f"  best_val={best_val:.6f}")
                break

    model.load_state_dict(best_st)
    if checkpoint_path:
        torch.save(best_st, checkpoint_path)
        print(f"  [{label}] Saved checkpoint → {checkpoint_path}")
    return model


def make_dataloaders(X, sid, reg, y, idx, val_frac=0.15, device="cpu"):
    """Split into train/val by time and return DataLoaders."""
    n     = len(y)
    split = int(n * (1 - val_frac))

    tr_ds  = MultiStockDataset(X[:split],   sid[:split],  reg[:split],  y[:split])
    val_ds = MultiStockDataset(X[split:],   sid[split:],  reg[split:],  y[split:])

    tr_sampler = TimestampGroupedSampler(idx[:split], shuffle=True)
    tr_dl  = DataLoader(tr_ds, batch_sampler=tr_sampler)
    val_dl = DataLoader(val_ds, batch_size=128, shuffle=False)
    return tr_dl, val_dl


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_dual(results_df: pd.DataFrame, single_preds: np.ndarray):
    print(f"\n{'='*60}")
    print(f"  DUAL REGIME vs SINGLE MODEL — TEST SET")
    print(f"{'='*60}")

    actuals = results_df["actual"].values

    ic_single, _ = spearmanr(single_preds[:len(actuals)], actuals)
    ic_dual,   _ = spearmanr(results_df["pred_dual"],     actuals)

    hit_single = np.mean(np.sign(single_preds[:len(actuals)]) == np.sign(actuals))*100
    hit_dual   = np.mean(np.sign(results_df["pred_dual"])     == np.sign(actuals))*100

    print(f"\n  {'Model':<30} {'IC':>8} {'Hit%':>8}")
    print(f"  {'-'*48}")
    print(f"  {'Single Transformer (v2)':<30} {ic_single:>+8.4f} {hit_single:>7.1f}%")
    print(f"  {'Dual Regime Transformer':<30} {ic_dual:>+8.4f} {hit_dual:>7.1f}%")

    print(f"\n  IC by regime (dual model):")
    for regime, grp in results_df.groupby("regime_pred"):
        if len(grp) < 20:
            continue
        ic_r, _ = spearmanr(grp["pred_dual"], grp["actual"])
        print(f"    {regime:<10} IC={ic_r:>+.4f}  n={len(grp):,}")

    print(f"\n  Regime distribution (test set):")
    print(results_df["regime_pred"].value_counts().to_string())


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("="*60)
    print("  DUAL REGIME TRANSFORMER  v3")
    print("  Bull model + Bear model + Regime Classifier")
    print("="*60)

    device = torch.device("mps"  if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")

    os.makedirs("checkpoints", exist_ok=True)
    print(f"  Checkpoints saved to: checkpoints/")
    print(f"  (Re-run script anytime — trained models load instantly)")

    # ── Load & preprocess ─────────────────────────────────────────────────────
    print("\nLoading data...")
    df = load_data()

    meta_cols = ["target","close","ticker","sector"]
    feat_cols = [c for c in df.columns if c not in meta_cols]
    feat_cols = [c for c in feat_cols if df[c].std() > 1e-6]

    tickers      = sorted(df["ticker"].unique())
    stock_to_idx = {t:i for i,t in enumerate(tickers)}
    n_stocks     = len(tickers)
    vix_col      = "vix_zscore"  if "vix_zscore"  in feat_cols else feat_cols[0]
    beta_col     = "market_beta" if "market_beta" in feat_cols else feat_cols[1]
    SEQ_LEN      = 35

    # Time split
    all_dates = df.index.unique().sort_values()
    split1_d  = all_dates[int(len(all_dates)*0.70)]
    split2_d  = all_dates[int(len(all_dates)*0.85)]
    df_tr  = df[df.index < split1_d].copy()
    df_val = df[(df.index >= split1_d) & (df.index < split2_d)].copy()
    df_te  = df[df.index >= split2_d].copy()

    print(f"  Train: {df_tr.index.min().date()} → {df_tr.index.max().date()}"
          f"  ({len(df_tr):,} rows)")
    print(f"  Test:  {df_te.index.min().date()} → {df_te.index.max().date()}"
          f"  ({len(df_te):,} rows)")

    # ── Label regimes ─────────────────────────────────────────────────────────
    print("\nLabelling regimes...")
    regime_tr  = label_regime(df_tr)
    regime_val = label_regime(df_val)
    regime_te  = label_regime(df_te)

    for name, reg in [("Train", regime_tr), ("Val", regime_val), ("Test", regime_te)]:
        vc = reg.value_counts()
        print(f"  {name}: bull={vc.get('bull',0):,}  "
              f"bear={vc.get('bear',0):,}  "
              f"neutral={vc.get('neutral',0):,}")

    # ── Regime classifier ─────────────────────────────────────────────────────
    print("\nTraining regime classifier...")
    clf = RegimeClassifier()

    # One row per timestamp for classifier
    ts_tr = df_tr[~df_tr.index.duplicated(keep="first")]
    ts_te = df_te[~df_te.index.duplicated(keep="first")]
    ts_val= df_val[~df_val.index.duplicated(keep="first")]

    reg_labels_tr  = label_regime(ts_tr)
    reg_labels_te  = label_regime(ts_te)

    clf.fit(ts_tr, reg_labels_tr)
    print("\nClassifier on test set:")
    regime_te_pred = clf.evaluate(ts_te, reg_labels_te)

    # ── Preprocessing ─────────────────────────────────────────────────────────
    print("\nScaling features (per ticker, fit on train)...")
    df_tr,  scaler_dict = scale_per_ticker(df_tr,  feat_cols, fit=True)
    df_val, _           = scale_per_ticker(df_val, feat_cols, scaler_dict=scaler_dict)
    df_te,  _           = scale_per_ticker(df_te,  feat_cols, scaler_dict=scaler_dict)

    print("Normalising targets cross-sectionally...")
    df_tr  = cs_normalize_target(df_tr)
    df_val = cs_normalize_target(df_val)
    df_te  = cs_normalize_target(df_te)

    # ── Build sequences ───────────────────────────────────────────────────────
    print("\nBuilding sequences...")

    # Full train sequences (for single-model baseline)
    X_tr, sid_tr, reg_tr, y_tr, idx_tr = build_sequences(
        df_tr, feat_cols, stock_to_idx, vix_col, beta_col, SEQ_LEN)
    X_val, sid_val, reg_val, y_val, idx_val = build_sequences(
        df_val, feat_cols, stock_to_idx, vix_col, beta_col, SEQ_LEN)
    X_te,  sid_te,  reg_te,  y_te,  idx_te  = build_sequences(
        df_te,  feat_cols, stock_to_idx, vix_col, beta_col, SEQ_LEN)
    print(f"  Full train: {len(y_tr):,}  val: {len(y_val):,}  test: {len(y_te):,}")

    # ── Split train by regime ─────────────────────────────────────────────────
    print("\nSplitting train sequences by regime...")

    # Map each sequence timestamp to its regime label
    # Deduplicate: regime_tr has one row per stock per timestamp; we just need one per timestamp
    idx_tr_str = np.array([str(t) for t in idx_tr])
    regime_tr_dedup = regime_tr[~regime_tr.index.duplicated(keep="first")]
    regime_tr_map = {str(k): v for k, v in regime_tr_dedup.items()}

    seq_regimes = np.array([
        regime_tr_map.get(ts, "neutral") for ts in idx_tr_str
    ])

    bull_mask    = seq_regimes == "bull"
    bear_mask    = seq_regimes == "bear"
    neutral_mask = seq_regimes == "neutral"

    print(f"  Bull sequences:    {bull_mask.sum():,}")
    print(f"  Bear sequences:    {bear_mask.sum():,}")
    print(f"  Neutral sequences: {neutral_mask.sum():,}")

    def regime_subset(mask):
        return (X_tr[mask], sid_tr[mask], reg_tr[mask],
                y_tr[mask],  [idx_tr[i] for i in np.where(mask)[0]])

    X_bull, sid_bull, reg_bull, y_bull, idx_bull = regime_subset(bull_mask)
    X_bear, sid_bear, reg_bear, y_bear, idx_bear = regime_subset(bear_mask)

    # Val split — also by regime
    idx_val_str = np.array([str(t) for t in idx_val])
    regime_val_dedup = regime_val[~regime_val.index.duplicated(keep="first")]
    regime_val_map   = {str(k): v for k, v in regime_val_dedup.items()}
    seq_regimes_val  = np.array([regime_val_map.get(ts,"neutral") for ts in idx_val_str])

    bull_val_mask = seq_regimes_val == "bull"
    bear_val_mask = seq_regimes_val == "bear"

    # ── Train bull model ──────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Training BULL model ({bull_mask.sum():,} sequences)...")
    print(f"{'='*60}")

    bull_model = MultiStockTransformerV2(
        n_features=len(feat_cols), n_stocks=n_stocks, seq_len=SEQ_LEN,
        d_model=64, n_heads=4, n_layers=3, d_ff=128,
        dropout=0.30, embed_dim=24,
    ).to(device)

    bull_tr_dl, bull_val_dl = make_dataloaders(
        X_bull, sid_bull, reg_bull, y_bull, idx_bull, device=device)

    # Use all val sequences for validation (both regimes)
    val_ds_all = MultiStockDataset(X_val, sid_val, reg_val, y_val)
    val_dl_all = DataLoader(val_ds_all, batch_size=128, shuffle=False)

    bull_model = train_one_model(
        bull_model, bull_tr_dl, bull_val_dl,
        epochs=50, lr=1e-4, patience=10, device=device, label="BULL",
        checkpoint_path="checkpoints/regime_bull.pt", max_batches=400,
    )

    # ── Train bear model ──────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Training BEAR model ({bear_mask.sum():,} sequences)...")
    print(f"{'='*60}")

    bear_model = MultiStockTransformerV2(
        n_features=len(feat_cols), n_stocks=n_stocks, seq_len=SEQ_LEN,
        d_model=64, n_heads=4, n_layers=3, d_ff=128,
        dropout=0.40, embed_dim=24,   # higher dropout — smaller bear dataset
    ).to(device)

    bear_tr_dl, bear_val_dl = make_dataloaders(
        X_bear, sid_bear, reg_bear, y_bear, idx_bear, device=device)

    bear_model = train_one_model(
        bear_model, bear_tr_dl, bear_val_dl,
        epochs=50, lr=1e-4, patience=10, device=device, label="BEAR",
        checkpoint_path="checkpoints/regime_bear.pt", max_batches=400,
    )

    # ── Train single baseline (v2) for comparison ─────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Training SINGLE model baseline ({len(y_tr):,} sequences)...")
    print(f"{'='*60}")

    single_model = MultiStockTransformerV2(
        n_features=len(feat_cols), n_stocks=n_stocks, seq_len=SEQ_LEN,
        d_model=64, n_heads=4, n_layers=3, d_ff=128,
        dropout=0.35, embed_dim=24,
    ).to(device)

    single_sampler = TimestampGroupedSampler(idx_tr, shuffle=True)
    single_tr_dl   = DataLoader(
        MultiStockDataset(X_tr, sid_tr, reg_tr, y_tr),
        batch_sampler=single_sampler
    )
    single_model = train_one_model(
        single_model, single_tr_dl, val_dl_all,
        epochs=50, lr=1e-4, patience=10, device=device, label="SINGLE",
        checkpoint_path="checkpoints/regime_single.pt", max_batches=400,
    )

    # ── Inference on test set ─────────────────────────────────────────────────
    print(f"\nRunning inference on test set...")

    te_ds = MultiStockDataset(X_te, sid_te, reg_te, y_te)
    te_dl = DataLoader(te_ds, batch_size=128, shuffle=False)

    # Single model predictions
    single_model.eval()
    single_preds = []
    with torch.no_grad():
        for x_b, sid_b, reg_b, yr_b, yc_b in te_dl:
            pr, _ = single_model(x_b.to(device), sid_b.to(device), reg_b.to(device))
            single_preds.extend(pr.cpu().numpy())
    single_preds = np.array(single_preds)

    # Dual model: pick bull or bear based on classifier
    bull_model.eval(); bear_model.eval()
    dual_preds = []

    # Map test sequence timestamps to classifier-predicted regime
    idx_te_str = np.array([str(t) for t in idx_te])
    regime_te_pred_map = {str(k): v for k, v in regime_te_pred.items()}
    seq_regime_te = np.array([
        regime_te_pred_map.get(ts, "neutral") for ts in idx_te_str
    ])

    # Run per-sample (route to correct model)
    te_ds_indexed = MultiStockDataset(X_te, sid_te, reg_te, y_te)
    with torch.no_grad():
        for i in range(len(X_te)):
            x  = torch.FloatTensor(X_te[i]).unsqueeze(0).to(device)
            s  = torch.LongTensor([sid_te[i]]).to(device)
            r  = torch.FloatTensor(reg_te[i]).unsqueeze(0).to(device)
            regime_label = seq_regime_te[i]
            if regime_label == "bear":
                pr, _ = bear_model(x, s, r)
            else:
                pr, _ = bull_model(x, s, r)
            dual_preds.append(pr.item())
    dual_preds = np.array(dual_preds)

    # ── Build results df ──────────────────────────────────────────────────────
    results_df = pd.DataFrame({
        "idx":       idx_te[:len(dual_preds)],
        "actual":    y_te[:len(dual_preds)],
        "pred_single": single_preds[:len(dual_preds)],
        "pred_dual":   dual_preds,
        "regime_pred": seq_regime_te[:len(dual_preds)],
    })

    # ── Evaluate ──────────────────────────────────────────────────────────────
    evaluate_dual(results_df, single_preds)

    # ── Save ──────────────────────────────────────────────────────────────────
    torch.save(bull_model.state_dict(),  "regime_bull_model.pt")
    torch.save(bear_model.state_dict(),  "regime_bear_model.pt")
    torch.save(single_model.state_dict(),"regime_single_model.pt")
    results_df.to_csv("regime_results.csv", index=False)
    print(f"\n  Saved: regime_bull_model.pt  regime_bear_model.pt  regime_results.csv")

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Dual Regime Transformer v3", fontsize=13, fontweight="bold")

    # IC by regime
    ax = axes[0]
    regimes = ["bull", "bear", "neutral"]
    ic_single_by = []
    ic_dual_by   = []
    for rg in regimes:
        grp = results_df[results_df["regime_pred"] == rg]
        if len(grp) >= 10:
            ic_s, _ = spearmanr(grp["pred_single"], grp["actual"])
            ic_d, _ = spearmanr(grp["pred_dual"],   grp["actual"])
        else:
            ic_s = ic_d = 0
        ic_single_by.append(ic_s)
        ic_dual_by.append(ic_d)

    x = np.arange(3)
    ax.bar(x-0.2, ic_single_by, 0.35, label="Single", color="#3b82f6", alpha=0.8)
    ax.bar(x+0.2, ic_dual_by,   0.35, label="Dual",   color="#22c55e", alpha=0.8)
    ax.axhline(0, color="white", lw=0.8, alpha=0.4)
    ax.axhline(0.03, color="yellow", lw=1.2, ls="--", label="IC 0.03 threshold")
    ax.set_xticks(x); ax.set_xticklabels(regimes)
    ax.set_title("IC by Market Regime"); ax.legend()
    ax.set_ylabel("Spearman IC")

    # Regime distribution
    ax = axes[1]
    vc = results_df["regime_pred"].value_counts()
    ax.bar(vc.index, vc.values, color=["#22c55e","#ef4444","#94a3b8"], alpha=0.8)
    ax.set_title("Regime Distribution (Test Set)")
    ax.set_ylabel("Number of Sequences")

    # Overall IC comparison
    ax = axes[2]
    ic_s, _ = spearmanr(results_df["pred_single"], results_df["actual"])
    ic_d, _ = spearmanr(results_df["pred_dual"],   results_df["actual"])
    ax.bar(["Single\nModel", "Dual Regime\nModel"], [ic_s, ic_d],
           color=["#3b82f6","#22c55e"], alpha=0.85)
    ax.axhline(0.03, color="yellow", lw=1.5, ls="--", label="IC 0.03")
    ax.set_title("Overall IC Comparison")
    ax.set_ylabel("Spearman IC")
    ax.legend()
    for i, v in enumerate([ic_s, ic_d]):
        ax.text(i, v + 0.002, f"{v:+.4f}", ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig("regime_results.png", dpi=130, bbox_inches="tight")
    print(f"  Saved: regime_results.png")
