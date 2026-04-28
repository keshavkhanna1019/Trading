"""
multi_stock_agents.py
----------------------
Multi-agent trading analysis pipeline.

Architecture:
                    ┌─────────────────┐
                    │  Transformer v2  │  (statistical pattern model)
                    └────────┬────────┘
                             │ CS-normalised score
                             ▼
    ┌──────────────┐  ┌─────────────┐  ┌──────────────────┐
    │  Technical   │  │    Macro    │  │   Fundamental    │  ← Specialist agents
    │   Agent      │  │   Agent     │  │     Agent        │    (Claude claude-sonnet-4-6)
    └──────┬───────┘  └──────┬──────┘  └────────┬─────────┘
           │                 │                   │
           └─────────────────┼───────────────────┘
                             ▼
                   ┌──────────────────┐
                   │   Orchestrator   │  ← Synthesises all four views
                   │     Agent        │    into final signal + size
                   └──────────────────┘

Each specialist agent only sees its own feature domain (no cross-contamination).
The orchestrator sees all specialist outputs + the Transformer score.

Requirements:
    pip install anthropic
    export ANTHROPIC_API_KEY=sk-ant-...

Run:
    python multi_stock_agents.py                   # analyse a sample of predictions
    python multi_stock_agents.py --n 50            # analyse 50 predictions
    python multi_stock_agents.py --ticker GOOGL    # analyse one ticker only
    python multi_stock_agents.py --all             # analyse all test predictions
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from agents import (
    TechnicalAgent,
    MacroAgent,
    FundamentalAgent,
    OrchestratorAgent,
)


# ── Sector mapping (matches multi_stock_data.py UNIVERSE) ────────────────────

SECTOR_MAP = {
    t: sector
    for sector, tickers in {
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
    }.items()
    for t in tickers
}


# ── Load predictions and features ────────────────────────────────────────────

def load_predictions(path: str = "multi_stock_predictions_v2.csv") -> pd.DataFrame:
    """Load Transformer v2 predictions. Falls back to v1 if v2 not yet run."""
    if not os.path.exists(path):
        path = "multi_stock_predictions.csv"
        if not os.path.exists(path):
            raise FileNotFoundError(
                "No predictions file found.\n"
                "Run multi_stock_transformer_v2.py first."
            )
        print(f"  Using v1 predictions (run v2 for better scores): {path}")
    df = pd.read_csv(path)
    df["idx"] = pd.to_datetime(df["idx"])
    print(f"  Loaded {len(df):,} predictions for "
          f"{df['ticker'].nunique()} tickers")
    return df


def load_features(path: str = "multi_stock_features.parquet") -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            "multi_stock_features.parquet not found.\n"
            "Run multi_stock_data.py first."
        )
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    return df


# ── Single-stock pipeline ─────────────────────────────────────────────────────

def analyse_one(row: pd.Series,
                features_df: pd.DataFrame,
                tech_agent:  TechnicalAgent,
                macro_agent: MacroAgent,
                fund_agent:  FundamentalAgent,
                orch_agent:  OrchestratorAgent,
                verbose: bool = False) -> dict:
    """
    Run the full agent pipeline for one prediction row.
    Returns a dict with the orchestrator's final decision + metadata.
    """
    ticker = row["ticker"]
    ts     = row["idx"]
    score  = float(row["pred"])
    actual = float(row["actual"])
    sector = SECTOR_MAP.get(ticker, "unknown")

    # Get feature snapshot — find closest available timestamp for this ticker
    feat_mask = (features_df.get("ticker", None) == ticker
                 if "ticker" in features_df.columns
                 else pd.Series(True, index=features_df.index))
    subset = features_df[feat_mask] if "ticker" in features_df.columns else features_df

    # Tolerance: accept a timestamp within 2 hours
    time_diffs = np.abs((subset.index - ts).total_seconds())
    if time_diffs.min() > 7200:
        # No close timestamp — skip
        return None
    feat_row = subset.iloc[time_diffs.argmin()]
    features = {k: v for k, v in feat_row.items()
                if k not in ("ticker", "sector", "target", "close")}

    context = {
        "ticker":    ticker,
        "timestamp": str(ts),
        "sector":    sector,
        "features":  features,
    }

    # Run specialist agents
    t0 = time.time()
    tech_out  = tech_agent.analyze(context)
    macro_out = macro_agent.analyze(context)
    fund_out  = fund_agent.analyze(context)

    # Orchestrate
    final = orch_agent.synthesize(
        ticker, str(ts),
        {"technical": tech_out, "macro": macro_out, "fundamental": fund_out},
        transformer_score=score,
        sector=sector,
    )
    elapsed = time.time() - t0

    if verbose:
        print(f"\n  {ticker} @ {ts.date()}")
        print(f"    Transformer:  {score:+.4f}")
        print(f"    Technical:    {tech_out.get('signal',0):+d}  "
              f"({tech_out.get('confidence',0):.2f})")
        print(f"    Macro:        {macro_out.get('signal',0):+d}  "
              f"({macro_out.get('confidence',0):.2f})  "
              f"regime={macro_out.get('regime','?')}")
        print(f"    Fundamental:  {fund_out.get('signal',0):+d}  "
              f"({fund_out.get('confidence',0):.2f})  "
              f"health={fund_out.get('structural_health','?')}")
        print(f"    FINAL:        {final.get('final_signal',0):+d}  "
              f"size={final.get('position_size',0):.2f}  "
              f"conf={final.get('final_confidence',0):.2f}")
        print(f"    Actual 24h return: {actual:+.4f}")
        print(f"    Elapsed: {elapsed:.1f}s")

    return {
        "ticker":               ticker,
        "timestamp":            ts,
        "sector":               sector,
        "transformer_score":    score,
        "actual":               actual,
        "tech_signal":          tech_out.get("signal", 0),
        "tech_confidence":      tech_out.get("confidence", 0.0),
        "macro_signal":         macro_out.get("signal", 0),
        "macro_confidence":     macro_out.get("confidence", 0.0),
        "macro_regime":         macro_out.get("regime", "neutral"),
        "fund_signal":          fund_out.get("signal", 0),
        "fund_confidence":      fund_out.get("confidence", 0.0),
        "fund_health":          fund_out.get("structural_health", "neutral"),
        "final_signal":         final.get("final_signal", 0),
        "final_confidence":     final.get("final_confidence", 0.0),
        "position_size":        final.get("position_size", 0.0),
        "dominant_view":        final.get("dominant_view", ""),
        "orch_reasoning":       final.get("reasoning", ""),
        "elapsed_s":            elapsed,
    }


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_results(results_df: pd.DataFrame) -> None:
    """Compare Transformer-only IC vs Agent-enhanced IC."""
    print(f"\n{'='*60}")
    print(f"  AGENT PIPELINE EVALUATION")
    print(f"{'='*60}")
    print(f"  N samples: {len(results_df)}")

    # Transformer IC (baseline)
    ic_tf, _ = spearmanr(results_df["transformer_score"], results_df["actual"])
    hit_tf   = np.mean(np.sign(results_df["transformer_score"]) ==
                       np.sign(results_df["actual"])) * 100

    # Agent final signal IC
    ic_ag, _ = spearmanr(results_df["final_signal"], results_df["actual"])
    hit_ag   = np.mean(np.sign(results_df["final_signal"]) ==
                       np.sign(results_df["actual"])) * 100

    # Position-weighted return: use final_signal × position_size as sizing
    results_df = results_df.copy()
    results_df["sized_signal"] = (results_df["final_signal"]
                                  * results_df["position_size"])
    ic_sz, _ = spearmanr(results_df["sized_signal"], results_df["actual"])

    print(f"\n  {'Method':<30} {'IC':>8} {'Hit%':>8}")
    print(f"  {'-'*48}")
    print(f"  {'Transformer only':<30} {ic_tf:>+8.4f} {hit_tf:>7.1f}%")
    print(f"  {'Agent final signal':<30} {ic_ag:>+8.4f} {hit_ag:>7.1f}%")
    print(f"  {'Agent signal × position size':<30} {ic_sz:>+8.4f}")

    # Signal distribution
    print(f"\n  Final signal distribution:")
    for sig, label in [(-1, "SELL"), (0, "HOLD"), (1, "BUY")]:
        n = (results_df["final_signal"] == sig).sum()
        print(f"    {label}: {n} ({n/len(results_df)*100:.1f}%)")

    # Regime breakdown
    print(f"\n  Average confidence by macro regime:")
    for regime, grp in results_df.groupby("macro_regime"):
        print(f"    {regime:<12} avg_confidence={grp['final_confidence'].mean():.3f}"
              f"  n={len(grp)}")

    # Sector breakdown
    print(f"\n  Agent IC by sector:")
    for sector, grp in results_df.groupby("sector"):
        if len(grp) < 5:
            continue
        ic_s, _ = spearmanr(grp["final_signal"], grp["actual"])
        print(f"    {sector:<15} IC={ic_s:+.4f}  n={len(grp)}")

    # Agreement rate (how often do all 4 agree?)
    results_df["transformer_dir"] = np.sign(results_df["transformer_score"])
    agree = (
        (results_df["tech_signal"] == results_df["transformer_dir"]) &
        (results_df["macro_signal"] == results_df["transformer_dir"]) &
        (results_df["fund_signal"]  == results_df["transformer_dir"])
    )
    print(f"\n  All-4-agree rate: {agree.mean()*100:.1f}%")
    if agree.sum() >= 5:
        ic_agree, _ = spearmanr(
            results_df.loc[agree, "final_signal"],
            results_df.loc[agree, "actual"]
        )
        print(f"  IC when all 4 agree: {ic_agree:+.4f}  (n={agree.sum()})")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Multi-agent trading pipeline")
    parser.add_argument("--n",      type=int,   default=30,
                        help="Number of prediction rows to analyse (default 30)")
    parser.add_argument("--ticker", type=str,   default=None,
                        help="Restrict to a specific ticker")
    parser.add_argument("--all",    action="store_true",
                        help="Analyse all test predictions (slow + expensive)")
    parser.add_argument("--verbose",action="store_true",
                        help="Print per-stock agent decisions")
    parser.add_argument("--seed",   type=int,   default=42)
    args = parser.parse_args()

    print("=" * 60)
    print("  MULTI-AGENT TRADING PIPELINE")
    print("=" * 60)

    # Verify API key before loading large files
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key or not api_key.startswith("sk-"):
        print("\n  ERROR: ANTHROPIC_API_KEY not set or invalid.")
        print("  Run: export ANTHROPIC_API_KEY=sk-ant-...")
        return

    print("\nLoading data...")
    preds    = load_predictions()
    features = load_features()

    # Filter
    if args.ticker:
        preds = preds[preds["ticker"] == args.ticker]
        print(f"  Filtered to {args.ticker}: {len(preds)} rows")

    if not args.all:
        n = min(args.n, len(preds))
        preds = preds.sample(n=n, random_state=args.seed)
        print(f"  Sampled {n} rows (use --all for full evaluation)")

    # Initialise agents (system prompts cached after first call)
    print("\nInitialising agents...")
    tech_agent  = TechnicalAgent()
    macro_agent = MacroAgent()
    fund_agent  = FundamentalAgent()
    orch_agent  = OrchestratorAgent()
    print("  Technical, Macro, Fundamental, Orchestrator agents ready")
    print(f"  Model: claude-sonnet-4-6 (system prompts will be cached after "
          f"first call)")

    # Run pipeline
    print(f"\nRunning agent pipeline on {len(preds)} samples...")
    print(f"  Estimated time: ~{len(preds) * 4:.0f}s (parallel future work)")

    all_results = []
    for i, (_, row) in enumerate(preds.iterrows()):
        try:
            result = analyse_one(
                row, features,
                tech_agent, macro_agent, fund_agent, orch_agent,
                verbose=args.verbose,
            )
            if result is not None:
                all_results.append(result)
        except Exception as e:
            print(f"  Error on {row.get('ticker','?')} @ "
                  f"{row.get('idx','?')}: {e}")
            continue

        # Progress
        if (i + 1) % 5 == 0 or i == len(preds) - 1:
            print(f"  Progress: {i+1}/{len(preds)}")

        # Small delay to stay within API rate limits
        time.sleep(0.3)

    if not all_results:
        print("No results collected — check API key and data files.")
        return

    results_df = pd.DataFrame(all_results)

    # Evaluate
    evaluate_results(results_df)

    # Save
    out_path = "multi_agent_results.csv"
    results_df.to_csv(out_path, index=False)
    print(f"\n  Saved: {out_path}")
    print(f"\n  Sample orchestrator reasoning:")
    sample = results_df[results_df["orch_reasoning"].str.len() > 10].head(2)
    for _, row in sample.iterrows():
        print(f"\n  [{row['ticker']} @ {pd.Timestamp(row['timestamp']).date()}]")
        print(f"  {row['orch_reasoning'][:300]}")


if __name__ == "__main__":
    main()
