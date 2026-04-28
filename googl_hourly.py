from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf

ticker = "GOOGL"
OUT_DIR = Path(__file__).resolve().parent
df = yf.download(ticker, period="730d", interval="1h",
                 auto_adjust=True, progress=False)

if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

df = df[["Open","High","Low","Close","Volume"]].dropna()
df.index = pd.to_datetime(df.index).tz_localize(None)
df.columns.name = None
df.index.name = "Datetime"

csv_path = OUT_DIR / f"{ticker}_hourly.csv"
txt_path = OUT_DIR / f"{ticker}_hourly.txt"
df.to_csv(csv_path, index_label="Datetime")
df.to_string(txt_path, index=True)

chart_path = OUT_DIR / f"{ticker}_hourly_chart.png"
fig, ax = plt.subplots(figsize=(14, 6), dpi=120)
ax.plot(df.index, df["Close"], color="#1a73e8", linewidth=0.85)
ax.set_title(f"{ticker} — hourly close")
ax.set_xlabel("Time")
ax.set_ylabel("Price (USD)")
ax.grid(True, alpha=0.28)
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(chart_path, bbox_inches="tight")

print(f"GOOGL 1-hour bars")
print(f"Bars : {len(df)}")
print(f"From : {df.index[0]}")
print(f"To   : {df.index[-1]}")
print(f"\nLatest 5 bars:")
print(df.tail())
print(f"\nCurrent price: ${df['Close'].iloc[-1]:.2f}")
print(f"Price range  : ${df['Close'].min():.2f} → ${df['Close'].max():.2f}")
print(f"\nSaved all {len(df)} rows:")
print(f"  CSV:   {csv_path}")
print(f"  TXT:   {txt_path}")
print(f"  Chart: {chart_path}")
print("\nOpening price chart window (close it to exit)…")

plt.show()