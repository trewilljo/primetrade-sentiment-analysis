# Trader Performance vs. Market Sentiment (Hyperliquid)

**Primetrade.ai — Data Science / Analytics Intern, Round-0 Assignment**
Author: Aastha Joshi

Analyzes how the Bitcoin Fear/Greed Index relates to trader behavior and performance on
Hyperliquid, using ~211K historical fills from 32 accounts (May 2023 – May 2025).

## TL;DR — Top 3 Findings

1. **Fear days are higher-variance, not simply "worse."** Average daily PnL per trader is
   actually highest during Fear, but so is the downside tail — the 5th-percentile
   ("bad day") outcome is roughly 20x worse in Fear than in Greed.
2. **Sentiment shifts activity, not direction.** Trade count/day and average trade size
   both rise in Fear vs. Greed; long/short bias barely moves. Traders react to Fear by
   trading more and bigger, not by flipping short.
3. **Position size determines who benefits from Fear.** Large-notional traders' PnL surges
   in Fear and dips in Greed; small-notional traders show the mirror pattern — a single
   blanket "sentiment strategy" would help one segment and hurt the other.

Full methodology, all charts, the segmentation, and two actionable strategy rules are in
[`analysis.ipynb`](analysis.ipynb).

## ⚠️ Data limitation (flagged, not hidden)

The assignment brief lists `leverage` as a field in the Hyperliquid data. **The actual
`historical_data.csv` has no leverage column.** Real columns: `Account, Coin, Execution
Price, Size Tokens, Size USD, Side, Timestamp IST, Start Position, Direction, Closed PnL,
Transaction Hash, Order ID, Crossed, Fee, Trade ID, Timestamp`. This analysis uses
**`Size USD` (trade notional) as the position-sizing/risk proxy** everywhere leverage would
normally be used, and calls this out explicitly rather than inventing a number.

## Repo structure

```
├── analysis.ipynb              # Main deliverable — full analysis, executed with outputs
├── run_analysis.py             # Same pipeline as a standalone script (reproducible, no notebook needed)
├── README.md                   # This file
├── charts/                     # All charts exported as PNG
│   ├── 01_avg_pnl_by_sentiment.png
│   ├── 02_winrate_by_sentiment.png
│   ├── 03_frequency_size_by_sentiment.png
│   ├── 04_long_bias_by_sentiment.png
│   ├── 05_segment_size_pnl.png
│   ├── 06_consistency_winrate.png
│   └── 07_feature_importance.png
└── data/
    ├── daily_account_metrics.csv   # Processed: one row per (account, date)
    └── account_segments.csv        # Processed: one row per account, with segment labels
```

> Raw input CSVs (`historical_data.csv`, `fear_greed_index.csv`, ~46MB) are not committed
> to keep the repo light. Place them in the same folder as `run_analysis.py` /
> `analysis.ipynb` to re-run from scratch — see below.

## How to run

```bash
# 1. Clone and enter the repo
git clone <this-repo-url>
cd primetrade-sentiment-analysis

# 2. Set up environment
pip install pandas numpy matplotlib seaborn scikit-learn jupyter

# 3. Put historical_data.csv and fear_greed_index.csv in this same folder
#    (RAW defaults to '.', the current folder, so no path edits needed)

# 4a. Run as a script (fast, prints all stats, saves charts to charts/)
python run_analysis.py

# 4b. OR open and run the notebook interactively
jupyter notebook analysis.ipynb
```

`analysis.ipynb` is already executed and committed with all outputs (tables + charts)
visible directly on GitHub — no need to re-run it just to review the work.

## Methodology at a glance

- **Join key:** calendar date (IST). Each trade is matched to that day's Fear/Greed label.
- **Grain:** metrics computed at (Account, date) level, then rolled up to sentiment-level
  and account-level views.
- **PnL & win rate:** `Closed PnL` is only non-zero on closing fills (opens are always 0
  by construction); win rate = share of closing fills with positive `Closed PnL`.
- **Segmentation:** median-split on avg. trade size (size segment), trades/active day
  (frequency segment), and a pseudo-Sharpe ratio — avg daily PnL ÷ PnL std-dev
  (consistency segment).
- **Bonus model:** Random Forest predicting next-day profitability (ROC-AUC ≈ 0.70),
  using sentiment + today's behavior as features — a proof-of-concept, not
  walk-forward-validated.

## Two actionable rules (Part C)

1. **Cut position size ~25–30% for small-notional accounts specifically on Extreme Fear
   days** — this segment's worst outcomes and lowest average PnL cluster in Fear, while
   large-notional accounts capture the Fear-day upside.
2. **Only raise trade frequency in Fear for accounts with a positive trailing
   consistency score (avg PnL / PnL std-dev)** — otherwise hold frequency flat, since more
   trades in a high-variance regime mainly adds fee drag and downside variance for traders
   without a demonstrated edge.

See the notebook for the full evidence trail behind both rules.
