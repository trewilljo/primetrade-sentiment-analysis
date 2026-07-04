"""
Primetrade.ai - Trader Performance vs Market Sentiment
Full analysis pipeline. Run: python run_analysis.py
Outputs: charts/*.png, data/*.csv (processed), console log of key stats.
"""
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 110
pd.set_option('display.width', 140)

# NOTE: these paths are relative to wherever you run this script from.
# Put historical_data.csv and fear_greed_index.csv in the same folder as
# this script (e.g. Primetrade_Assignment), then just run:
#     python run_analysis.py
RAW = '.'
OUT_CHARTS = './charts'
OUT_DATA = './data'

# create the output folders if they don't exist yet, so savefig()/to_csv() don't fail
os.makedirs(OUT_CHARTS, exist_ok=True)
os.makedirs(OUT_DATA, exist_ok=True)

# ---------------------------------------------------------------
# PART A: DATA PREP
# ---------------------------------------------------------------
print("=" * 70)
print("PART A: DATA LOADING & CLEANING")
print("=" * 70)

hist = pd.read_csv(f'{RAW}/historical_data.csv')
fgi = pd.read_csv(f'{RAW}/fear_greed_index.csv')

print()
print("Historical trades:", hist.shape[0], "rows x", hist.shape[1], "cols")
print("Fear/Greed index :", fgi.shape[0], "rows x", fgi.shape[1], "cols")

# check for missing values in each file
hist_missing = hist.isna().sum()
fgi_missing = fgi.isna().sum()

print()
print("Missing values (historical_data):")
if hist_missing.sum() == 0:
    print("  none")
else:
    print(hist_missing[hist_missing > 0])
print("Duplicate rows (historical_data):", hist.duplicated().sum())

print()
print("Missing values (fear_greed_index):")
if fgi_missing.sum() == 0:
    print("  none")
else:
    print(fgi_missing[fgi_missing > 0])
print("Duplicate rows (fear_greed_index):", fgi.duplicated().sum())

# NOTE on data limitation: the assignment brief mentions a "leverage" field,
# but the actual historical_data.csv has no leverage column. We proxy
# position sizing risk using Size USD (trade notional) instead, and call
# this out explicitly rather than fabricating a leverage figure.
print()
print("[DATA NOTE] No 'leverage' column exists in historical_data.csv.")
print("  Columns present:", list(hist.columns))
print("  -> Using Size USD (trade notional) as the position-sizing proxy.")

# --- Timestamp conversion & date alignment ---
# convert the text timestamp into a real datetime, then keep just the date part
hist['datetime'] = pd.to_datetime(hist['Timestamp IST'], format='%d-%m-%Y %H:%M', errors='coerce')
hist['date'] = hist['datetime'].dt.date
fgi['date'] = pd.to_datetime(fgi['date']).dt.date

print()
print("Trade date range:    ", hist['date'].min(), "to", hist['date'].max())
print("Sentiment date range:", fgi['date'].min(), "to", fgi['date'].max())

# the index has 5 labels (Extreme Fear -> Extreme Greed); collapse to 3 simpler
# groups for the core comparisons, but keep the 5-level label too for finer cuts
sent_map = {
    'Extreme Fear': 'Fear',
    'Fear': 'Fear',
    'Neutral': 'Neutral',
    'Greed': 'Greed',
    'Extreme Greed': 'Greed',
}
fgi['sentiment_3'] = fgi['classification'].map(sent_map)

# attach each trade's date to that day's sentiment reading
hist = hist.merge(fgi[['date', 'classification', 'sentiment_3', 'value']], on='date', how='left')

# a few trade dates might not have a matching sentiment date - check, then drop those rows
unmatched = hist['classification'].isna().sum()
pct_unmatched = unmatched / len(hist) * 100
print()
print(f"Trades with no matching sentiment date: {unmatched} ({pct_unmatched:.2f}%)")
hist = hist.dropna(subset=['classification']).copy()

# a trade only counts as "closing" if it can realize PnL (opening trades always show 0 PnL)
closing_dirs = ['Close Long', 'Close Short', 'Buy', 'Sell', 'Long > Short', 'Short > Long']
hist['is_close'] = hist['Direction'].isin(closing_dirs)
hist['is_win'] = hist['Closed PnL'] > 0
hist['is_long'] = hist['Direction'].astype(str).str.contains('Long') | (hist['Side'] == 'BUY')

hist.to_csv(f'{OUT_DATA}/trades_with_sentiment.csv', index=False)
print()
print("Saved merged dataset -> data/trades_with_sentiment.csv (" + str(len(hist)) + " rows)")

# ---------------------------------------------------------------
# Daily per-account metrics
# ---------------------------------------------------------------
# collapse every individual trade down to one row per account per day
daily = hist.groupby(['Account', 'date']).agg(
    daily_pnl=('Closed PnL', 'sum'),
    n_trades=('Closed PnL', 'count'),
    n_closes=('is_close', 'sum'),
    wins=('is_win', 'sum'),
    avg_size_usd=('Size USD', 'mean'),
    total_size_usd=('Size USD', 'sum'),
    long_trades=('is_long', 'sum'),
    sentiment=('sentiment_3', 'first'),
    classification=('classification', 'first'),
    fgi_value=('value', 'first'),
).reset_index()

# win rate = wins divided by closing trades only (guard against dividing by zero)
daily['win_rate'] = np.where(daily['n_closes'] > 0, daily['wins'] / daily['n_closes'], np.nan)
daily['short_trades'] = daily['n_trades'] - daily['long_trades']
daily['long_short_ratio'] = daily['long_trades'] / daily['short_trades'].replace(0, np.nan)

daily.to_csv(f'{OUT_DATA}/daily_account_metrics.csv', index=False)
print("Saved daily per-account metrics -> data/daily_account_metrics.csv (" + str(len(daily)) + " rows)")

# ---------------------------------------------------------------
# PART B: ANALYSIS
# ---------------------------------------------------------------
print()
print("=" * 70)
print("PART B: SENTIMENT vs PERFORMANCE")
print("=" * 70)

# B1: PnL / win rate / drawdown proxy by sentiment
sent_perf = daily.groupby('sentiment').agg(
    avg_daily_pnl=('daily_pnl', 'mean'),
    median_daily_pnl=('daily_pnl', 'median'),
    total_pnl=('daily_pnl', 'sum'),
    avg_win_rate=('win_rate', 'mean'),
    pnl_std=('daily_pnl', 'std'),
    n_trader_days=('daily_pnl', 'size'),
).round(2)
print()
print("Performance by sentiment (3-level):")
print(sent_perf)

# the 5th percentile is a simple stand-in for a "bad day" / downside risk
dd = daily.groupby('sentiment')['daily_pnl'].quantile(0.05).round(2)
print()
print("5th percentile daily PnL (drawdown proxy) by sentiment:")
print(dd)

order5 = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']

sent5_perf = daily.groupby('classification').agg(
    avg_daily_pnl=('daily_pnl', 'mean'),
    avg_win_rate=('win_rate', 'mean'),
    n_trader_days=('daily_pnl', 'size'),
).round(2).reindex(order5)
print()
print("Performance by sentiment (5-level):")
print(sent5_perf)

# B2: behavior change by sentiment
behavior = daily.groupby('sentiment').agg(
    avg_trades_per_day=('n_trades', 'mean'),
    avg_size_usd=('avg_size_usd', 'mean'),
    avg_long_short_ratio=('long_short_ratio', 'mean'),
).round(2)
print()
print("Behavior by sentiment:")
print(behavior)

colors = ['#8B0000', '#CD5C5C', '#808080', '#6B8E23', '#006400']

# Chart 1: Avg daily PnL by sentiment (5-level, ordered)
avg_pnl_by_sentiment = daily.groupby('classification')['daily_pnl'].mean().reindex(order5)

plt.figure(figsize=(7, 4.5))
plt.bar(order5, avg_pnl_by_sentiment, color=colors)
plt.axhline(0, color='black', linewidth=0.8)
plt.title('Average Daily PnL per Trader by Market Sentiment')
plt.ylabel('Avg Daily PnL (USD)')
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(f'{OUT_CHARTS}/01_avg_pnl_by_sentiment.png')
plt.close()

# Chart 2: Win rate by sentiment
avg_win_rate_by_sentiment = daily.groupby('classification')['win_rate'].mean().reindex(order5) * 100

plt.figure(figsize=(7, 4.5))
plt.bar(order5, avg_win_rate_by_sentiment, color=colors)
plt.title('Average Win Rate by Market Sentiment')
plt.ylabel('Win Rate (%)')
plt.xticks(rotation=20)
plt.ylim(0, max(avg_win_rate_by_sentiment) * 1.2)
plt.tight_layout()
plt.savefig(f'{OUT_CHARTS}/02_winrate_by_sentiment.png')
plt.close()

# Chart 3: Trade frequency & size by sentiment
# (two simple side-by-side charts, instead of one chart with two y-axes,
# so the numbers stay easy to read on their own scale)
avg_trades = daily.groupby('classification')['n_trades'].mean().reindex(order5)
avg_size = daily.groupby('classification')['avg_size_usd'].mean().reindex(order5)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

axes[0].bar(order5, avg_trades, color='#4C72B0')
axes[0].set_title('Avg Trades per Trader-Day by Sentiment')
axes[0].set_ylabel('Avg trades per trader-day')
axes[0].tick_params(axis='x', rotation=20)

axes[1].bar(order5, avg_size, color='#DD8452')
axes[1].set_title('Avg Trade Size (USD) by Sentiment')
axes[1].set_ylabel('Avg trade size (USD)')
axes[1].tick_params(axis='x', rotation=20)

plt.tight_layout()
plt.savefig(f'{OUT_CHARTS}/03_frequency_size_by_sentiment.png')
plt.close()

# Chart 4: Long/short bias by sentiment
# total long trades and total short trades within each sentiment bucket
long_by_sentiment = daily.groupby('classification')['long_trades'].sum()
short_by_sentiment = daily.groupby('classification')['short_trades'].sum()
long_pct = (long_by_sentiment / (long_by_sentiment + short_by_sentiment) * 100).reindex(order5)

plt.figure(figsize=(7, 4.5))
plt.bar(order5, long_pct, color=colors)
plt.axhline(50, color='black', linestyle='--', linewidth=0.8, label='50% (neutral)')
plt.title('Long-Side Trade Share by Market Sentiment')
plt.ylabel('% of trades that are Long')
plt.xticks(rotation=20)
plt.legend()
plt.tight_layout()
plt.savefig(f'{OUT_CHARTS}/04_long_bias_by_sentiment.png')
plt.close()

print()
print("Saved charts 01-04 (sentiment-level views) -> charts/")

# ---------------------------------------------------------------
# B3: Segmentation
# ---------------------------------------------------------------
print()
print("=" * 70)
print("PART B3: TRADER SEGMENTATION")
print("=" * 70)

acct = daily.groupby('Account').agg(
    total_pnl=('daily_pnl', 'sum'),
    avg_daily_pnl=('daily_pnl', 'mean'),
    pnl_std=('daily_pnl', 'std'),
    avg_win_rate=('win_rate', 'mean'),
    avg_trade_size=('avg_size_usd', 'mean'),
    total_trades=('n_trades', 'sum'),
    active_days=('date', 'nunique'),
).reset_index()

acct['trades_per_active_day'] = acct['total_trades'] / acct['active_days']

# simple consistency score: higher avg PnL and lower swings in PnL = higher score
acct['consistency'] = acct['avg_daily_pnl'] / acct['pnl_std'].replace(0, np.nan)

# Segment 1: position size (a stand-in for "leverage" tier, since leverage isn't available)
size_med = acct['avg_trade_size'].median()
acct['size_segment'] = np.where(acct['avg_trade_size'] >= size_med, 'Large-size trader', 'Small-size trader')

# Segment 2: trade frequency
freq_med = acct['trades_per_active_day'].median()
acct['freq_segment'] = np.where(acct['trades_per_active_day'] >= freq_med, 'Frequent trader', 'Infrequent trader')

# Segment 3: consistency
consistency_med = acct['consistency'].median()
acct['consistency_segment'] = np.where(
    acct['consistency'] > consistency_med, 'Consistent winner', 'Inconsistent trader'
)

acct.to_csv(f'{OUT_DATA}/account_segments.csv', index=False)
print()
print("Account-level summary (n=" + str(len(acct)) + "):")
print(
    acct[['Account', 'total_pnl', 'avg_win_rate', 'size_segment', 'freq_segment', 'consistency_segment']]
    .sort_values('total_pnl', ascending=False)
    .to_string(index=False)
)

# does each segment behave differently across sentiment?
daily_seg = daily.merge(
    acct[['Account', 'size_segment', 'freq_segment', 'consistency_segment']], on='Account'
)

seg_sent = daily_seg.groupby(['size_segment', 'sentiment'])['daily_pnl'].mean().unstack().round(1)
print()
print("Avg daily PnL: size segment x sentiment")
print(seg_sent)

seg_sent2 = daily_seg.groupby(['freq_segment', 'sentiment'])['daily_pnl'].mean().unstack().round(1)
print()
print("Avg daily PnL: frequency segment x sentiment")
print(seg_sent2)

# Chart 5: size segment vs sentiment
cols_present = [c for c in ['Fear', 'Neutral', 'Greed'] if c in seg_sent.columns]

plt.figure(figsize=(7.5, 4.5))
seg_sent[cols_present].T.plot(kind='bar', ax=plt.gca(), color=['#4C72B0', '#DD8452'])
plt.title('Avg Daily PnL: Trade-Size Segment x Sentiment')
plt.ylabel('Avg Daily PnL (USD)')
plt.axhline(0, color='black', linewidth=0.8)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(f'{OUT_CHARTS}/05_segment_size_pnl.png')
plt.close()

# Chart 6: consistent winners vs inconsistent, win rate by sentiment
seg_sent3 = (
    daily_seg.groupby(['consistency_segment', 'classification'])['win_rate']
    .mean()
    .unstack(level=0)
    .reindex(order5)
)

plt.figure(figsize=(7.5, 4.5))
seg_sent3.plot(kind='bar', ax=plt.gca(), color=['#C44E52', '#55A868'])
plt.title('Win Rate: Consistent Winners vs Inconsistent Traders, by Sentiment')
plt.ylabel('Win Rate')
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(f'{OUT_CHARTS}/06_consistency_winrate.png')
plt.close()

print()
print("Saved charts 05-06 (segment views) -> charts/")

# ---------------------------------------------------------------
# Bonus: simple next-day profitability prediction
# ---------------------------------------------------------------
print()
print("=" * 70)
print("BONUS: NEXT-DAY PROFITABILITY PREDICTION")
print("=" * 70)

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

# sort by account and date so we can look at "tomorrow" for each row
feat = daily.sort_values(['Account', 'date']).copy()

# shift PnL back by one day per account, so each row can see next day's outcome
feat['next_day_pnl'] = feat.groupby('Account')['daily_pnl'].shift(-1)
feat['next_profitable'] = (feat['next_day_pnl'] > 0).astype(int)

feat['fgi_numeric'] = feat['fgi_value']
feat['sentiment_code'] = feat['sentiment'].map({'Fear': 0, 'Neutral': 1, 'Greed': 2})

# drop rows with no known "tomorrow" (e.g. each account's last day in the data)
model_df = feat.dropna(subset=['next_day_pnl', 'win_rate']).copy()

feature_cols = [
    'fgi_numeric', 'sentiment_code', 'n_trades', 'avg_size_usd',
    'win_rate', 'long_short_ratio', 'daily_pnl',
]
X = model_df[feature_cols].fillna(0)
y = model_df['next_profitable']

# only train the model if there's enough data and both classes (profitable / not) are present
have_enough_data = y.nunique() == 2 and len(model_df) > 50

if have_enough_data:
    # 75% of the rows for training, 25% held out for testing
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    clf = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42, class_weight='balanced')
    clf.fit(Xtr, ytr)

    pred = clf.predict(Xte)
    proba = clf.predict_proba(Xte)[:, 1]

    print(classification_report(yte, pred))

    try:
        auc = roc_auc_score(yte, proba)
        print("ROC-AUC:", round(auc, 3))
    except ValueError as e:
        print("ROC-AUC could not be computed:", e)

    importances = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
    print()
    print("Feature importances:")
    print(importances.round(3))

    plt.figure(figsize=(7, 4.5))
    importances.plot(kind='barh', color='#4C72B0')
    plt.title('Feature Importance: Predicting Next-Day Profitability')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(f'{OUT_CHARTS}/07_feature_importance.png')
    plt.close()
    print()
    print("Saved chart 07 (feature importance) -> charts/")
else:
    print("Not enough class diversity / data for the bonus model - skipped.")

print()
print("=" * 70)
print("DONE. All charts in charts/, processed data in data/")
print("=" * 70)