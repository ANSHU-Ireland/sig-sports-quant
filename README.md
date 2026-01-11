# SIG Sports Quant — NBA In‑Play Moneyline Trading

**Quantitative sports trading system demonstrating:**
- Live win probability modeling from NBA play-by-play
- Market-implied probability extraction with margin removal
- Rigorous alignment (odds → game state) with leakage prevention
- Kelly-based backtesting with realistic frictions (slippage, commission, throttling)
- Model vs market evaluation across time and odds buckets

---

## Project Structure

```
src/sigqt/
├── ingest/          # NBA play-by-play via nba_api
├── align/           # Timeline alignment + leakage checks
├── market/          # Implied probabilities + odds providers
├── model/           # Logistic regression baseline + evaluation
├── backtest/        # Simulation engine + sensitivity analysis
└── reporting/       # HTML + PDF report generation
```

---

## Features

### Data Pipeline
- **NBA play-by-play ingestion** via `nba_api` (free)
- **Monotonic time alignment** (handles OT correctly)
- **Leakage prevention** (odds snapshots → strictly prior game state)
- **Pluggable odds providers** (synthetic, file, Betfair, SportsDataIO, The Odds API)

### Modeling
- **Baseline model**: Logistic regression with score, time, interaction, possession, pregame prior
- **Evaluation by buckets**: time remaining (0-2 min, 2-6, ..., 36-48) and odds buckets
- **Model vs market comparison**: log loss, Brier score, calibration curves

### Backtesting
- **Fractional Kelly sizing** with configurable multipliers
- **Realistic frictions**: slippage (shift odds against trader), commission (% of wins), throttling (min seconds between trades)
- **Risk controls**: per-game exposure caps, stop trading in final 30 seconds
- **PnL analysis**: by time bucket, odds bucket, overall Sharpe

### Reporting
- **HTML reports** with equity curves, calibration plots, bucketed metrics
- **PDF export** (optional, requires `wkhtmltopdf`)
- **Sensitivity sweeps** across threshold/slippage/commission

---

## Install

### Windows (PowerShell)
```powershell
.\scripts\install.ps1
```

### Linux/Mac
```bash
python -m pip install -e .
```

## Quickstart

### Option 1: Automated demo (Windows)
```powershell
.\scripts\quickstart.ps1
```
This runs the full pipeline on a small sample (10 games, synthetic odds).

### Option 2: Manual steps
```bash
# 1. Ingest PBP + synthetic odds
sigqt make-dataset --season 2023 --odds-provider synthetic --max-games 10

# 2. Train model (using 2023 for both train and validation in this demo)
sigqt train-model --season 2023 --holdout 2023

# 3. Backtest
sigqt backtest --season 2023 --threshold 0.02 --slippage 0.003 --commission 0.02

# 4. Generate HTML report
sigqt make-report --run-id latest
# Opens: runs/<run_id>/report.html
```

## Full Season Run (Real Scenario)

After implementing a real odds provider:
```bash
# Pull full 2023-24 season (~1,230 games)
sigqt make-dataset --season 2023 --odds-provider betfair

# Train on 2023, validate on 2024
sigqt make-dataset --season 2024 --odds-provider betfair
sigqt train-model --season 2023 --holdout 2024

# Backtest 2024 with various sensitivity tests
sigqt backtest --season 2024 --threshold 0.01 --slippage 0.002 --commission 0.02
sigqt backtest --season 2024 --threshold 0.03 --slippage 0.005 --commission 0.02
```

## Outputs
- `data/raw/pbp_events_{season}.parquet` — NBA play-by-play events
- `data/raw/odds_snapshots_{season}.parquet` — In-play odds snapshots
- `data/processed/aligned_{season}.parquet` — Aligned dataset (odds + game state)
- `runs/{model_id}/` — Model artifacts, metrics, evaluation CSVs
- `runs/{bt_id}/` — Backtest results: trades, equity, report.html, report.pdf
- `runs/sensitivity_{season}.csv` — Robustness sweep results

---

## Commands

### Core Pipeline
```bash
# Ingest + align
sigqt make-dataset --season 2023 --odds-provider synthetic --max-games 10

# Train model
sigqt train-model --season 2023 --holdout 2023

# Backtest
sigqt backtest --season 2023 --threshold 0.02 --slippage 0.003 --commission 0.02

# Generate report (HTML + optional PDF)
sigqt make-report --run-id latest --pdf
```

### Advanced
```bash
# Sensitivity sweep
sigqt sensitivity --season 2023 --run-id latest

# Show config
sigqt show-config
```

---

## Critical: Real Odds Data

**Current limitation**: The quickstart uses `synthetic` odds (generated from a simple model). This is **not suitable for production** or serious evaluation.

For a real trading backtest, you must implement one of:
1. **Betfair Exchange** (best for "trading" positioning; paid historical data)
2. **SportsDataIO** (advertises NBA in-play coverage; paid API)
3. **The Odds API** (historical snapshots every 5-10 minutes; paid)

### Implementing a Real Provider

Create `src/sigqt/market/betfair.py` (example):
```python
import pandas as pd

def load_betfair_odds(cfg, season, pbp_events) -> pd.DataFrame:
    # Load Betfair historical stream data
    # Parse JSON/CSV, extract moneyline snapshots
    # Return schema: game_id, elapsed, sec_left, home_odds, away_odds, source
    ...
```

Update `src/sigqt/market/odds_providers.py`:
```python
def load_odds_snapshots(...):
    if provider == "betfair":
        from sigqt.market.betfair import load_betfair_odds
        return load_betfair_odds(cfg, season, pbp_events)
    ...
```

Set in `configs/default.yaml`:
```yaml
odds:
  provider: betfair
  betfair:
    data_path: /path/to/betfair/historical/nba/
```

---

## Evaluation Metrics (What SIG Cares About)

### Prediction Quality
- **Log loss** (lower is better; penalizes confidence errors)
- **Brier score** (mean squared error of probabilities)
- **Calibration**: do 70% predictions win 70% of the time?
- **Model vs market**: who calibrates better?

### Trading Quality
- **Sharpe ratio** (risk-adjusted returns)
- **PnL by time bucket**: where does the edge come from?
- **PnL by odds bucket**: does it only work on favorites?
- **Robustness**: does it survive 0.5% slippage? 3% commission?

The report includes all of these automatically.

---

## Honest Limitations

1. **Synthetic odds**: Current quickstart uses a toy model. Replace with real data.
2. **Simple features**: Baseline model uses score/time/possession. Could add pace, rest days, lineup strength.
3. **No live deployment**: This is a backtest engine, not a live trading system.
4. **Single market**: Moneyline only. No spreads, totals, or props.
5. **Commission assumptions**: Default 2% matches Betfair. Adjust for your book.

---

## Next Steps for Submission

1. **Implement real odds provider** (see section above)
2. **Run on full season** (remove `--max-games` limit)
3. **Generate PDF report** with `--pdf` flag
4. **Review sensitivity.csv** to show robustness
5. **Update README** with your odds source and findings

When you run the pipeline with real data, the report will show whether your model has genuine edge vs the market.

---
