from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from jinja2 import Template

sns.set_style("whitegrid")
sns.set_palette("husl")


_TEMPLATE_HTML = '''<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>SIG Sports Quant Report — {{ run_id }}</title>
  <style>
    body { 
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
      margin: 0;
      padding: 24px;
      background: #fafafa;
    }
    .container { max-width: 1400px; margin: 0 auto; background: white; padding: 32px; border-radius: 12px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }
    h1 { margin: 0 0 8px; color: #1a1a1a; font-size: 32px; }
    h2 { margin: 24px 0 12px; color: #2a2a2a; font-size: 22px; border-bottom: 2px solid #e0e0e0; padding-bottom: 6px; }
    h3 { margin: 18px 0 10px; color: #3a3a3a; font-size: 18px; }
    .meta { color: #666; font-size: 14px; margin-bottom: 24px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 20px; margin: 20px 0; }
    .card { 
      border: 1px solid #e0e0e0; 
      border-radius: 8px; 
      padding: 16px; 
      background: #fefefe;
    }
    .card h3 { margin-top: 0; font-size: 16px; color: #555; }
    code { background: #f4f4f4; padding: 2px 6px; border-radius: 4px; font-size: 13px; }
    pre { background: #f8f8f8; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 13px; }
    img { max-width: 100%; height: auto; border-radius: 6px; }
    table { width: 100%; border-collapse: collapse; font-size: 14px; margin: 12px 0; }
    th { background: #f0f0f0; padding: 10px; text-align: left; font-weight: 600; }
    td { padding: 8px; border-bottom: 1px solid #e8e8e8; }
    .metric { font-size: 28px; font-weight: 600; color: #1a73e8; }
    .metric-label { font-size: 13px; color: #666; text-transform: uppercase; letter-spacing: 0.5px; }
    .positive { color: #0f9d58; }
    .negative { color: #d93025; }
    .warning { background: #fff3cd; border-left: 4px solid #ffc107; padding: 12px; margin: 16px 0; border-radius: 4px; }
  </style>
</head>
<body>
  <div class="container">
    <h1> SIG Sports Quant — Backtest Report</h1>
    <div class="meta">
      <div>Run ID: <code>{{ run_id }}</code></div>
      <div>Model: <code>{{ summary.model_run_id }}</code></div>
      <div>Strategy: Threshold={{ summary.threshold }}, Slippage={{ summary.slippage }}, Commission={{ summary.commission }}</div>
    </div>
    
    {% if is_synthetic %}
    <div class="warning">
       <strong>Warning:</strong> This report uses <strong>synthetic in-play odds</strong>. 
      These are generated from a simple model and do NOT represent real market conditions. 
      For production use, implement a real odds provider (Betfair, SportsDataIO, The Odds API).
    </div>
    {% endif %}

    <h2>Summary</h2>
    <div class="grid">
      <div class="card">
        <div class="metric-label">Total PnL</div>
        <div class="metric {{ 'positive' if summary.pnl > 0 else 'negative' }}">
          src\sigqt\reporting\report_clean.py "%.2f"|format(summary.pnl) }}
        </div>
      </div>
      <div class="card">
        <div class="metric-label">Total Trades</div>
        <div class="metric">{{ summary.n_trades }}</div>
      </div>
      <div class="card">
        <div class="metric-label">Avg Edge</div>
        <div class="metric">{{ "%.3f"|format(summary.avg_edge) }}</div>
      </div>
      <div class="card">
        <div class="metric-label">Sharpe (trade-level)</div>
        <div class="metric">{{ "%.2f"|format(sharpe) if sharpe else "N/A" }}</div>
      </div>
    </div>

    <h2>Equity Curve</h2>
    <div class="card">
      <img src="{{ equity_png }}" alt="Equity curve" />
    </div>

    <h2>Edge Distribution</h2>
    <div class="card">
      <img src="{{ edge_png }}" alt="Edge histogram" />
    </div>

    {% if model_metrics %}
    <h2>Model Evaluation (Holdout)</h2>
    <div class="grid">
      <div class="card">
        <h3>Model vs Market — Overall</h3>
        <table>
          <tr><th>Metric</th><th>Model</th><th>Market</th></tr>
          <tr>
            <td>Log Loss</td>
            <td>{{ "%.4f"|format(model_metrics.evaluation.model.log_loss) }}</td>
            <td>{{ "%.4f"|format(model_metrics.evaluation.market.log_loss) }}</td>
          </tr>
          <tr>
            <td>Brier Score</td>
            <td>{{ "%.4f"|format(model_metrics.evaluation.model.brier) }}</td>
            <td>{{ "%.4f"|format(model_metrics.evaluation.market.brier) }}</td>
          </tr>
        </table>
      </div>
      <div class="card">
        <h3>Calibration Curve</h3>
        <img src="{{ calibration_png }}" alt="Calibration" />
      </div>
    </div>

    <h3>Evaluation by Time Remaining</h3>
    <div class="card">
      <table>
        <tr>
          <th>Bucket (min)</th>
          <th>N</th>
          <th>Model LogLoss</th>
          <th>Market LogLoss</th>
          <th>Model Brier</th>
          <th>Market Brier</th>
        </tr>
        {% for row in model_metrics.time_buckets %}
        <tr>
          <td>{{ row.bucket }}</td>
          <td>{{ row.n }}</td>
          <td>{{ "%.4f"|format(row.model_logloss) }}</td>
          <td>{{ "%.4f"|format(row.market_logloss) }}</td>
          <td>{{ "%.4f"|format(row.model_brier) }}</td>
          <td>{{ "%.4f"|format(row.market_brier) }}</td>
        </tr>
        {% endfor %}
      </table>
    </div>

    <h3>Evaluation by Odds Bucket</h3>
    <div class="card">
      <table>
        <tr>
          <th>Bucket</th>
          <th>N</th>
          <th>Model LogLoss</th>
          <th>Market LogLoss</th>
          <th>Model Brier</th>
          <th>Market Brier</th>
        </tr>
        {% for row in model_metrics.odds_buckets %}
        <tr>
          <td>{{ row.bucket }}</td>
          <td>{{ row.n }}</td>
          <td>{{ "%.4f"|format(row.model_logloss) }}</td>
          <td>{{ "%.4f"|format(row.market_logloss) }}</td>
          <td>{{ "%.4f"|format(row.model_brier) }}</td>
          <td>{{ "%.4f"|format(row.market_brier) }}</td>
        </tr>
        {% endfor %}
      </table>
    </div>
    {% endif %}

    {% if pnl_time_buckets %}
    <h2>PnL by Time Remaining</h2>
    <div class="card">
      <table>
        <tr><th>Bucket (min)</th><th>N Trades</th><th>Total PnL</th><th>Avg PnL</th><th>Win Rate</th><th>Avg Edge</th></tr>
        {% for row in pnl_time_buckets %}
        <tr>
          <td>{{ row.bucket }}</td>
          <td>{{ row.n_trades }}</td>
          <td class="{{ 'positive' if row.total_pnl > 0 else 'negative' }}">src\sigqt\reporting\report_clean.py{{ "%.2f"|format(row.total_pnl) }}</td>
          <td>src\sigqt\reporting\report_clean.py{{ "%.2f"|format(row.avg_pnl) }}</td>
          <td>{{ "%.1f"|format(row.win_rate * 100) }}%</td>
          <td>{{ "%.3f"|format(row.avg_edge) }}</td>
        </tr>
        {% endfor %}
      </table>
    </div>
    {% endif %}

    {% if pnl_odds_buckets %}
    <h2>PnL by Odds Bucket</h2>
    <div class="card">
      <table>
        <tr><th>Bucket</th><th>N Trades</th><th>Total PnL</th><th>Avg PnL</th><th>Win Rate</th><th>Avg Edge</th></tr>
        {% for row in pnl_odds_buckets %}
        <tr>
          <td>{{ row.bucket }}</td>
          <td>{{ row.n_trades }}</td>
          <td class="{{ 'positive' if row.total_pnl > 0 else 'negative' }}">src\sigqt\reporting\report_clean.py{{ "%.2f"|format(row.total_pnl) }}</td>
          <td>src\sigqt\reporting\report_clean.py{{ "%.2f"|format(row.avg_pnl) }}</td>
          <td>{{ "%.1f"|format(row.win_rate * 100) }}%</td>
          <td>{{ "%.3f"|format(row.avg_edge) }}</td>
        </tr>
        {% endfor %}
      </table>
    </div>
    {% endif %}

    <h2>Full Summary (JSON)</h2>
    <div class="card">
      <pre>{{ summary_json }}</pre>
    </div>
  </div>
</body>
</html>
'''


def _export_pdf(html_path: Path, pdf_path: Path) -> None:
    try:
        result = subprocess.run(
            ["wkhtmltopdf", "--quiet", "--enable-local-file-access", str(html_path), str(pdf_path)],
            capture_output=True,
            text=True,
            timeout=30
        )
        if result.returncode != 0:
            raise RuntimeError("wkhtmltopdf failed: " + result.stderr)
    except FileNotFoundError:
        raise RuntimeError("wkhtmltopdf not found. Install from https://wkhtmltopdf.org/ or skip PDF export.")


def generate_report(cfg: Dict[str, Any], run_id: str = "latest", export_pdf: bool = False) -> Path:
    runs_dir = Path(cfg["paths"]["runs_dir"])
    if run_id == "latest":
        p = runs_dir / "latest_bt.txt"
        if not p.exists():
            raise ValueError("No latest backtest run found. Run backtest first.")
        run_id = p.read_text(encoding="utf-8").strip()

    run_dir = runs_dir / run_id
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    equity = pd.read_parquet(run_dir / "equity.parquet")
    trades = pd.read_parquet(run_dir / "trades.parquet")
    
    # Load model metrics if available
    model_run_id = summary.get("model_run_id", "")
    model_metrics = None
    if model_run_id:
        model_dir = runs_dir / model_run_id
        metrics_path = model_dir / "train_metrics.json"
        if metrics_path.exists():
            model_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    # Generate plots
    equity_png = "equity.png"
    edge_png = "edge.png"
    calibration_png = "calibration.png"

    # Equity curve
    plt.figure(figsize=(10, 4))
    if not equity.empty:
        e2 = equity.sort_values(["game_id", "sec_left"], ascending=[True, False]).reset_index(drop=True)
        plt.plot(range(len(e2)), e2["bankroll"].values, linewidth=2, color='#1a73e8')
        plt.axhline(y=summary["bankroll_start"], color='gray', linestyle='--', alpha=0.5, label='Start')
    plt.title("Bankroll Over Time", fontsize=14, fontweight='bold')
    plt.xlabel("Trade Sequence")
    plt.ylabel("Bankroll (src\sigqt\reporting\report_clean.py)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(run_dir / equity_png, dpi=150, bbox_inches='tight')
    plt.close()

    # Edge distribution
    plt.figure(figsize=(10, 4))
    if not trades.empty:
        plt.hist(trades["edge"].values, bins=50, color='#34a853', alpha=0.7, edgecolor='black')
        plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Edge')
    plt.title("Edge Distribution", fontsize=14, fontweight='bold')
    plt.xlabel("Edge (p_model - p_mkt)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(run_dir / edge_png, dpi=150, bbox_inches='tight')
    plt.close()

    # Calibration curve (model vs market)
    if model_metrics and "evaluation" in model_metrics:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Model calibration
        cal_model = model_metrics["evaluation"]["model"]["calibration"]
        ax1.plot(cal_model["prob_pred"], cal_model["prob_true"], 'o-', linewidth=2, markersize=6, label='Model', color='#1a73e8')
        ax1.plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Perfect')
        ax1.set_xlabel("Predicted Probability")
        ax1.set_ylabel("Observed Frequency")
        ax1.set_title("Model Calibration", fontweight='bold')
        ax1.legend()
        ax1.grid(alpha=0.3)
        
        # Market calibration
        if "market" in model_metrics["evaluation"]:
            cal_mkt = model_metrics["evaluation"]["market"]["calibration"]
            ax2.plot(cal_mkt["prob_pred"], cal_mkt["prob_true"], 'o-', linewidth=2, markersize=6, label='Market', color='#ea4335')
            ax2.plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Perfect')
            ax2.set_xlabel("Predicted Probability")
            ax2.set_ylabel("Observed Frequency")
            ax2.set_title("Market Calibration", fontweight='bold')
            ax2.legend()
            ax2.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(run_dir / calibration_png, dpi=150, bbox_inches='tight')
        plt.close()

    # Compute Sharpe
    sharpe = None
    if not trades.empty and len(trades) > 1:
        trade_returns = trades["pnl"].values
        if trade_returns.std() > 0:
            sharpe = trade_returns.mean() / trade_returns.std() * (len(trade_returns) ** 0.5)

    # Check if synthetic odds
    is_synthetic = cfg.get("odds", {}).get("provider") == "synthetic"

    # Render HTML
    template = Template(_TEMPLATE_HTML)
    html = template.render(
        run_id=run_id,
        summary=summary,
        summary_json=json.dumps(summary, indent=2),
        equity_png=equity_png,
        edge_png=edge_png,
        calibration_png=calibration_png,
        sharpe=sharpe,
        model_metrics=model_metrics,
        pnl_time_buckets=summary.get("time_bucket_pnl", []),
        pnl_odds_buckets=summary.get("odds_bucket_pnl", []),
        is_synthetic=is_synthetic,
    )
    out_path = run_dir / "report.html"
    out_path.write_text(html, encoding="utf-8")
    
    # PDF export if requested
    if export_pdf:
        pdf_path = run_dir / "report.pdf"
        try:
            _export_pdf(out_path, pdf_path)
            print("PDF: " + str(pdf_path))
        except Exception as e:
            print("Warning: PDF export failed: " + str(e))
    
    return out_path
