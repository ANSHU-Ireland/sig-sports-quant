from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import typer

from sigqt.config import load_config

app = typer.Typer(add_completion=False, help="SIG sports quant-style NBA in-play pipeline")


@app.command("make-dataset")
def make_dataset(
    season: int = typer.Option(..., help="Season year, e.g. 2023"),
    config: Path = typer.Option(Path("configs/default.yaml"), exists=True),
    odds_provider: Optional[str] = typer.Option(None, help="Override odds.provider"),
    max_games: Optional[int] = typer.Option(None, help="Limit to first N games (for testing)"),
):
    """Ingest PBP + odds, align to canonical timeline, write parquet datasets."""
    cfg = load_config(config)
    if odds_provider:
        cfg["odds"]["provider"] = odds_provider

    from sigqt.ingest.pbp_nba import ingest_nba_pbp_season
    from sigqt.market.odds_providers import load_odds_snapshots
    from sigqt.align.timeline import build_aligned_dataset
    import os

    # Allow env override for quickstart scripts
    if max_games is None and "SIGQT_MAX_GAMES" in os.environ:
        max_games = int(os.environ["SIGQT_MAX_GAMES"])

    data_dir = Path(cfg["paths"]["data_dir"])
    raw_dir = Path(cfg["paths"]["raw_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    pbp_path = raw_dir / f"pbp_events_{season}.parquet"
    odds_path = raw_dir / f"odds_snapshots_{season}.parquet"
    aligned_path = processed_dir / f"aligned_{season}.parquet"

    typer.echo(f"Ingesting NBA PBP for season {season} -> {pbp_path}")
    pbp_df = ingest_nba_pbp_season(season=season, max_games=max_games)
    pbp_df.to_parquet(pbp_path, index=False)

    typer.echo(f"Loading odds snapshots provider={cfg['odds']['provider']} -> {odds_path}")
    odds_df = load_odds_snapshots(cfg=cfg, season=season, pbp_events=pbp_df)
    odds_df.to_parquet(odds_path, index=False)

    typer.echo(f"Aligning odds to PBP state -> {aligned_path}")
    aligned_df = build_aligned_dataset(pbp_events=pbp_df, odds_snapshots=odds_df)
    
    # Enrich with pre-game priors (synthetic for now)
    from sigqt.market.pregame import synthetic_pregame_odds, add_pregame_priors
    pregame_df = synthetic_pregame_odds(pbp_df)
    aligned_df = add_pregame_priors(aligned_df, pregame_df)
    
    aligned_df.to_parquet(aligned_path, index=False)

    typer.echo(f"Done: {len(aligned_df):,} aligned snapshots")


@app.command("train-model")
def train_model(
    season: int = typer.Option(..., help="Train season"),
    holdout: int = typer.Option(..., help="Holdout season"),
    config: Path = typer.Option(Path("configs/default.yaml"), exists=True),
):
    """Train baseline win-prob model and write artifact."""
    cfg = load_config(config)
    from sigqt.model.train import train_and_save

    processed_dir = Path(cfg["paths"]["processed_dir"])
    train_path = processed_dir / f"aligned_{season}.parquet"
    holdout_path = processed_dir / f"aligned_{holdout}.parquet"

    run_id = train_and_save(cfg=cfg, train_path=train_path, holdout_path=holdout_path)
    typer.echo(f"run_id={run_id}")


@app.command("backtest")
def backtest(
    season: int = typer.Option(...),
    threshold: float = typer.Option(0.02),
    slippage: float = typer.Option(0.003),
    commission: float = typer.Option(0.02),
    run_id: str = typer.Option("latest", help="Model run id (or 'latest')"),
    config: Path = typer.Option(Path("configs/default.yaml"), exists=True),
):
    """Run backtest using aligned dataset and trained model."""
    cfg = load_config(config)
    from sigqt.backtest.run import run_backtest

    processed_dir = Path(cfg["paths"]["processed_dir"])
    data_path = processed_dir / f"aligned_{season}.parquet"

    bt_run_id = run_backtest(
        cfg=cfg,
        aligned_path=data_path,
        model_run_id=run_id,
        threshold=threshold,
        slippage=slippage,
        commission=commission,
    )
    typer.echo(f"run_id={bt_run_id}")


@app.command("make-report")
def make_report(
    run_id: str = typer.Option("latest"),
    config: Path = typer.Option(Path("configs/default.yaml"), exists=True),
    pdf: bool = typer.Option(False, help="Also generate PDF (requires wkhtmltopdf)"),
):
    """Generate HTML report for a backtest run."""
    cfg = load_config(config)
    from sigqt.reporting.report import generate_report

    out = generate_report(cfg=cfg, run_id=run_id, export_pdf=pdf)
    typer.echo(str(out))


@app.command("show-config")
def show_config(config: Path = typer.Option(Path("configs/default.yaml"), exists=True)):
    cfg = load_config(config)
    typer.echo(json.dumps(cfg, indent=2, sort_keys=True))


@app.command("sensitivity")
def sensitivity(
    season: int = typer.Option(...),
    run_id: str = typer.Option("latest", help="Model run id"),
    config: Path = typer.Option(Path("configs/default.yaml"), exists=True),
):
    """Run sensitivity sweep across threshold/slippage/commission."""
    cfg = load_config(config)
    from sigqt.backtest.sensitivity import run_sensitivity_sweep, SweepParams
    
    processed_dir = Path(cfg["paths"]["processed_dir"])
    data_path = processed_dir / f"aligned_{season}.parquet"
    
    if not data_path.exists():
        typer.echo(f"Error: {data_path} not found. Run make-dataset first.", err=True)
        raise typer.Exit(1)
    
    df = pd.read_parquet(data_path)
    
    # Load model
    from sigqt.backtest.run import _resolve_model_run
    import pickle
    
    resolved_model = _resolve_model_run(cfg, run_id)
    runs_dir = Path(cfg["paths"]["runs_dir"])
    model_dir = runs_dir / resolved_model
    
    model = pickle.loads((model_dir / "model.pkl").read_bytes())
    cols = json.loads((model_dir / "model_features.json").read_text(encoding="utf-8"))["columns"]
    
    from sigqt.model.features import make_features
    X = make_features(df)[cols]
    df = df.copy()
    df["p_model_home"] = model.predict_proba(X)[:, 1]
    
    # Define sweep
    sweep = SweepParams(
        threshold=[0.01, 0.015, 0.02, 0.025, 0.03, 0.04],
        slippage=[0.001, 0.002, 0.003, 0.005, 0.01],
        commission=[0.01, 0.02, 0.03],
    )
    
    bt_cfg = cfg["backtest"]
    base_cfg = {
        "throttle_seconds": int(bt_cfg["throttle_seconds"]),
        "bankroll_start": float(bt_cfg["stake"]["bankroll_start"]),
        "kelly_mult": float(bt_cfg["stake"]["kelly_mult"]),
        "max_fraction": float(bt_cfg["stake"]["max_fraction"]),
        "max_per_game_fraction": float(bt_cfg["stake"]["max_per_game_fraction"]),
        "min_sec_left": float(bt_cfg["filters"]["min_sec_left"]),
        "max_sec_left": float(bt_cfg["filters"]["max_sec_left"]),
        "min_odds": float(bt_cfg["filters"]["min_odds"]),
        "max_odds": float(bt_cfg["filters"]["max_odds"]),
        "stop_trade_final_seconds": float(bt_cfg["risk"]["stop_trade_final_seconds"]),
    }
    
    typer.echo("Running sensitivity sweep...")
    results = run_sensitivity_sweep(df, base_cfg, sweep)
    
    # Save results
    out_path = runs_dir / f"sensitivity_{season}.csv"
    results.to_csv(out_path, index=False)
    typer.echo(f"Saved: {out_path}")
    typer.echo(f"\nTop 5 by Sharpe:\n{results.nlargest(5, 'sharpe')[['threshold', 'slippage', 'commission', 'sharpe', 'pnl']]}")
