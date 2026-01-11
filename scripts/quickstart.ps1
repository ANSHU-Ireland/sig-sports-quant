# Quickstart: run full pipeline with synthetic odds

Write-Host "Running quickstart pipeline (synthetic odds)..." -ForegroundColor Cyan

# Activate venv
if (Test-Path ".venv\Scripts\Activate.ps1") {
    . .\.venv\Scripts\Activate.ps1
    Write-Host "Activated virtual environment`n" -ForegroundColor Green
}

# Dataset
Write-Host "[1/4] Making dataset (season 2023)..." -ForegroundColor Yellow
python -m sigqt make-dataset --season 2023 --odds-provider synthetic --max-games 10
if ($LASTEXITCODE -ne 0) { exit 1 }

# Train
Write-Host "`n[2/4] Training model (train=2023, holdout=2023)..." -ForegroundColor Yellow
python -m sigqt train-model --season 2023 --holdout 2023
if ($LASTEXITCODE -ne 0) { exit 1 }

# Backtest
Write-Host "`n[3/4] Running backtest..." -ForegroundColor Yellow
python -m sigqt backtest --season 2023 --threshold 0.02 --slippage 0.003 --commission 0.02
if ($LASTEXITCODE -ne 0) { exit 1 }

# Report
Write-Host "`n[4/4] Generating report..." -ForegroundColor Yellow
$reportPath = python -m sigqt make-report --run-id latest
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "`nSuccess! Report generated at: $reportPath" -ForegroundColor Green
