# Install script for Windows (PowerShell)

Write-Host "Installing sig-sports-quant..." -ForegroundColor Cyan

# Check Python version
$pythonVersion = python --version 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "Error: Python not found. Install Python 3.10+ first." -ForegroundColor Red
    exit 1
}

Write-Host "Found: $pythonVersion" -ForegroundColor Green

# Install package in editable mode
Write-Host "`nInstalling dependencies..." -ForegroundColor Cyan
python -m pip install --upgrade pip
python -m pip install -e .

if ($LASTEXITCODE -eq 0) {
    Write-Host "`nInstallation complete!" -ForegroundColor Green
    Write-Host "`nVerify with: sigqt --help" -ForegroundColor Yellow
} else {
    Write-Host "`nInstallation failed!" -ForegroundColor Red
    exit 1
}
