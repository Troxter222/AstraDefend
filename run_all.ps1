# AstraDefend для Windows:  .\run_all.ps1 -Stage 2 -Team alpha
param([int]$Stage = 1, [string]$Team = "alpha", [int]$Port = 8000)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = "python"
if (Test-Path "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe") { $py = "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" }

& $py -m pip install -q -r requirements.txt
if (-not (Test-Path "data\stage1\transactions.csv") -and -not (Test-Path "data_demo\stage1\transactions.csv")) {
    Write-Host "! нет data\stage1 — генерирую демо-данные"; & $py gen_demo_data.py
}
& $py antifraud.py --stage $Stage --team $Team
& $py -m pytest -q tests/test_complaints.py
if ($LASTEXITCODE -ne 0) { Write-Host "!!! ТЕСТ ЖАЛОБ НЕ ПРОШЁЛ — проверьте правила" -ForegroundColor Red }
& $py llm_batch.py --stage $Stage
& $py llm_detective.py --stage 1
Write-Host "Сабмит: team_${Team}_stage${Stage}.csv"
Write-Host "Открывайте http://localhost:$Port"
$env:AF_STAGE = "$Stage"
& $py -m uvicorn server:app --host 0.0.0.0 --port $Port
