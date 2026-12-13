# AstraDefend одной командой (Windows):  .\run_all.ps1 -Stage 2 -Team alpha [-NoAnomaly] [-NoServer]
# ядро -> тест жалоб -> шлюз аномалий -> LLM -> детектив -> сервер
param([int]$Stage = 1, [string]$Team = "alpha", [int]$Port = 8000, [switch]$NoAnomaly, [switch]$NoServer)
Set-Location $PSScriptRoot
$py = "python"
if (Test-Path "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe") { $py = "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" }

& $py -m pip install -q -r requirements.txt
if (Test-Path "data\stage1\transactions.csv") { $root = "." } else {
    Write-Host "!!! нет data\stage1 — работаю на ДЕМО-данных demo\ (не для сдачи)" -ForegroundColor Yellow; $root = "demo"
    if (-not (Test-Path "demo\data\stage1\transactions.csv")) { & $py gen_demo_data.py }
}

# 1) ядро команды — источник is_fraud
if ($Stage -ge 2 -and -not (Test-Path "$root\anomaly_stage1.json")) {
    & $py run_detector.py --stage 1 --team $Team --root $root; & $py anomaly_gate.py --stage 1 --team $Team --root $root
}
& $py run_detector.py --stage $Stage --team $Team --root $root
if ($LASTEXITCODE -ne 0) { Write-Host "!!! ядро упало" -ForegroundColor Red; exit 1 }

# 2) тест жалоб + 3) детектор аномалий только если безопасно
$env:AF_ROOT = $root
& $py -m pytest -q tests/test_complaints.py
if ($LASTEXITCODE -ne 0) { Write-Host "!!! ТЕСТ ЖАЛОБ НЕ ПРОШЁЛ" -ForegroundColor Red }
if ($NoAnomaly) { & $py anomaly_gate.py --stage $Stage --team $Team --root $root }
else { & $py anomaly_gate.py --stage $Stage --team $Team --root $root --apply }

# 4) ИИ: объяснения и детектив
& $py llm_batch.py --stage $Stage --out $root
if (Test-Path "$root\scored_stage1.csv") { & $py llm_detective.py --stage 1 --out $root }

Write-Host "== Сабмит: $root\team_${Team}_stage${Stage}.csv" -ForegroundColor Green
if ($NoServer) { exit 0 }
# порт занят (например, сервер уже запущен) -> берём следующий свободный
while (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    Write-Host "порт $Port занят, пробую $($Port + 1)" -ForegroundColor Yellow; $Port++
}
Write-Host "== Открывайте http://localhost:$Port  (старый интерфейс: /classic)" -ForegroundColor Green
# браузер откроется сам, когда сервер успеет подняться
Start-Process cmd -ArgumentList "/c timeout /t 5 >nul & start http://localhost:$Port/" -WindowStyle Hidden
$env:AF_OUT = $root; $env:AF_STAGE = "$Stage"
& $py -m uvicorn server:app --host 0.0.0.0 --port $Port
