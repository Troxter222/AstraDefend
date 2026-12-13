#!/usr/bin/env bash
# AstraDefend: зависимости -> детектор -> тесты -> LLM-батч -> детектив -> сервер
#   STAGE=2 TEAM=alpha ./run_all.sh
# env: LLM_API_KEY (опц.), LLM_MODEL (gpt-4o-mini), LLM_BASE_URL (опц.), CLICK_WEBHOOK_URL (опц.), PORT (8000)
set -euo pipefail
cd "$(dirname "$0")"
STAGE="${STAGE:-1}"
TEAM="${TEAM:-alpha}"
PORT="${PORT:-8000}"
PY="${PY:-python3}"

$PY -m pip install -q -r requirements.txt
if [ ! -f data/stage1/transactions.csv ] && [ ! -f data_demo/stage1/transactions.csv ]; then
  echo "! нет data/stage1 — генерирую демо-данные"; $PY gen_demo_data.py
fi
$PY antifraud.py --stage "$STAGE" --team "$TEAM"
$PY -m pytest -q tests/test_complaints.py || echo "!!! ТЕСТ ЖАЛОБ НЕ ПРОШЁЛ — проверьте правила"
$PY llm_batch.py --stage "$STAGE"
$PY llm_detective.py --stage 1 || true
echo "Сабмит: team_${TEAM}_stage${STAGE}.csv"
echo "Открывайте http://localhost:${PORT}"
AF_STAGE="$STAGE" $PY -m uvicorn server:app --host 0.0.0.0 --port "$PORT"
