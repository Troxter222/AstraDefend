#!/usr/bin/env bash
# AstraDefend одной командой: зависимости -> ядро -> тест жалоб -> шлюз аномалий -> LLM -> детектив -> сервер
#   STAGE=2 TEAM=alpha ./run_all.sh
# env: LLM_API_KEY (опц.), LLM_MODEL (gpt-4o-mini), LLM_BASE_URL (опц.), CLICK_WEBHOOK_URL (опц.), PORT (8000),
#      NO_ANOMALY=1 — не применять детектор аномалий даже если условия выполнены, NO_SERVER=1 — не запускать сервер
set -uo pipefail
cd "$(dirname "$0")"
STAGE="${STAGE:-1}"; TEAM="${TEAM:-alpha}"; PORT="${PORT:-8000}"; PY="${PY:-python3}"

$PY -m pip install -q -r requirements.txt || exit 1
if [ -f data/stage1/transactions.csv ]; then ROOT=.; else
  echo "!!! нет data/stage1 — работаю на ДЕМО-данных demo/ (не для сдачи)"; ROOT=demo
  [ -f demo/data/stage1/transactions.csv ] || $PY gen_demo_data.py
fi

# 1) ядро команды — источник is_fraud
if [ "$STAGE" -ge 2 ] && [ ! -f "$ROOT/anomaly_stage1.json" ]; then
  $PY run_detector.py --stage 1 --team "$TEAM" --root "$ROOT" && $PY anomaly_gate.py --stage 1 --team "$TEAM" --root "$ROOT"
fi
$PY run_detector.py --stage "$STAGE" --team "$TEAM" --root "$ROOT" || exit 1

# 2) тест жалоб (на настоящих данных) + 3) детектор аномалий только если безопасно
AF_ROOT="$ROOT" $PY -m pytest -q tests/test_complaints.py || echo "!!! ТЕСТ ЖАЛОБ НЕ ПРОШЁЛ"
if [ "${NO_ANOMALY:-0}" = "1" ]; then $PY anomaly_gate.py --stage "$STAGE" --team "$TEAM" --root "$ROOT"
else $PY anomaly_gate.py --stage "$STAGE" --team "$TEAM" --root "$ROOT" --apply; fi

# 4) ИИ: объяснения и детектив
$PY llm_batch.py --stage "$STAGE" --out "$ROOT"
[ -f "$ROOT/scored_stage1.csv" ] && $PY llm_detective.py --stage 1 --out "$ROOT"

echo "== Сабмит: $ROOT/team_${TEAM}_stage${STAGE}.csv"
[ "${NO_SERVER:-0}" = "1" ] && exit 0
echo "== Открывайте http://localhost:${PORT}"
AF_OUT="$ROOT" AF_STAGE="$STAGE" $PY -m uvicorn server:app --host 0.0.0.0 --port "$PORT"
