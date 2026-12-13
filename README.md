# AstraDefend — антифрод с ИИ (IHL Hackathon 2026)

`is_fraud` считает **ядро команды `antifraud_core.py`**: граф дропов, профиль клиента, жизненный цикл мерчантов. Ядро проверено на настоящих данных. Всё остальное — адаптер, ИИ, интерфейс оповещений Click — читает выходы ядра и логику ядра не меняет.

## Одной командой

```bash
STAGE=1 TEAM=alpha ./run_all.sh                 # Linux/macOS
.\run_all.ps1 -Stage 1 -Team alpha              # Windows
```

Порядок шагов:
1. зависимости;
2. ядро → `team_<TEAM>_stage<N>.csv`;
3. тест жалоб;
4. шлюз аномалий;
5. LLM-разбор;
6. ИИ-детектив;
7. сервер на http://localhost:8000.

Флаги: `NO_ANOMALY=1` / `-NoAnomaly` (не применять детектор аномалий), `NO_SERVER=1` / `-NoServer`.

**Данные:** `data/stage1/`, `data/stage2/` (`transactions.csv`, `clients.csv`, `merchants.csv`), жалобы — в `data/stage1/complaints.csv` или `./complaints.csv`. Если `data/stage1` нет, всё запускается на демо-данных `demo/` (`python gen_demo_data.py`). **Демо-результаты не для сдачи.**

## По шагам

```bash
python run_detector.py --stage 2 --team alpha    # = antifraud_core.run(2, "alpha", "."); история stage1 подтягивается
python -m pytest -q tests                        # жалобы (10/10 в окне [дата−4 дня; дата+1 день]), доля ≤1.5%, этап 2, LLM, API
python anomaly_gate.py --stage 2 --team alpha --apply
python llm_batch.py --stage 2                    # ИИ-разбор «Подозрительных» и «Простых» (кэш llm_cache.jsonl)
python -m uvicorn server:app --port 8000
python make_zip.py --team alpha --stage 2        # финальный архив
```

## Как устроено

| Слой | Файл | Что делает |
|---|---|---|
| **Ядро (is_fraud)** | `antifraud_core.py` | правила to_mule, mule_out, cashout, scam_shop, card_test, fail_split, night_big, takeover, structuring, mimicry, new_cat_big, same_attack. Score ≥3 → «Подозрительный», ≥1.5 → «Простой» |
| Запуск ядра | `run_detector.py` | только выбирает корень данных (`.` или `demo`) |
| Адаптер | `core_adapter.py` | `c_med`→`cli_med`, `mcat`→`category`, координаты мерчантов; признаки для экрана и LLM: операций за час, новых получателей за 6 ч, скорость пересылки у получателя. Окна жалоб |
| Аномалии | `anomaly_gate.py` | IsolationForest даёт +1 балл к score ядра для 0.5% самых аномальных операций с суммой ≥3× нормы. **Применяется только если** доля флагов ≤1.5% и у всех 10 клиентов из жалоб есть флаг в окне. Иначе выходы ядра не меняются. При применении делается бэкап `*_core_backup.csv`, отчёт пишется в `anomaly_stageN.json` |
| ИИ | `llm_explain.py`, `llm_batch.py` | уровень и 1–2 фразы объяснения. LLM может только повысить уровень и только с причиной; `is_fraud` от LLM не зависит |
| ИИ-детектив | `llm_detective.py` | по жалобам предлагает новые правила и проверяет их на данных |
| API и веб | `server.py`, `web/index.html` | живая лента (SSE), красные алерты со звуком, push «Это были вы?», путь денег, сеть дропов, карта, таймлайн жалобы, журнал Click |
| Запасной UI | `app.py` | `streamlit run app.py` |

## Переменные окружения

| Переменная | Зачем |
|---|---|
| `LLM_API_KEY`, `LLM_MODEL` (по умолчанию `gpt-4o-mini`), `LLM_BASE_URL` | ИИ-объяснения; без ключа — объяснения ядра |
| `CLICK_WEBHOOK_URL` | POST оповещений; для демо: `http://localhost:8000/api/click/mock` |
| `AF_OUT`, `AF_STAGE` | корень с выходами ядра и этап для UI |

Диплинки для демо: `/#graph`, `/#map`, `/#complaints`, `/#detective`, `/#tx=<id>`, `/?autostart=1&start=2026-10-09T18:00`.

Фронтенд берёт Tailwind, Chart.js, vis-network и Leaflet с CDN, а тайлы карты — с OpenStreetMap, поэтому на демо нужен интернет. Ядро и API работают офлайн.

## Презентационный UI

`http://localhost:8000/`: 6 экранов (Поток, Сеть дропов, Атака на клиента, Карта, Схемы, «Это были вы?»).
Переключение: ← → или клавиши 1–7, `D` или кнопка «Демо-режим» включает автопилот (~45 с на экран), `?demo=1` запускает его сразу.
Работает без интернета: d3 лежит в `web/vendor/`, контур карты в `web/data/`. Старый интерфейс открывается по `/classic`.
Быстрый старт на Windows: двойной клик по `run_all.cmd`. Он обходит запрет запуска .ps1, при занятом порте 8000 берёт следующий и сам открывает браузер.
Если `index.html` открыт файлом или через Live Server, страница сама найдёт сервер на :8000. Если сервера нет, она покажет, как его запустить.
Скриншоты всех экранов и 10-секундная запись экрана 1 лежат в `docs/screens/`.
