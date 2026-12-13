# AstraDefend — антифрод с ИИ (IHL Hackathon 2026)

Каждой операции присваивается уровень риска «Лёгкий / Простой / Подозрительный». Для «Подозрительного» `is_fraud = 1`. К каждой операции есть объяснение от ИИ, а оператор получает «Оповещение в Click».

## Быстрый старт

```bash
pip install -r requirements.txt
python antifraud.py --stage 1 --team alpha     # -> team_alpha_stage1.csv  (~10 с)
python -m pytest -q tests                      # жалобы 26/26, доля флагов, этап 2, LLM, API
python -m uvicorn server:app --port 8000       # -> http://localhost:8000
```

Всё сразу: `./run_all.sh` (Linux/macOS) или `.\run_all.ps1 -Stage 2 -Team alpha` (Windows).

**Данные.** Положите CSV хакатона в `data/stage1/` и `data/stage2/`. Пока их нет, `python gen_demo_data.py` создаёт демо-данные в том же формате в `data_demo/`. Детектор берёт их автоматически, но только если папки `data/stage1` нет.

## Этап 2 (без правок кода)

```bash
python antifraud.py --stage 2 --team alpha     # история stage1 подтягивается автоматически
python llm_batch.py --stage 2                  # ИИ-разбор «Подозрительных» и «Простых» (кэш llm_cache.jsonl)
python make_zip.py --team alpha --stage 2      # финальный архив
```

Проверка на новых данных: `python make_fake_stage2.py && python antifraud.py --stage 2 --root data_fake --out out_fake`. Скрипт берёт последние 3 недели stage1, сдвигает их на +21 день и меняет ID операций.

## Как устроено

| Слой | Файл | Что делает |
|---|---|---|
| Признаки клиента | `antifraud.py: features` | норма суммы (медиана), новые контрагенты, ночь, сессия за 1 ч, новые получатели за 6 ч, расстояние от «дома», доля быстро пересылаемых денег у получателя |
| Граф дропов | `antifraud.py: mule_graph` | дроп 1-го уровня получает ≥5× нормы от ≥3 **новых** отправителей и пересылает ≥70% каждого перевода за 3 ч; дальше дроп 2-го уровня и мерчант обнала |
| Правила | `antifraud.py: score` | to_mule, mule_out, cashout, scam_shop, card_test, fail_split, structuring, mimicry, takeover, night_big, new_cat_big, same_attack |
| Аномалии | `antifraud.py: anomaly_points` | IsolationForest по признакам клиента даёт +1…1.5 балла (для схем, которых не было в этапе 1) |
| ИИ | `llm_explain.py`, `llm_batch.py` | LLM (OpenAI-совместимый API) выдаёт уровень и 1–2 фразы объяснения. Итог = max(правила, LLM), но LLM может только повысить уровень и только с явной причиной. **`is_fraud` считается только по правилам** |
| ИИ-детектив | `llm_detective.py` | читает жалобы и предлагает новые правила, каждое сразу проверяется на данных |
| API и веб | `server.py`, `web/index.html` | живая лента (SSE), красные алерты со звуком, push «Это были вы?», путь денег, сеть дропов, карта, таймлайн, журнал Click |
| Запасной UI | `app.py` | `streamlit run app.py` |

Пороги по времени относительные: прогрев «нового контрагента» = доля окна данных или ≥10 прошлых операций. Скам-магазин определяется по сроку жизни в данных, а не по календарной дате. ID в логике не захардкожены.

## Переменные окружения

| Переменная | Зачем |
|---|---|
| `LLM_API_KEY`, `LLM_MODEL` (по умолчанию `gpt-4o-mini`), `LLM_BASE_URL` | ИИ-объяснения; без ключа объяснения берутся из правил |
| `CLICK_WEBHOOK_URL` | куда POST-ом отправлять оповещения. Для демо: `http://localhost:8000/api/click/mock` |
| `AF_STAGE`, `AF_OUT`, `AF_ROOT` | какой этап показывать в UI и где лежат файлы |

## API

`GET /api/stats` · `GET /api/transactions?risk=&rule=&q=&page=` · `GET /api/tx/{id}` (история клиента, ИИ-объяснение, путь денег) · `GET /api/stream?speed=&start=&limit=` (SSE) · `POST /api/click/alert` · `GET /api/click/alerts` · `GET /api/graph` · `GET /api/map` · `GET /api/timeline/{client}` · `GET /api/complaints` · `GET|POST /api/detective`

Диплинки для демо: `/#graph`, `/#map`, `/#complaints`, `/#detective`, `/#tx=<id>`, `/?autostart=1&start=2025-11-05T18:00`.

Фронтенд подгружает Tailwind, Chart.js, vis-network и Leaflet с CDN, а тайлы карты — с OpenStreetMap, поэтому на демо нужен интернет. Детектор и API работают офлайн.
