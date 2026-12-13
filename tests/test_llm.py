"""LLM-батч против локального мок-сервера OpenAI API: проверка async, кэша, merge уровней и fallback."""
import json
import os
import socket
import sys
import threading
import time

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import llm_explain as L  # noqa: E402


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture(scope="module")
def mock_llm():
    import uvicorn
    from fastapi import FastAPI, Request
    app = FastAPI()
    calls = {"n": 0}

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        calls["n"] += 1
        body = await req.json()
        txt = body["messages"][-1]["content"]
        lvl = "Подозрительный" if "ночь: True" in txt else "Простой"
        content = json.dumps({"level": lvl, "explanation": "Тест: крупная сумма новому получателю.",
                              "upgrade_reason": "ночная операция" if lvl == "Подозрительный" else "", "scheme": "тест"}, ensure_ascii=False)
        return {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}

    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}/v1", calls
    srv.should_exit = True


def test_merge_level():
    assert L.merge_level("Простой", {"llm_level": "Подозрительный", "upgrade_reason": "x"}) == "Подозрительный"
    assert L.merge_level("Простой", {"llm_level": "Подозрительный", "upgrade_reason": ""}) == "Простой"
    assert L.merge_level("Подозрительный", {"llm_level": "Лёгкий", "upgrade_reason": "x"}) == "Подозрительный"


def test_batch_with_mock(mock_llm, tmp_path, monkeypatch):
    url, calls = mock_llm
    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.setenv("LLM_BASE_URL", url)
    import llm_batch
    rows = []
    for i in range(30):
        rows.append(dict(transaction_id=f"T{i}", timestamp=f"2025-11-10 0{i % 10}:00:00", client_id=f"C{i % 5}", amount=1e6, status="success",
                         type="p2p", merchant_id=None, recipient_id="R", category="—", cli_med=5e4, ratio=20, new_cp=True, night=(i % 2 == 0),
                         sess_n=1, new6h=1, geo_km=0, rcp_fast_fwd=0, score=2.0, reasons="night_big", explain="тест", risk="Простой",
                         latitude=None, longitude=None, is_fraud=0, stage=2))
    pd.DataFrame(rows).to_csv(tmp_path / "scored_stage2.csv", index=False)
    cache = str(tmp_path / "cache.jsonl")
    df = llm_batch.main(2, str(tmp_path), cache_path=cache)
    assert (df.source == "llm").all() and len(df) == 30
    assert (df.final_level == "Подозрительный").sum() == 15  # повышено только с причиной
    n = calls["n"]
    llm_batch.main(2, str(tmp_path), cache_path=cache)  # второй прогон — всё из кэша
    assert calls["n"] == n


def test_fallback_without_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    r = L.explain(dict(transaction_id="T", risk="Простой", explain="из правил"))
    assert r["source"] == "rules" and r["llm_explanation"] == "из правил"
