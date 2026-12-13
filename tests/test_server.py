"""Смоук-тест API поверх выходов ядра (нужен scored_stage*.csv: python run_detector.py --stage 1)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core_adapter as A  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = A.find_root(os.environ.get("AF_OUT"))
    if not A.stages(root):
        pytest.skip("нет scored_stage*.csv")
    os.environ["AF_OUT"] = root
    from fastapi.testclient import TestClient
    import server
    server.ALERT_LOG = str(tmp_path_factory.mktemp("log") / "alerts.jsonl")
    with TestClient(server.app) as c:
        yield c


def test_api(client):
    st = client.get("/api/stats").json()
    assert st["n"] > 0 and st["flagged"] > 0
    t = client.get("/api/transactions", params={"risk": "Подозрительный", "size": 5}).json()
    assert t["total"] >= st["flagged"] and len(t["items"]) == 5  # LLM может только повысить уровень
    tid = t["items"][0]["transaction_id"]
    d = client.get(f"/api/tx/{tid}", params={"live_llm": False}).json()
    assert d["transaction_id"] == tid and d["path"]["nodes"] and d["rules_text"]
    assert client.get(f"/api/timeline/{d['client_id']}").json()["items"]
    assert "nodes" in client.get("/api/graph").json()
    assert "merchants" in client.get("/api/map").json()
    comp = client.get("/api/complaints").json()["items"]
    assert all("complaint_date" in c for c in comp)
    a = client.post("/api/click/alert", json={"transaction_id": tid, "action": "block"}).json()
    assert a["transaction_id"] == tid and a["action"] == "block"
    assert client.get("/api/click/alerts").json()["items"][0]["alert_id"] == a["alert_id"]
    assert client.get("/").status_code == 200


def test_mule_path(client):
    t = client.get("/api/transactions", params={"rule": "to_mule", "size": 1}).json()
    if not t["items"]:
        pytest.skip("нет to_mule")
    d = client.get(f"/api/tx/{t['items'][0]['transaction_id']}", params={"live_llm": False}).json()
    assert len(d["path"]["edges"]) >= 2, d["path"]  # жертва -> дроп -> дальше
