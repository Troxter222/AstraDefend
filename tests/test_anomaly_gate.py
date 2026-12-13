"""Шлюз аномалий: не трогает ядро, если жалобы не проходят; при прохождении — только добавляет флаги и делает бэкап."""
import os
import shutil
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import anomaly_gate as G  # noqa: E402
import core_adapter as A  # noqa: E402


@pytest.fixture
def root(tmp_path):
    src = A.find_root(None)
    if 1 not in A.stages(src):
        pytest.skip("нет scored_stage1.csv")
    for f in ("scored_stage1.csv", "mules_stage1.csv", "merchants_profile_stage1.csv", "team_alpha_stage1.csv"):
        shutil.copy(os.path.join(src, f), tmp_path / f)
    os.makedirs(tmp_path / "data" / "stage1")
    shutil.copy(os.path.join(src, "data", "stage1", "merchants.csv"), tmp_path / "data" / "stage1")
    return str(tmp_path)


def test_refuses_when_complaints_fail(root, monkeypatch):
    monkeypatch.setattr(G, "complaints_ok", lambda s, f, r, st: ([{"window_tx": ["x"], "flagged_tx": []}], 0))
    before = pd.read_csv(os.path.join(root, "team_alpha_stage1.csv"))
    rep = G.main(1, "alpha", root, apply=True)
    assert not rep["ok"] and not rep["applied"]
    assert before.equals(pd.read_csv(os.path.join(root, "team_alpha_stage1.csv")))


def test_applies_only_adds_flags(root, monkeypatch):
    monkeypatch.setattr(G, "complaints_ok", lambda s, f, r, st: ([{"window_tx": ["x"], "flagged_tx": ["x"]}], 1))
    before = pd.read_csv(os.path.join(root, "team_alpha_stage1.csv"), dtype={"transaction_id": str})
    rep = G.main(1, "alpha", root, apply=True)
    after = pd.read_csv(os.path.join(root, "team_alpha_stage1.csv"), dtype={"transaction_id": str})
    assert rep["applied"] and os.path.exists(os.path.join(root, "team_alpha_stage1_core_backup.csv"))
    m = before.merge(after, on="transaction_id", suffixes=("_core", "_new"))
    assert (m.is_fraud_new >= m.is_fraud_core).all() and m.is_fraud_new.mean() <= G.MAX_RATE
    assert G.main(1, "alpha", root, apply=True) is None  # повторно не применяется
