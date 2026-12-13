"""Регрессия ядра (antifraud_core.py) на НАСТОЯЩИХ данных data/stage1:
  - у каждого клиента из complaints.csv в окне [дата−4 дня; дата+1 день] есть операция с is_fraud=1;
  - доля is_fraud ≤ 1.5%.
Жалобы ищутся в data/stage1/complaints.csv, затем в ./complaints.csv.
Без data/stage1 (только демо) реальная проверка пропускается; логика окна проверяется отдельно.

    python -m pytest -q tests/test_complaints.py
"""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core_adapter as A  # noqa: E402

MAX_RATE = 0.015
ROOT = os.environ.get("AF_ROOT", ".")
HAS_REAL = os.path.exists(os.path.join(ROOT, "data", "stage1", "transactions.csv"))


def complaint_misses(scored, complaints):
    """Возвращает жалобы, у клиента которых в окне [дата−4 дня; дата+1 день] нет is_fraud=1."""
    ts = pd.to_datetime(scored["timestamp"])
    miss = []
    for _, k in complaints.iterrows():
        d = pd.to_datetime(k["complaint_date"])
        w = scored[(scored.client_id == k["client_id"]) & (ts >= d - pd.Timedelta(days=4)) & (ts <= d + pd.Timedelta(days=1))]
        if not (w.is_fraud.astype(int) == 1).any():
            miss.append(f"{k.get('complaint_id', '')} {k['client_id']} {k['complaint_date']}: операций в окне {len(w)}, помеченных 0")
    return miss


@pytest.fixture(scope="module")
def real_stage1():
    if not HAS_REAL:
        pytest.skip("нет настоящих данных data/stage1 — проверка жалоб имеет смысл только на них")
    import antifraud_core as core
    core.OFF.clear()
    core.run(1, "pytest", ROOT)  # свежий прогон ядра
    os.remove(os.path.join(ROOT, "team_pytest_stage1.csv"))
    scored = pd.read_csv(os.path.join(ROOT, "scored_stage1.csv"), dtype={"transaction_id": str, "client_id": str})
    cp = A.complaints_path(ROOT, 1)
    assert cp, "не найден complaints.csv (data/stage1/ или корень)"
    return scored, pd.read_csv(cp, dtype=str)


def test_every_complaint_has_flag_in_window(real_stage1):
    scored, complaints = real_stage1
    assert len(complaints) == 10, f"ожидалось 10 жалоб, найдено {len(complaints)}"
    miss = complaint_misses(scored, complaints)
    assert not miss, "жалобы без помеченной операции в окне:\n" + "\n".join(miss)


def test_flag_rate(real_stage1):
    scored, _ = real_stage1
    rate = scored.is_fraud.astype(int).mean()
    assert rate <= MAX_RATE, f"доля флагов {rate:.2%} > {MAX_RATE:.1%}"


def test_window_logic():
    """Окно включает дату−4 дня и дату+1 день, но не дальше."""
    s = pd.DataFrame({"client_id": ["C1"] * 4 + ["C2"], "is_fraud": [0, 1, 0, 1, 1],
                      "timestamp": ["2026-10-01 10:00", "2026-10-06 00:00", "2026-10-07 00:00", "2026-10-08 00:00", "2026-10-05 12:00"]})
    k = lambda c, d: pd.DataFrame({"complaint_id": ["K"], "client_id": [c], "complaint_date": [d]})
    assert complaint_misses(s, k("C1", "2026-10-10")) == []         # 06.10 = дата−4 дня — входит
    assert complaint_misses(s, k("C1", "2026-10-05")) == []         # 06.10 = дата+1 день — входит
    assert len(complaint_misses(s, k("C1", "2026-10-04"))) == 1     # 06.10 > дата+1 день
    assert len(complaint_misses(s, k("C1", "2026-10-14"))) == 1     # окно 10.10–15.10: помеченных нет
    assert len(complaint_misses(s, k("C2", "2026-10-11"))) == 1     # 05.10 12:00 < дата−4 дня (07.10)
