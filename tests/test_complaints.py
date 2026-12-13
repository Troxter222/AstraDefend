"""Регрессия: все операции из жалоб помечены, доля флагов в разумных пределах.

    python -m pytest -q tests
Данные: data/ (настоящие), иначе data_demo/. Переопределить: env AF_ROOT.
"""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import antifraud as af  # noqa: E402

ROOT = af.resolve_root(os.environ.get("AF_ROOT"))


@pytest.fixture(scope="module")
def stage1(tmp_path_factory):
    out = tmp_path_factory.mktemp("s1")
    res = af.run(1, "test", ROOT, out=str(out), verbose=True)
    return res, out


def test_all_complaints_flagged(stage1):
    res, out = stage1
    assert res["complaints"] > 0, "в complaints.csv не найдено ни одного ID операции"
    s = pd.read_csv(out / "scored_stage1.csv", dtype={"transaction_id": str})
    ids = af.complaint_tx_ids(ROOT, 1, s.transaction_id)
    missed = s[s.transaction_id.isin(ids) & (s.is_fraud == 0)]
    assert missed.empty, "пропущены операции из жалоб:\n" + missed[["transaction_id", "score", "reasons"]].to_string()


def test_flag_rate(stage1):
    res, _ = stage1
    assert 0.003 <= res["rate"] <= 0.015, f"доля флагов {res['rate']:.2%} вне [0.3%, 1.5%]"


def test_submission_format(stage1):
    _, out = stage1
    sub = pd.read_csv(out / "team_test_stage1.csv")
    assert list(sub.columns) == ["transaction_id", "is_fraud"]
    assert sub.transaction_id.is_unique and set(sub.is_fraud.unique()) <= {0, 1}
