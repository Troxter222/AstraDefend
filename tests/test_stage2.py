"""Этап 2 без правок кода: фейковый stage2 (последние 3 недели stage1, +21 день, новые ID)."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import antifraud as af  # noqa: E402
import make_fake_stage2  # noqa: E402


def test_fake_stage2(tmp_path):
    root = tmp_path / "fake"
    make_fake_stage2.main(os.environ.get("AF_ROOT"), str(root))
    res = af.run(2, "test", str(root), out=str(tmp_path / "out"))
    assert res["history_rows"] > 0, "история stage1 не подтянулась"
    assert 0.003 <= res["rate"] <= 0.015, f"доля флагов {res['rate']:.2%}"
    sub = pd.read_csv(tmp_path / "out" / "team_test_stage2.csv", dtype=str)
    s2 = pd.read_csv(root / "stage2" / "transactions.csv", dtype=str)
    assert set(sub.transaction_id) == set(s2.transaction_id), "сабмит должен содержать ровно операции stage2"
