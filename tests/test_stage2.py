"""Этап 2 без правок кода: ядро на фейковом stage2 (последние 3 недели stage1, +21 день, новые ID)."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import make_fake_stage2  # noqa: E402
import run_detector  # noqa: E402


def test_fake_stage2(tmp_path):
    root = str(tmp_path / "fake")
    make_fake_stage2.main(None, root)
    _, F, out = run_detector.main(2, "test", root)
    s2 = pd.read_csv(os.path.join(root, "data", "stage2", "transactions.csv"), dtype=str)
    assert set(out.transaction_id.astype(str)) == set(s2.transaction_id), "сабмит должен содержать ровно операции stage2"
    assert len(F) > len(s2), "история stage1 не подтянулась"
    assert out.is_fraud.mean() <= 0.015, f"доля флагов {out.is_fraud.mean():.2%}"
    sc = pd.read_csv(os.path.join(root, "scored_stage2.csv"), dtype=str)
    assert len(sc) == len(s2)
