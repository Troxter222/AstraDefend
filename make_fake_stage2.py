"""Фейковый stage2 для проверки «ядро работает на новых данных без правок».

История = stage1 до среза; stage2 = последние 3 недели stage1, сдвинутые на +21 день, с новыми ID операций.
Клиенты и мерчанты те же — так проверяется, что история stage1 подтягивается.

    python make_fake_stage2.py [--src .] [--dst fake]
    python run_detector.py --stage 2 --root fake
"""
import argparse
import os
import shutil

import pandas as pd


def main(src=None, dst="fake", days=21):
    if src is None:
        src = "." if os.path.exists(os.path.join("data", "stage1", "transactions.csv")) else "demo"
    s_in = os.path.join(src, "data", "stage1")
    s1, s2 = os.path.join(dst, "data", "stage1"), os.path.join(dst, "data", "stage2")
    os.makedirs(s1, exist_ok=True)
    os.makedirs(s2, exist_ok=True)
    for f in ("clients.csv", "merchants.csv", "complaints.csv"):
        if os.path.exists(os.path.join(s_in, f)):
            shutil.copy(os.path.join(s_in, f), s1)
            if f != "complaints.csv":
                shutil.copy(os.path.join(s_in, f), s2)  # ядро читает справочники из data/stageN
    tx = pd.read_csv(os.path.join(s_in, "transactions.csv"), dtype=str)
    ts = pd.to_datetime(tx.timestamp)
    cut = ts.max() - pd.Timedelta(days=days)
    part = tx[ts > cut].copy()
    part["timestamp"] = (pd.to_datetime(part.timestamp) + pd.Timedelta(days=days)).dt.strftime("%Y-%m-%d %H:%M:%S")
    part["transaction_id"] = "S2" + part.transaction_id
    part.to_csv(os.path.join(s2, "transactions.csv"), index=False)
    tx[ts <= cut].to_csv(os.path.join(s1, "transactions.csv"), index=False)
    print(f"fake stage2: {len(part)} tx, {part.timestamp.min()} .. {part.timestamp.max()} -> {s2}")
    return dst


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=None)
    ap.add_argument("--dst", default="fake")
    a = ap.parse_args()
    main(a.src, a.dst)
