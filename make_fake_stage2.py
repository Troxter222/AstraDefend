"""Фейковый stage2 для проверки «код работает на новых данных без правок».

Берёт последние 3 недели stage1, сдвигает даты на +21 день и меняет ID операций.
Клиенты и мерчанты те же — так проверяется, что история stage1 подтягивается.

    python make_fake_stage2.py [--src data] [--dst data_fake]
    python antifraud.py --stage 2 --root data_fake --out out_fake
"""
import argparse
import os
import shutil

import pandas as pd

import antifraud as af


def main(src=None, dst="data_fake", days=21):
    src = af.resolve_root(src)
    s1, s2 = os.path.join(dst, "stage1"), os.path.join(dst, "stage2")
    os.makedirs(s1, exist_ok=True)
    os.makedirs(s2, exist_ok=True)
    for f in os.listdir(os.path.join(src, "stage1")):
        shutil.copy(os.path.join(src, "stage1", f), s1)
    tx = pd.read_csv(os.path.join(src, "stage1", "transactions.csv"), dtype=str)
    ts = pd.to_datetime(tx.timestamp)
    cut = ts.max() - pd.Timedelta(days=days)
    part = tx[ts > cut].copy()
    part["timestamp"] = (pd.to_datetime(part.timestamp) + pd.Timedelta(days=days)).dt.strftime("%Y-%m-%d %H:%M:%S")
    idmap = {o: f"S2{o}" for o in part.transaction_id}
    part["transaction_id"] = part.transaction_id.map(idmap)
    part.to_csv(os.path.join(s2, "transactions.csv"), index=False)
    # история = stage1 ДО среза, иначе те же операции оказались бы и в истории, и в stage2
    # (новые контрагенты перестали бы быть новыми — нереалистично)
    tx[ts <= cut].to_csv(os.path.join(s1, "transactions.csv"), index=False)
    # справочники в stage2 тоже кладём (как это сделают организаторы); без complaints
    for f in ("clients.csv", "merchants.csv"):
        shutil.copy(os.path.join(src, "stage1", f), s2)
    tp = os.path.join(src, "_truth.csv")
    if os.path.exists(tp):  # только для демо-данных: истинная разметка для F2
        tr = pd.read_csv(tp, dtype=str)
        tr2 = tr[tr.transaction_id.isin(idmap)].copy()
        tr2["transaction_id"] = tr2.transaction_id.map(idmap)
        pd.concat([tr, tr2]).to_csv(os.path.join(dst, "_truth.csv"), index=False)
    print(f"fake stage2: {len(part)} tx, {part.timestamp.min()} .. {part.timestamp.max()} -> {s2}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=None)
    ap.add_argument("--dst", default="data_fake")
    a = ap.parse_args()
    main(a.src, a.dst)
