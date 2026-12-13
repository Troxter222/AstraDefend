"""Детектор аномалий (IsolationForest) как +1 балл к score ядра — ТОЛЬКО если это безопасно.

Условия применения (проверяются на тех же данных):
  1) доля is_fraud после добавки ≤ 1.5%;
  2) тест жалоб проходит: у каждого клиента из complaints.csv в окне [дата−4 дня; дата+1 день] есть is_fraud=1.
     Для stage≥2 (жалоб нет) требуется, чтобы проверка на stage1 прошла (anomaly_stage1.json, apply=true).
Если условие не выполнено — выходы ядра не трогаются.

    python anomaly_gate.py --stage 1 --team alpha [--root .] [--apply]
Без --apply — только отчёт. С --apply выходы ядра сохраняются как *_core_backup.csv и обновляются.
"""
import argparse
import json
import os
import shutil

import numpy as np
import pandas as pd

import core_adapter as A

MAX_RATE = 0.015
TOP_Q = 0.995       # +1 балл получают 0.5% самых аномальных операций
MIN_RATIO = 3       # и только если сумма ≥3× нормы клиента (аномально, но мелко — не трогаем)


def anomaly_mask(s, seed=0):
    from sklearn.ensemble import IsolationForest
    X = np.column_stack([np.log1p(s.ratio.clip(0, 1e4)), s.new_cp.astype(float), s.night.astype(float), np.log1p(s.geo_km),
                         s.rcp_mule.clip(0, 2), s.snd_mule.clip(0, 2), s.sess_n.clip(0, 20), s.new6h.clip(0, 10), s.rcp_fast_fwd.clip(0, 1.5)])
    idx = np.random.default_rng(seed).choice(len(X), min(len(X), 100_000), replace=False)
    raw = -IsolationForest(n_estimators=150, random_state=seed, n_jobs=-1).fit(X[idx]).score_samples(X)
    return (raw >= np.quantile(raw, TOP_Q)) & (s.ratio.to_numpy() >= MIN_RATIO), raw


def complaints_ok(s, flags, root, stage):
    s = s.assign(is_fraud=flags)
    w = [x for x in A.complaint_windows(s, root, stage) if x["window_tx"]]
    caught = sum(1 for x in w if x["flagged_tx"])
    return w, caught


def main(stage=1, team="alpha", root=None, apply=False):
    root = A.find_root(root)
    s = A.load_scored(root, stage)
    if s.reasons.str.contains(r"\banomaly\b").any():
        print("[anomaly] уже применено к этим выходам — пропуск (перезапустите ядро)")
        return None
    mask, raw = anomaly_mask(s)
    new_score = s.score + mask.astype(float)
    new_risk = np.select([new_score >= 3, new_score >= 1.5], ["Подозрительный", "Простой"], "Лёгкий")
    new_fraud = (new_risk == "Подозрительный").astype(int)
    rate0, rate1 = s.is_fraud.mean(), new_fraud.mean()
    w0, c0 = complaints_ok(s, s.is_fraud.to_numpy(), root, stage)
    w1, c1 = complaints_ok(s, new_fraud, root, stage)
    if w1:
        comp_pass = c1 == len(w1)
    else:  # этап без жалоб — опираемся на решение по stage1
        p1 = os.path.join(root, "anomaly_stage1.json")
        comp_pass = os.path.exists(p1) and json.load(open(p1, encoding="utf-8")).get("ok", False)
    ok = bool(rate1 <= MAX_RATE and comp_pass)
    rep = dict(stage=stage, ok=ok, applied=False, anomaly_hits=int(mask.sum()), added_flags=int(new_fraud.sum() - s.is_fraud.sum()),
               rate_core=round(float(rate0), 5), rate_with_anomaly=round(float(rate1), 5),
               complaints_core=f"{c0}/{len(w0)}", complaints_with_anomaly=f"{c1}/{len(w1)}", complaints_pass=bool(comp_pass))
    if ok and apply:
        scored_p = os.path.join(root, f"scored_stage{stage}.csv")
        team_p = os.path.join(root, f"team_{team}_stage{stage}.csv")
        for p in (scored_p, team_p):
            shutil.copy(p, p.replace(".csv", "_core_backup.csv"))
        core = pd.read_csv(scored_p, dtype=str)
        m = pd.Series(mask, index=s.index).groupby(s.transaction_id).first().reindex(core.transaction_id).to_numpy()
        core["score"] = (core.score.astype(float) + m.astype(float)).round(2)
        core["reasons"] = np.where(m, core.reasons.fillna("").where(core.reasons.fillna("") == "", core.reasons + ";") + "anomaly", core.reasons.fillna(""))
        core["risk"] = np.select([core.score >= 3, core.score >= 1.5], ["Подозрительный", "Простой"], "Лёгкий")
        core["is_fraud"] = (core.risk == "Подозрительный").astype(int)
        core.to_csv(scored_p, index=False)
        sub = pd.read_csv(team_p, dtype={"transaction_id": str})
        sub["is_fraud"] = sub.transaction_id.map(dict(zip(core.transaction_id, core.is_fraud))).fillna(sub.is_fraud).astype(int)
        sub.to_csv(team_p, index=False)
        rep["applied"] = True
    with open(os.path.join(root, f"anomaly_stage{stage}.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    verdict = "ПРИМЕНЕНО" if rep["applied"] else ("можно применить (--apply)" if ok else "НЕ применяется — ядро без изменений")
    print(f"[anomaly stage {stage}] +{rep['added_flags']} флагов, доля {rate0:.2%} -> {rate1:.2%}, жалобы {rep['complaints_with_anomaly']} -> {verdict}")
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--team", default="alpha")
    ap.add_argument("--root", default=None)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    main(a.stage, a.team, a.root, a.apply)
