"""Адаптер: превращает выходы ядра (antifraud_core.py) в то, что нужно интерфейсу, LLM и детективу.
Ничего не пересчитывает в ядре и не меняет is_fraud — только переименовывает колонки и добавляет
описательные признаки (для экрана и промпта LLM).

Вход (в корне данных root):
  scored_stageN.csv: timestamp, transaction_id, client_id, amount, status, type, merchant_id, recipient_id, mcat, ratio,
                     c_med, new_cp, night, geo_km, rcp_mule, snd_mule, m_scam, m_cashout, score, reasons, explain, risk, is_fraud
  mules_stageN.csv, merchants_profile_stageN.csv, data/stageN/merchants.csv, complaints.csv
"""
import os

import numpy as np
import pandas as pd

import antifraud_core as core

# баллы правил ядра (из antifraud_core.score) — только для показа в интерфейсе
POINTS = {"to_mule": 3, "mule_out": 3, "cashout": 2, "scam_shop": 3, "card_test": 3, "fail_split": 3, "night_big": 2,
          "takeover": 2, "structuring": 3, "mimicry": 3, "same_attack": 3, "new_cat_big": 3, "anomaly": 1}
RULES = {k: (POINTS.get(k, 1), v) for k, v in core.REASONS.items()}
RULES["anomaly"] = (1, "поведение сильно отличается от обычного для клиента (детектор аномалий IsolationForest)")
LEVELS = ["Лёгкий", "Простой", "Подозрительный"]


def find_root(root=None):
    if root:
        return root
    if os.path.exists(os.path.join("data", "stage1", "transactions.csv")) or os.path.exists("scored_stage1.csv"):
        return "."
    return "demo"


def stages(root):
    import glob
    import re
    return sorted(int(re.findall(r"(\d+)", os.path.basename(p))[-1]) for p in glob.glob(os.path.join(root, "scored_stage*.csv")))


def _merchants(root, stage):
    for s in range(stage, 0, -1):
        p = os.path.join(root, "data", f"stage{s}", "merchants.csv")
        if os.path.exists(p):
            return pd.read_csv(p, dtype={"merchant_id": str})
    return pd.DataFrame(columns=["merchant_id", "latitude", "longitude"])


def _window_count(keys, t, w, v):
    """Сумма v по окну [t-w, t] среди строк с тем же ключом."""
    order = np.lexsort((t, keys))
    comp = keys[order].astype(np.int64) * np.int64(10 ** 11) + (t[order] - t.min())
    lo = np.searchsorted(comp, comp - w, "left")
    hi = np.searchsorted(comp, comp, "right")
    cs = np.concatenate([[0.0], np.cumsum(np.asarray(v, float)[order])])
    res = np.empty(len(keys))
    res[order] = cs[hi] - cs[lo]
    return res


def _bool(x):
    return x.astype(str).str.lower().isin(["true", "1"])


def load_scored(root, stage):
    """scored ядра + производные колонки для UI/LLM (cli_med, category, latitude, sess_n, new6h, rcp_fast_fwd, ...)."""
    s = pd.read_csv(os.path.join(root, f"scored_stage{stage}.csv"),
                    dtype={"transaction_id": str, "client_id": str, "merchant_id": str, "recipient_id": str, "reasons": str, "explain": str})
    s["reasons"] = s["reasons"].fillna("").astype(str).str.replace(";", ",", regex=False)
    s["explain"] = s["explain"].fillna("")
    s.loc[s.explain.eq(""), "explain"] = "Обычная операция в рамках привычного поведения клиента."
    s["new_cp"], s["night"] = _bool(s["new_cp"]), _bool(s["night"])
    s["cli_med"], s["category"] = s["c_med"], s["mcat"].fillna("—")
    m = _merchants(root, stage)
    s = s.merge(m[["merchant_id", "latitude", "longitude"]], on="merchant_id", how="left")
    s["stage"] = stage
    ts = pd.to_datetime(s["timestamp"])
    t = ((ts - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).astype(np.int64).to_numpy()
    cc = pd.factorize(s["client_id"])[0]
    s["sess_n"] = _window_count(cc, t, 3600, np.ones(len(s)))
    s["new6h"] = _window_count(cc, t, 6 * 3600, (s["type"].eq("p2p") & s["new_cp"]).to_numpy())
    mu = load_mules_raw(root, stage)
    s["rcp_fast_fwd"] = s["recipient_id"].map(mu.set_index("account")["fast_fwd"]) if len(mu) else 0.0
    s["rcp_fast_fwd"] = s["rcp_fast_fwd"].fillna(0.0)
    s["geo_km"] = s["geo_km"].fillna(0.0)
    if "anom" not in s:
        s["anom"] = 0.0
    return s


def load_mules_raw(root, stage):
    p = os.path.join(root, f"mules_stage{stage}.csv")
    if not os.path.exists(p):
        return pd.DataFrame(columns=["account", "mule", "fast_fwd"])
    m = pd.read_csv(p, dtype={"r": str})
    return m.rename(columns={m.columns[0]: "account"})


def load_mules(root, stage):
    """Только дропы (mule>0) в формате UI: account, level, in_amt, fwd_amt, fwd_ratio, n_senders."""
    m = load_mules_raw(root, stage)
    m = m[m.get("mule", 0) > 0].copy()
    return pd.DataFrame({"account": m["account"], "level": m["mule"].astype(int), "in_amt": m["in_amt"].astype(float),
                         "fwd_amt": m["fwd_amt"].astype(float), "fwd_ratio": m["fast_fwd"].astype(float).clip(upper=1.0),
                         "n_senders": m["in_s"].astype(int), "big_senders": m["in_s"].astype(int)}).reset_index(drop=True)


def load_merchants(root, stage):
    p = os.path.join(root, f"merchants_profile_stage{stage}.csv")
    if not os.path.exists(p):
        return pd.DataFrame(columns=["merchant_id", "scam_shop", "cashout"])
    m = pd.read_csv(p, dtype={"merchant_id": str})
    m = m.rename(columns={m.columns[0]: "merchant_id"})
    m["scam_shop"], m["cashout"] = m["scam"].eq(1), m["cashout"].eq(1)
    return m


def complaints_path(root, stage=1):
    for p in (os.path.join(root, "data", f"stage{stage}", "complaints.csv"), os.path.join(root, "data", "stage1", "complaints.csv"),
              os.path.join(root, "complaints.csv"), "complaints.csv"):
        if os.path.exists(p):
            return p
    return None


def complaint_windows(scored, root, stage=1, before_days=4, after_days=1):
    """Для каждой жалобы: операции клиента в окне [дата−4 дня; дата+1 день] и сколько из них is_fraud=1."""
    p = complaints_path(root, stage)
    if not p:
        return []
    c = pd.read_csv(p, dtype=str).fillna("")
    ts = pd.to_datetime(scored["timestamp"])
    out = []
    for _, k in c.iterrows():
        d = pd.to_datetime(k.get("complaint_date"), errors="coerce")
        if pd.isna(d):
            continue
        w = scored[(scored.client_id == k["client_id"]) & (ts >= d - pd.Timedelta(days=before_days)) & (ts <= d + pd.Timedelta(days=after_days))]
        out.append(dict(complaint_id=k.get("complaint_id", ""), client_id=k["client_id"], complaint_date=str(d.date()), text=k.get("text", ""),
                        window_tx=w.transaction_id.tolist(), flagged_tx=w[w.is_fraud == 1].transaction_id.tolist(),
                        reasons=sorted({r for x in w[w.is_fraud == 1].reasons for r in x.split(",") if r})))
    return out
