"""AstraDefend — ядро антифрод-детектора (поведенческие правила + граф дропов + детектор аномалий).

    python antifraud.py --stage 1 --team alpha [--root data] [--off rule1,rule2] [--out .]

Выход (в --out):
    team_<team>_stage<N>.csv      transaction_id,is_fraud     — сабмит
    scored_stage<N>.csv           все признаки, score, reasons, explain, risk
    mules_stage<N>.csv            транзитные счета (дропы) 1-го и 2-го уровня
    merchants_profile_stage<N>.csv профиль мерчантов (скам-магазины, обнал)

Для stage N подтягивается история всех предыдущих stage (stage1..N-1) — признаки клиента
(норма суммы, известные контрагенты, «дом») считаются по всей истории, а в сабмит идут
только операции stage N. Ручных списков ID нет — только поведение.
"""
import argparse
import os
import re
import sys
import time

import numpy as np
import pandas as pd

LEVELS = ["Лёгкий", "Простой", "Подозрительный"]
HARD = 3.0      # порог «Подозрительный»
SOFT = 1.0      # порог «Простой» (уточнить у клиента); на is_fraud не влияет

RULES = {
    "to_mule":     (3.0, "перевод на транзитный счёт (дроп): он получает крупные суммы от ≥3 разных людей и почти всё пересылает дальше за 3 часа"),
    "mule_out":    (3.0, "транзитный счёт пересылает только что полученные деньги дальше по цепочке"),
    "cashout":     (3.0, "дроп обналичивает деньги у мерчанта, через которого идёт обнал"),
    "scam_shop":   (3.0, "новый онлайн-магазин-однодневка: живёт ≤7 дней, каждый покупатель платит один раз, крупные чеки"),
    "card_test":   (3.0, "проверка карты: несколько мелких списаний в одном магазине, затем крупное"),
    "fail_split":  (3.0, "отказ на огромную сумму, затем та же сумма дробится на части тому же получателю"),
    "structuring": (3.0, "дробление: ≥15 млн сум частями одному получателю за сутки"),
    "mimicry":     (3.0, "день с ≥4 новыми контрагентами и крупной покупкой далеко от «дома» клиента"),
    "takeover":    (2.5, "всплеск переводов новым получателям за несколько часов — похоже на захват аккаунта"),
    "night_big":   (2.0, "ночная операция, сумма намного выше нормы клиента, новый контрагент"),
    "new_cat_big": (1.5, "крупная оплата в категории, которой клиент раньше не пользовался"),
    "mimicry_day": (3.0, "одна из серии операций у новых контрагентов в день, когда была крупная покупка далеко от «дома»"),
    "same_attack": (1.5, "операция рядом по времени (±6 ч) с явно мошеннической операцией того же клиента"),
    "anomaly":     (1.0, "поведение сильно отличается от обычного (детектор аномалий)"),
}
HARD_RULES = [r for r, (p, _) in RULES.items() if p >= HARD]


# ---------------------------------------------------------------- загрузка
def resolve_root(root):
    if root:
        return root
    if os.path.exists(os.path.join("data", "stage1", "transactions.csv")):
        return "data"
    if os.path.exists(os.path.join("data_demo", "stage1", "transactions.csv")):
        print("! data/stage1 не найден — использую ДЕМО-данные data_demo/ (python gen_demo_data.py)", file=sys.stderr)
        return "data_demo"
    raise SystemExit("Нет данных: положите CSV в data/stage1/ или запустите python gen_demo_data.py")


def _read(path, **kw):
    return pd.read_csv(path, **kw) if os.path.exists(path) else None


def load(root, stage):
    tx, cl, me = [], [], []
    for s in range(1, stage + 1):
        d = os.path.join(root, f"stage{s}")
        t = _read(os.path.join(d, "transactions.csv"), dtype={"transaction_id": str, "client_id": str, "merchant_id": str, "recipient_id": str})
        if t is None:
            if s == stage:
                raise SystemExit(f"Нет {d}/transactions.csv")
            continue
        t["stage"] = s
        tx.append(t)
        for name, acc in (("clients.csv", cl), ("merchants.csv", me)):
            x = _read(os.path.join(d, name), dtype=str)
            if x is not None:
                acc.append(x)
    df = pd.concat(tx, ignore_index=True).drop_duplicates("transaction_id", keep="last")
    clients = pd.concat(cl).drop_duplicates("client_id", keep="last") if cl else pd.DataFrame(columns=["client_id", "registration_date"])
    merchants = pd.concat(me).drop_duplicates("merchant_id", keep="last") if me else pd.DataFrame(
        columns=["merchant_id", "registration_date", "merchant_category", "latitude", "longitude"])
    return df, clients, merchants


def complaint_tx_ids(root, stage, tx_ids):
    """ID операций из жалоб: ищем любые токены из complaints.csv, совпадающие с ID операций (формат файла не важен)."""
    path = os.path.join(root, f"stage{stage}", "complaints.csv")
    if not os.path.exists(path):
        return []
    c = pd.read_csv(path, dtype=str).fillna("")
    toks = set(re.findall(r"[A-Za-z0-9_\-]+", " ".join(c.astype(str).values.ravel())))
    return sorted(toks & set(tx_ids))


# ---------------------------------------------------------------- утилиты
def window_sum(keys, ts, window_s, values=None, forward=False):
    """Сумма values по окну [t-w, t] (или [t, t+w]) среди строк с тем же ключом. Векторно, O(n log n)."""
    keys = np.asarray(keys, dtype=np.int64)
    ts = np.asarray(ts, dtype=np.int64)
    v = np.ones(len(keys)) if values is None else np.asarray(values, dtype=float)
    order = np.lexsort((ts, keys))
    comp = keys[order] * np.int64(10 ** 10) + (ts[order] - ts.min())
    if forward:
        lo, hi = np.searchsorted(comp, comp, "left"), np.searchsorted(comp, comp + window_s, "right")
    else:
        lo, hi = np.searchsorted(comp, comp - window_s, "left"), np.searchsorted(comp, comp, "right")
    cs = np.concatenate([[0.0], np.cumsum(v[order])])
    res = np.empty(len(keys))
    res[order] = cs[hi] - cs[lo]
    return res


def forward_max(qkey, qt, okey, ot, oval, window_s):
    """Для каждого запроса (qkey, qt) — максимум oval среди строк с тем же ключом и временем в (qt, qt+w]."""
    cat = pd.Index(pd.unique(np.concatenate([np.asarray(qkey, object), np.asarray(okey, object)])))
    qk, ok_ = cat.get_indexer(np.asarray(qkey, object)).astype(np.int64), cat.get_indexer(np.asarray(okey, object)).astype(np.int64)
    t0 = min(np.min(qt), np.min(ot)) if len(ot) and len(qt) else 0
    oc = ok_ * np.int64(10 ** 10) + (np.asarray(ot, np.int64) - t0)
    order = np.argsort(oc, kind="stable")
    oc, ov = oc[order], np.asarray(oval, float)[order]
    qc = qk * np.int64(10 ** 10) + (np.asarray(qt, np.int64) - t0)
    lo, hi = np.searchsorted(oc, qc, "right"), np.searchsorted(oc, qc + window_s, "right")
    res = np.zeros(len(qc))
    ne = hi > lo
    if ne.any():
        arr = np.append(ov, 0.0)
        idx = np.empty(2 * ne.sum(), dtype=np.int64)
        idx[0::2], idx[1::2] = lo[ne], hi[ne]
        res[ne] = np.maximum.reduceat(arr, idx)[0::2]
    return res


def codes(*cols):
    return pd.MultiIndex.from_arrays(list(cols)).factorize()[0] if len(cols) > 1 else pd.factorize(cols[0])[0]


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


H = 3600


# ---------------------------------------------------------------- признаки
def features(df, merchants):
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)
    df["status"] = df["status"].astype(str).str.lower().str.strip()
    df["type"] = df["type"].astype(str).str.lower().str.strip()
    for c in ("merchant_id", "recipient_id"):
        df[c] = df[c].where(df[c].notna() & (df[c].astype(str).str.len() > 0) & (df[c].astype(str) != "nan"), None)
    df = df.sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)

    m = merchants.copy()
    m["latitude"] = pd.to_numeric(m.get("latitude"), errors="coerce")
    m["longitude"] = pd.to_numeric(m.get("longitude"), errors="coerce")
    m["m_reg"] = pd.to_datetime(m.get("registration_date"), errors="coerce")
    df = df.merge(m[["merchant_id", "merchant_category", "latitude", "longitude", "m_reg"]], on="merchant_id", how="left")
    df["category"] = df["merchant_category"].fillna("—")
    df["is_pay"] = df["type"].eq("payment")
    df["is_p2p"] = df["type"].eq("p2p")
    df["ok"] = df["status"].eq("success")
    df["online"] = df["is_pay"] & df["latitude"].isna()
    df["cp"] = np.where(df["is_pay"], "M:" + df["merchant_id"].fillna("?"), "C:" + df["recipient_id"].fillna("?"))
    # секунды от эпохи — не через astype(int64): в pandas 3 единица datetime может быть us, а не ns
    df["t"] = ((df["timestamp"] - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).astype(np.int64)

    # норма клиента = медиана успешных операций по всей доступной истории (робастна к единичным выбросам)
    gmed = df.loc[df.ok, "amount"].median()
    df["cli_med"] = df.client_id.map(df[df.ok].groupby("client_id")["amount"].median()).fillna(gmed).clip(lower=1000)
    df["ratio"] = df["amount"] / df["cli_med"]

    # «новый контрагент» осмыслен только когда о клиенте уже что-то известно:
    # прогрев — относительный (доля длины окна данных) или по числу прошлых операций
    first_seen = df.groupby("client_id")["t"].transform("min")
    span = df["t"].max() - df["t"].min()
    warm = min(3 * 86400, 0.08 * span)
    df["n_prior"] = df.groupby("client_id").cumcount()
    known = ((df["t"] - first_seen) > warm) | (df["n_prior"] >= 10)
    df["first_cp"] = ~df.duplicated(["client_id", "cp"])          # впервые за всю историю (без прогрева)
    df["new_cp"] = df["first_cp"] & known
    df["new_cat"] = df.is_pay & (~df.duplicated(["client_id", "category"])) & known
    df["hour"] = df["timestamp"].dt.hour
    df["night"] = df["hour"] < 6

    cc = codes(df.client_id)
    df["sess_n"] = window_sum(cc, df.t, H)
    df["new_p2p"] = df.is_p2p & df.new_cp
    df["new6h"] = window_sum(cc, df.t, 6 * H, df.new_p2p)

    # «дом» клиента = медиана координат офлайн-покупок
    off = df[df.ok & df.is_pay & df.latitude.notna()]
    home = off.groupby("client_id")[["latitude", "longitude"]].median()
    hl = df.client_id.map(home["latitude"]); hn = df.client_id.map(home["longitude"])
    df["geo_km"] = haversine(hl, hn, df.latitude, df.longitude).fillna(0.0)

    # быстрая пересылка: доля входящих p2p, ушедших дальше в течение 3 ч
    inc = df[df.ok & df.is_p2p][["t", "recipient_id", "amount"]].rename(columns={"recipient_id": "acct"})
    out = df[df.ok][["t", "client_id", "amount", "transaction_id"]].rename(columns={"client_id": "acct"})
    accts = set(inc.acct)
    out = out[out.acct.isin(accts)].sort_values("t")
    j = pd.merge_asof(out, inc[["t", "acct", "amount"]].rename(columns={"t": "in_t", "amount": "in_a"}).sort_values("in_t"),
                      left_on="t", right_on="in_t", by="acct", direction="backward", tolerance=3 * H)
    # пересылка = исходящая операция на ≥50% только что пришедшей суммы (а не кофе после зарплаты)
    j["after_in"] = j.in_t.notna() & (j.amount >= 0.7 * j.in_a)
    # доля ВХОДЯЩИХ сумм, переславшихся дальше: для каждого входящего — макс. исходящая операция за 3 ч после
    inc = inc.copy()
    inc["fwd_max"] = forward_max(inc.acct, inc.t, out.acct, out.t, out.amount, 3 * H)
    inc["fwd"] = inc.fwd_max >= 0.7 * inc.amount
    fwd = inc[inc.fwd].groupby("acct")["amount"].sum()
    in_amt = inc.groupby("acct")["amount"].sum()
    acc = pd.DataFrame({"in_amt": in_amt}).join(fwd.rename("fwd_amt")).fillna(0.0)
    acc["fwd_ratio"] = (acc.fwd_amt / acc.in_amt).clip(upper=1.0)
    df["after_in"] = df.transaction_id.isin(set(j.loc[j.after_in, "transaction_id"]))
    df["rcp_fast_fwd"] = df.recipient_id.map(acc["fwd_ratio"]).where(df.is_p2p, 0.0).fillna(0.0)
    return df, acc


# ---------------------------------------------------------------- граф дропов
def mule_graph(df, acc):
    p2p_in = df[df.is_p2p & df.ok]
    # «крупный отправитель»: сумма ≥5× его нормы И он переводит этому получателю впервые (жертва, а не друг)
    big = p2p_in[(p2p_in.ratio >= 5) & p2p_in.first_cp]
    acc = acc.copy()
    acc["big_senders"] = big.groupby("recipient_id")["client_id"].nunique().reindex(acc.index).fillna(0)
    acc["n_senders"] = p2p_in.groupby("recipient_id")["client_id"].nunique().reindex(acc.index).fillna(0)
    mules1 = set(acc[(acc.big_senders >= 3) & (acc.fwd_ratio >= 0.7)].index)

    from_m = p2p_in[p2p_in.client_id.isin(mules1)].groupby("recipient_id")["amount"].sum()
    acc["from_mules"] = from_m.reindex(acc.index).fillna(0)
    mules2 = set(acc[(acc.from_mules >= 0.5 * acc.in_amt) & (acc.fwd_ratio >= 0.7) & (acc.from_mules > 0)].index) - mules1
    mules = mules1 | mules2

    pays = df[df.is_pay & df.ok]
    mp = pays[pays.client_id.isin(mules)].groupby("merchant_id").agg(m_amt=("amount", "sum"), m_n=("amount", "size"), m_mules=("client_id", "nunique"))
    tot = pays.groupby("merchant_id")["amount"].sum()
    mp["share"] = mp.m_amt / tot.reindex(mp.index)
    cash_m = set(mp[(mp.share >= 0.3) & (mp.m_n >= 2)].index)

    rows = [dict(account=a, level=1 if a in mules1 else 2, **acc.loc[a, ["in_amt", "fwd_amt", "fwd_ratio", "big_senders", "n_senders", "from_mules"]].to_dict())
            for a in sorted(mules)]
    return mules1, mules2, cash_m, pd.DataFrame(rows, columns=["account", "level", "in_amt", "fwd_amt", "fwd_ratio", "big_senders", "n_senders", "from_mules"])


def merchant_profile(df, cash_m):
    pays = df[df.is_pay & df.ok]
    g = pays.groupby("merchant_id")
    p = pd.DataFrame({
        "category": g["category"].first(), "online": g["online"].first(),
        "n_tx": g.size(), "n_clients": g["client_id"].nunique(), "median_amt": g["amount"].median(),
        "first_t": g["t"].min(), "last_t": g["t"].max(), "reg": g["m_reg"].first(),
        "max_per_client": pays.groupby(["merchant_id", "client_id"]).size().groupby("merchant_id").max(),
    })
    p["life_days"] = (p.last_t - p.first_t) / 86400
    first_dt = pd.to_datetime(p.first_t, unit="s")
    p["reg_gap_days"] = (first_dt - p.reg).dt.days
    p["scam_shop"] = (p.online & (p.life_days <= 7) & (p.n_clients >= 10) & (p.max_per_client <= 1)
                      & (p.median_amt >= 100_000) & (p.reg_gap_days.fillna(0) <= 30))
    p["cashout"] = p.index.isin(cash_m)
    return p


# ---------------------------------------------------------------- аномалии
ANOM_COLS = ["lratio", "new_cp", "night", "sess_n", "geo_km", "rcp_fast_fwd", "new6h"]


def anomaly_points(df, seed=0):
    from sklearn.ensemble import IsolationForest
    X = pd.DataFrame({"lratio": np.log1p(df.ratio.clip(0, 1e4)), "new_cp": df.new_cp.astype(float), "night": df.night.astype(float),
                      "sess_n": df.sess_n.clip(0, 20), "geo_km": np.log1p(df.geo_km), "rcp_fast_fwd": df.rcp_fast_fwd.clip(0, 1.5),
                      "new6h": df.new6h.clip(0, 10)}).to_numpy()
    n = len(X)
    fit_idx = np.random.default_rng(seed).choice(n, min(n, 100_000), replace=False)
    iso = IsolationForest(n_estimators=150, random_state=seed, n_jobs=-1).fit(X[fit_idx])
    s = -iso.score_samples(X)
    q1, q02 = np.quantile(s, 0.99), np.quantile(s, 0.998)
    pts = np.where(s >= q02, 1.5, np.where(s >= q1, 1.0, 0.0))
    # робастная защита от «необычного, но безобидного»: аномалия засчитывается только при крупной сумме
    pts = np.where(df.ratio >= 3, pts, 0.0)
    return pts, s


# ---------------------------------------------------------------- правила
def score(df, acc, off=()):
    off = set(off)
    mules1, mules2, cash_m, mules_df = mule_graph(df, acc)
    mules = mules1 | mules2
    prof = merchant_profile(df, cash_m)
    hit = {}

    hit["to_mule"] = df.is_p2p & df.recipient_id.isin(mules1) & (df.ratio >= 3) & ~df.client_id.isin(mules)
    hit["mule_out"] = df.client_id.isin(mules) & df.after_in
    hit["cashout"] = df.is_pay & df.client_id.isin(mules) & df.merchant_id.isin(cash_m)
    hit["scam_shop"] = df.is_pay & df.merchant_id.isin(set(prof.index[prof.scam_shop]))

    # card_test: ≥3 мелких списания у одного мерчанта, затем крупное (в пределах 2 ч)
    kcm = codes(df.client_id, df.cp)
    small = df.is_pay & (df.amount <= np.maximum(10_000, 0.2 * df.cli_med))
    n_small = window_sum(kcm, df.t, 2 * H, small)
    large = df.is_pay & df.ok & (df.ratio >= 5) & (df.amount >= 500_000)
    card_large = large & (n_small >= 3)
    card_small = small & (window_sum(kcm, df.t, 2 * H, card_large, forward=True) >= 1)
    hit["card_test"] = card_large | card_small

    # fail_split: отказ на огромную сумму, затем ≥2 успешные части тому же получателю за 3 ч
    big_fail = (df.status != "success") & (df.ratio >= 10) & (df.amount >= 3_000_000)
    succ_amt = window_sum(kcm, df.t, 3 * H, df.amount * df.ok, forward=True)
    succ_n = window_sum(kcm, df.t, 3 * H, df.ok, forward=True)
    fs_fail = big_fail & (succ_n >= 2) & (succ_amt >= 0.3 * df.amount)
    hit["fail_split"] = fs_fail | (df.ok & (window_sum(kcm, df.t, 3 * H, fs_fail) >= 1))

    # structuring: ≥15 млн частями одному получателю за 24 ч
    p2p_ok = df.is_p2p & df.ok
    s24 = window_sum(kcm, df.t, 24 * H, df.amount * p2p_ok)
    n24 = window_sum(kcm, df.t, 24 * H, p2p_ok)
    st_end = p2p_ok & (n24 >= 3) & (s24 >= 15_000_000) & (df.amount <= 0.5 * s24)
    hit["structuring"] = st_end | (p2p_ok & (window_sum(kcm, df.t, 24 * H, st_end, forward=True) >= 1))

    hit["takeover"] = df.new_p2p & (df.new6h >= 3) & (df.ratio >= 8)
    hit["night_big"] = df.night & (df.ratio >= 10) & df.new_cp
    hit["new_cat_big"] = df.new_cat & (df.n_prior >= 10) & (df.ratio >= 8)

    # mimicry: день с ≥4 новыми контрагентами + крупная покупка >150 км от дома
    # (здесь «новый» = впервые за всю историю, без прогрева, но клиент должен быть активен до этого дня)
    day = codes(df.client_id, df.timestamp.dt.floor("D"))
    first_cp = ~df.duplicated(["client_id", "cp"])
    gd = pd.DataFrame({"d": day, "f": first_cp.astype(int), "p": df.n_prior})
    new_day = gd.groupby("d")["f"].transform("sum").to_numpy()
    prior_day = gd.groupby("d")["p"].transform("min").to_numpy()
    far = df.is_pay & (df.geo_km > 150) & (df.ratio >= 3)
    far_day = pd.Series(far.astype(int)).groupby(day).transform("max").to_numpy() > 0
    mim_day = (new_day >= 4) & (prior_day >= 2)
    hit["mimicry"] = far & mim_day
    hit["mimicry_day"] = first_cp & mim_day & far_day & ~hit["mimicry"]

    for r in off:
        if r in hit:
            hit[r] = pd.Series(False, index=df.index)
    base = sum(RULES[r][0] * hit[r].astype(float) for r in hit)

    # same_attack: ±6 ч от «жёсткой» операции того же клиента
    cc = codes(df.client_id)
    hard = ((base >= HARD) & ~hit["scam_shop"]).astype(float)   # покупка в скам-магазине — не захват клиента
    near = window_sum(cc, df.t, 6 * H, hard) + window_sum(cc, df.t, 6 * H, hard, forward=True) - 2 * hard
    hit["same_attack"] = ((near >= 1) & (base < HARD) & ((df.new_cp & (df.ratio >= 2)) | (df.ratio >= 5))
                          & ("same_attack" not in off))

    if "anomaly" not in off:
        a_pts, a_raw = anomaly_points(df)
    else:
        a_pts, a_raw = np.zeros(len(df)), np.zeros(len(df))
    df["anom"] = a_raw
    hit["anomaly"] = pd.Series(a_pts > 0, index=df.index)

    sc = base + RULES["same_attack"][0] * hit["same_attack"].astype(float) + a_pts
    df["score"] = np.round(np.minimum(sc, 10.0), 2)
    df["risk"] = np.select([df.score >= HARD, df.score >= SOFT], [LEVELS[2], LEVELS[1]], LEVELS[0])
    df["is_fraud"] = (df.risk == LEVELS[2]).astype(int)

    names = list(hit)
    H_ = np.column_stack([np.asarray(hit[r], bool) for r in names])
    df["reasons"] = [",".join(n for n, b in zip(names, row) if b) for row in H_]
    df["explain"] = [explain_row(r) for r in df[["reasons", "amount", "ratio", "cli_med", "geo_km", "new6h", "category"]].itertuples(index=False)]
    rule_counts = {r: int(np.asarray(hit[r]).sum()) for r in names}
    return df, mules_df, prof, rule_counts


def fmt(x):
    return f"{x:,.0f}".replace(",", " ")


def explain_row(r):
    if not r.reasons:
        return "Обычная операция в рамках привычного поведения клиента."
    parts = [RULES[x][1] for x in r.reasons.split(",")]
    tail = f" Сумма {fmt(r.amount)} сум — в {r.ratio:.1f}× выше нормы клиента ({fmt(r.cli_med)})."
    if r.geo_km > 150:
        tail += f" Место — {r.geo_km:.0f} км от «дома»."
    s = "; ".join(parts)
    return s[0].upper() + s[1:] + "." + tail


# ---------------------------------------------------------------- запуск
def run(stage=1, team="alpha", root=None, off=(), out=".", verbose=True):
    t0 = time.time()
    root = resolve_root(root)
    os.makedirs(out, exist_ok=True)
    raw, clients, merchants = load(root, stage)
    df, acc = features(raw, merchants)
    df, mules_df, prof, rule_counts = score(df, acc, off)
    cur = df[df.stage == stage]
    rule_counts = {r: int(cur.reasons.str.split(",").apply(lambda x: r in x).sum()) for r in rule_counts}

    cur[["transaction_id", "is_fraud"]].to_csv(os.path.join(out, f"team_{team}_stage{stage}.csv"), index=False)
    keep = ["transaction_id", "timestamp", "client_id", "amount", "status", "type", "merchant_id", "recipient_id", "category",
            "latitude", "longitude", "cli_med", "ratio", "new_cp", "night", "sess_n", "new6h", "geo_km", "rcp_fast_fwd", "anom",
            "score", "reasons", "explain", "risk", "is_fraud", "stage"]
    cur[keep].to_csv(os.path.join(out, f"scored_stage{stage}.csv"), index=False)
    mules_df.to_csv(os.path.join(out, f"mules_stage{stage}.csv"), index=False)
    prof.reset_index().to_csv(os.path.join(out, f"merchants_profile_stage{stage}.csv"), index=False)

    comp = complaint_tx_ids(root, stage, cur.transaction_id)
    caught = cur[cur.transaction_id.isin(comp)].is_fraud.sum() if comp else 0
    res = dict(root=root, stage=stage, n=len(cur), flagged=int(cur.is_fraud.sum()), rate=float(cur.is_fraud.mean()),
               simple=int((cur.risk == LEVELS[1]).sum()), complaints=len(comp), complaints_caught=int(caught),
               mules=len(mules_df), rules=rule_counts, seconds=round(time.time() - t0, 1), history_rows=int((df.stage < stage).sum()))
    truth_p = os.path.join(root, "_truth.csv")
    if os.path.exists(truth_p):
        tr = pd.read_csv(truth_p, dtype={"transaction_id": str}).merge(cur[["transaction_id", "is_fraud"]], on="transaction_id")
        tp = ((tr.is_fraud == 1) & (tr.is_fraud_true == 1)).sum()
        p, rc = tp / max(tr.is_fraud.sum(), 1), tp / max(tr.is_fraud_true.sum(), 1)
        res.update(demo_precision=round(p, 3), demo_recall=round(rc, 3), demo_f2=round(5 * p * rc / max(4 * p + rc, 1e-9), 3))
    if verbose:
        print(f"[stage {stage}] root={root} n={res['n']} history={res['history_rows']} flagged={res['flagged']} ({res['rate']:.2%}) "
              f"простой={res['simple']} mules={res['mules']} time={res['seconds']}s")
        print(f"  жалобы: {res['complaints_caught']}/{res['complaints']}")
        print("  правила:", ", ".join(f"{k}={v}" for k, v in rule_counts.items() if v))
        if "demo_f2" in res:
            print(f"  [синтетика] precision={res['demo_precision']} recall={res['demo_recall']} F2={res['demo_f2']}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--team", default="alpha")
    ap.add_argument("--root", default=None, help="папка с stage1/, stage2/ (по умолчанию data, иначе data_demo)")
    ap.add_argument("--off", default="", help="отключить правила через запятую")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    run(a.stage, a.team, a.root, [x for x in a.off.split(",") if x], a.out)
