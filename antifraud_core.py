"""
Antifraud engine — IHL Hackathon 2026.
Usage:  python antifraud.py --stage 1 --team alpha
Works on any stage: stage N loads stages 1..N as history, scores only stage N.
No hard-coded IDs: every rule is behavioural (graph, client baseline, merchant life-cycle).
"""
import argparse, numpy as np, pandas as pd

H = pd.Timedelta(hours=1)


# ----------------------------------------------------------------------------- load
def load(stage, root="."):
    tx = pd.concat([pd.read_csv(f"{root}/data/stage{s}/transactions.csv") for s in range(1, stage + 1)],
                   ignore_index=True).drop_duplicates("transaction_id")
    tx["timestamp"] = pd.to_datetime(tx["timestamp"])
    clients = pd.read_csv(f"{root}/data/stage{stage}/clients.csv", parse_dates=["registration_date"])
    merchants = pd.read_csv(f"{root}/data/stage{stage}/merchants.csv", parse_dates=["registration_date"])
    stage_ids = pd.read_csv(f"{root}/data/stage{stage}/transactions.csv", usecols=["transaction_id"])
    return tx.sort_values("timestamp").reset_index(drop=True), clients, merchants, stage_ids


# ----------------------------------------------------------------------------- helpers
def _window_sum_after(evt_key, evt_t, evt_amt, q_key, q_t, horizon_s):
    """For each query (key, t) sum of event amounts with same key and time in (t, t+horizon]."""
    order = np.lexsort((evt_t, evt_key))
    k, t, a = evt_key[order], evt_t[order], evt_amt[order]
    cs = np.concatenate([[0], np.cumsum(a)])
    # composite search: key major, time minor
    big = (t.max() if len(t) else 0) + horizon_s + 10
    comp = k.astype(np.float64) * big + t
    lo = np.searchsorted(comp, q_key.astype(np.float64) * big + q_t, side="right")
    hi = np.searchsorted(comp, q_key.astype(np.float64) * big + q_t + horizon_s, side="right")
    return cs[hi] - cs[lo]


# ----------------------------------------------------------------------------- features
def build_features(tx, clients, merchants):
    tx = tx.copy()
    ok = tx["status"].eq("success")
    tx["is_p2p"] = tx["type"].eq("p2p")
    tx["cp"] = np.where(tx["is_p2p"], tx["recipient_id"], tx["merchant_id"])
    tx["hour"] = tx["timestamp"].dt.hour
    tx["night"] = tx["hour"].between(0, 5)
    tx["ts"] = (tx["timestamp"] - pd.Timestamp("2026-01-01")).dt.total_seconds().values

    m = merchants.set_index("merchant_id")
    tx["mcat"] = tx["merchant_id"].map(m["merchant_category"])
    tx["m_online"] = tx["merchant_id"].map(m["latitude"].isna())
    tx["m_age_d"] = (tx["timestamp"] - tx["merchant_id"].map(m["registration_date"])).dt.days
    creg = clients.set_index("client_id")["registration_date"]
    tx["rcp_age_d"] = (tx["timestamp"] - tx["recipient_id"].map(creg)).dt.days

    # ---- client baseline (robust: median & spread of own successful ops)
    g = tx[ok].groupby("client_id")["amount"]
    med, q90, cnt = g.median(), g.quantile(0.9), g.size()
    tx["c_med"] = tx["client_id"].map(med).fillna(tx["amount"].median())
    tx["c_q90"] = tx["client_id"].map(q90).fillna(tx["amount"].quantile(.9))
    tx["c_n"] = tx["client_id"].map(cnt).fillna(0)
    tx["ratio"] = tx["amount"] / tx["c_med"].clip(lower=1000)
    tx["over_q90"] = tx["amount"] / tx["c_q90"].clip(lower=1000)
    night_share = tx[ok].groupby("client_id")["night"].mean()
    tx["c_night_share"] = tx["client_id"].map(night_share).fillna(0)

    # ---- novelty: first time with counterparty / category (chronological)
    tx["new_cp"] = ~tx.duplicated(["client_id", "cp"])
    tx["new_cat"] = tx["type"].eq("payment") & ~tx.duplicated(["client_id", "mcat"])
    tx["hist_n"] = tx.groupby("client_id").cumcount()

    # ---- session / burst: ops of same client within 60 min before
    tx["prev_gap"] = tx.groupby("client_id")["ts"].diff().fillna(1e9)
    tx["sess"] = (tx["prev_gap"] > 3600).groupby(tx["client_id"]).cumsum()
    sg = tx.groupby(["client_id", "sess"])
    tx["sess_n"] = sg["amount"].transform("size")
    tx["_failed"] = tx["status"].eq("failed")
    tx["sess_fail"] = tx.groupby(["client_id", "sess"])["_failed"].transform("sum")
    tx["sess_newcp"] = sg["new_cp"].transform("sum")
    tx["sess_sum_ratio"] = sg["amount"].transform("sum") / tx["c_med"].clip(lower=1000)
    tx["sess_max_ratio"] = sg["ratio"].transform("max")
    # card testing: several tiny payments to the same merchant inside the session
    tiny = tx["type"].eq("payment") & (tx["amount"] < 10000)
    tx["_tiny"] = tiny
    tx["sess_tiny_same_m"] = tx.groupby(["client_id", "sess", "merchant_id"])["_tiny"].transform("sum").fillna(0)
    tx["sess_has_test"] = tx.groupby(["client_id", "sess"])["sess_tiny_same_m"].transform("max") >= 3
    # failed huge then smaller at same merchant (limit probing)
    f = tx[tx.status.eq("failed")].groupby(["client_id", "sess"])["amount"].max()
    tx["sess_fail_max"] = tx.join(f.rename("_fm"), on=["client_id", "sess"])["_fm"].fillna(0)

    # ---- p2p graph: fast forwarding (money in -> money out within 3h)
    p = tx[ok & tx["is_p2p"]]
    out_evt = tx[ok]  # any outgoing success (p2p or payment) of an account
    codes = pd.Index(pd.unique(pd.concat([tx["client_id"], tx["recipient_id"].dropna()])))
    ek = codes.get_indexer(out_evt["client_id"]); qk = codes.get_indexer(p["recipient_id"])
    out3h = _window_sum_after(ek, out_evt["ts"].values, out_evt["amount"].values.astype(float),
                              qk, p["ts"].values, 3 * 3600)
    fwd = np.minimum(out3h, p["amount"].values)
    acc = pd.DataFrame({"r": p["recipient_id"].values, "in": p["amount"].values, "fwd": fwd,
                        "s": p["client_id"].values})
    A = acc.groupby("r").agg(in_amt=("in", "sum"), fwd_amt=("fwd", "sum"), in_n=("in", "size"),
                             in_s=("s", "nunique"))
    A["fast_fwd"] = A["fwd_amt"] / A["in_amt"]
    own_pay = tx[ok & ~tx["is_p2p"]].groupby("client_id").size()
    A["own_pay_n"] = A.index.map(own_pay).fillna(0)
    A["reg_age"] = (tx["timestamp"].max() - pd.Series(A.index.map(creg), index=A.index)).dt.days
    # how abnormal is the incoming money for its SENDERS (victims send far above their own usual)
    snd_med = p["client_id"].map(med).clip(lower=1000).values
    acc["sratio"] = p["amount"].values / snd_med
    A["med_sratio"] = acc.groupby("r")["sratio"].median()
    # mule level-1: several senders, each sends abnormally much, money leaves within hours
    mule = (A["in_s"] >= 3) & (A["fast_fwd"] >= 0.7) & (A["med_sratio"] >= 5) & (A["in_amt"] >= 2e6)
    mule_set = set(A.index[mule])
    # level-2: accounts that receive mainly from level-1 mules
    fm = p[p["client_id"].isin(mule_set)].groupby("recipient_id")["amount"].sum()
    share = (fm / A["in_amt"].reindex(fm.index)).fillna(0)
    mule2 = set(share[(share >= 0.4) & (fm >= 2e6)].index) - mule_set
    A["mule"] = 0
    A.loc[A.index.isin(mule_set), "mule"] = 1
    A.loc[A.index.isin(mule2), "mule"] = 2
    tx["rcp_mule"] = tx["recipient_id"].map(A["mule"]).fillna(0).astype(int)
    tx["snd_mule"] = tx["client_id"].map(A["mule"]).fillna(0).astype(int)
    tx["rcp_fast_fwd"] = tx["recipient_id"].map(A["fast_fwd"]).fillna(0)
    tx["rcp_in_s"] = tx["recipient_id"].map(A["in_s"]).fillna(0)

    # ---- geo: distance of a physical shop from the client's "home" (median of own geo payments)
    tx["lat"] = tx["merchant_id"].map(m["latitude"]); tx["lon"] = tx["merchant_id"].map(m["longitude"])
    geo = tx[ok & tx["lat"].notna()]
    home = geo.groupby("client_id")[["lat", "lon"]].median()
    geo_n = geo.groupby("client_id").size()
    hl, hn = tx["client_id"].map(home["lat"]), tx["client_id"].map(home["lon"])
    dlat = np.radians(tx["lat"] - hl); dlon = np.radians(tx["lon"] - hn)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(hl)) * np.cos(np.radians(tx["lat"])) * np.sin(dlon / 2) ** 2
    tx["geo_km"] = 6371 * 2 * np.arcsin(np.sqrt(a))
    tx["geo_far"] = (tx["geo_km"] > 150) & (tx["client_id"].map(geo_n).fillna(0) >= 5)
    # ---- daily novelty burst vs client's own habit
    tx["day"] = tx["timestamp"].dt.normalize()
    dn = tx.groupby(["client_id", "day"])["new_cp"].transform("sum")
    tx["day_newcp"] = dn
    tx["day_geo_far"] = tx.groupby(["client_id", "day"])["geo_far"].transform("max")
    hab = tx[tx["hist_n"] >= 20].groupby("client_id")["new_cp"].mean()  # share of new cps in mature life
    tx["c_new_rate"] = tx["client_id"].map(hab).fillna(0.5)

    # ---- merchant life-cycle: "one-shot" scam shops & cash-out shops
    pay = tx[ok & ~tx["is_p2p"]]
    M = pay.groupby("merchant_id").agg(n=("amount", "size"), cli=("client_id", "nunique"),
                                       first=("timestamp", "min"), last=("timestamp", "max"),
                                       med=("amount", "median"))
    M["life_d"] = (M["last"] - M["first"]).dt.total_seconds() / 86400
    M["rep"] = M["n"] / M["cli"]
    M["age_first"] = (M["first"] - M.index.map(m["registration_date"]).values).dt.days
    M["online"] = M.index.map(m["latitude"].isna())
    M["scam"] = ((M["age_first"] <= 7) & (M["life_d"] <= 7) & (M["cli"] >= 8) & (M["rep"] <= 1.1)
                 & (M["med"] >= 100000)).astype(int)
    mp = pay[pay["client_id"].isin(mule_set | mule2)].groupby("merchant_id")["amount"].sum()
    M["mule_share"] = (mp / pay.groupby("merchant_id")["amount"].sum()).reindex(M.index).fillna(0)
    M["cashout"] = (M["mule_share"] >= 0.2).astype(int)
    tx["m_scam"] = tx["merchant_id"].map(M["scam"]).fillna(0).astype(int)
    tx["m_cashout"] = tx["merchant_id"].map(M["cashout"]).fillna(0).astype(int)
    tx["m_rep"] = tx["merchant_id"].map(M["rep"]).fillna(0)
    tx.attrs["mules"] = A; tx.attrs["merchants"] = M
    return tx


# ----------------------------------------------------------------------------- scoring
REASONS = {
    "to_mule": "перевод на счёт-транзит (много отправителей, деньги уходят дальше за часы)",
    "mule_out": "транзитный счёт пересылает полученные деньги дальше",
    "scam_shop": "оплата в 'однодневном' магазине: новый, без точки, все клиенты по разу",
    "cashout": "оплата у мерчанта, через которого обналичивают транзитные деньги",
    "card_test": "серия мелких тестовых списаний, затем крупные — карта скомпрометирована",
    "fail_split": "отказ на огромную сумму, затем дробление на меньшие",
    "night_big": "ночная операция в разы больше обычной для клиента",
    "takeover": "всплеск операций новым получателям/магазинам, нетипичные суммы",
    "structuring": "дробление крупной суммы под лимит новым получателям",
    "mimicry": "день с массой новых магазинов/получателей и покупкой далеко от дома",
    "same_attack": "операция рядом по времени с уже выявленной атакой на этого клиента",
    "new_cat_big": "крупная оплата в категории, которой клиент никогда не пользовался",
}


OFF = set()  # rules switched off for leaderboard A/B, e.g. {"new_cat_big"}


def score(tx):
    s = pd.Series(0.0, index=tx.index)
    why = pd.Series("", index=tx.index)

    def add(mask, pts, key):
        nonlocal s, why
        if key in OFF:
            return
        mask = mask.fillna(False)
        s[mask] += pts
        why[mask] = why[mask] + key + ";"

    p2p, pay = tx["is_p2p"], ~tx["is_p2p"]
    # graph
    add(p2p & (tx["rcp_mule"] > 0) & (tx["snd_mule"] == 0) & (tx["ratio"] >= 3), 3, "to_mule")
    add(p2p & (tx["snd_mule"] == 1) & (tx["amount"] >= 1e5), 3, "mule_out")
    add(pay & (tx["snd_mule"] > 0) & (tx["m_cashout"] == 1), 2, "cashout")
    # merchants
    add(pay & (tx["m_scam"] == 1), 3, "scam_shop")
    add(pay & (tx["m_cashout"] == 1) & (tx["snd_mule"] == 0) & tx["new_cp"] & (tx["ratio"] >= 3), 2, "cashout")
    # card compromise
    test_sess = tx["sess_has_test"] & (tx["sess_max_ratio"] >= 5)
    add(test_sess & ((tx["_tiny"] & (tx["sess_tiny_same_m"] >= 3)) | (tx["ratio"] >= 3)), 3, "card_test")
    add(pay & (tx["sess_fail_max"] >= 5 * tx["c_q90"]) & (tx["ratio"] >= 3), 3, "fail_split")
    add(tx["night"] & (tx["c_night_share"] < 0.1) & (tx["ratio"] >= 5) & tx["new_cp"], 2, "night_big")
    add(tx["night"] & (tx["c_night_share"] < 0.05) & (tx["ratio"] >= 10) & tx["new_cp"] & pay, 1, "night_big")
    # mimicry: a day full of new shops/people + a purchase far from home, amounts look normal
    add(tx["new_cp"] & tx["day_geo_far"] & (tx["day_newcp"] >= 4) & (tx["c_new_rate"] < 0.3) & (tx["hist_n"] >= 20), 3, "mimicry")
    add(tx["new_cp"] & (tx["sess_newcp"] >= 2) & (tx["sess_sum_ratio"] >= 10) & (tx["ratio"] >= 2) & (tx["hist_n"] >= 5), 2, "takeover")
    # social engineering: structuring
    add(p2p & (tx["sess_n"] >= 2) & (tx["amount"] >= 1.5e7) & (tx["ratio"] >= 5), 3, "structuring")
    add(pay & tx["new_cat"] & (tx["hist_n"] >= 15) & (tx["ratio"] >= 6) & (tx["m_online"] == True), 3, "new_cat_big")
    # mild signals (contribute to Лёгкий / Простой)
    add(tx["new_cp"] & (tx["ratio"] >= 3), 0.5, "")
    add(tx["night"] & (tx["c_night_share"] < 0.1), 0.5, "")
    # contagion: once a client has a hard hit, other new-counterparty ops within 6h are suspicious too
    hard = s >= 3
    ht = tx["ts"].where(hard)
    nxt = ht.groupby(tx["client_id"]).bfill(); prv = ht.groupby(tx["client_id"]).ffill()
    near = ((nxt - tx["ts"]).abs() <= 6 * 3600) | ((tx["ts"] - prv).abs() <= 6 * 3600)
    add(~hard & near & tx["new_cp"] & (tx["ratio"] >= 2) & tx["status"].eq("success"), 3, "same_attack")
    return s, why.str.strip(";")


def risk_level(s):
    return np.select([s >= 3, s >= 1.5], ["Подозрительный", "Простой"], "Лёгкий")


def run(stage=1, team="alpha", root="."):
    tx, clients, merchants, stage_ids = load(stage, root)
    F = build_features(tx, clients, merchants)
    F["score"], F["reasons"] = score(F)
    F["risk"] = risk_level(F["score"])
    F["is_fraud"] = (F["risk"] == "Подозрительный").astype(int)
    out = stage_ids.merge(F[["transaction_id", "is_fraud"]], on="transaction_id", how="left").fillna(0)
    out["is_fraud"] = out["is_fraud"].astype(int)
    out.to_csv(f"{root}/team_{team}_stage{stage}.csv", index=False)
    F["explain"] = F["reasons"].apply(lambda r: "; ".join(REASONS[k] for k in r.split(";") if k in REASONS))
    keep = ["timestamp", "transaction_id", "client_id", "amount", "status", "type", "merchant_id", "recipient_id",
            "mcat", "ratio", "c_med", "new_cp", "night", "geo_km", "rcp_mule", "snd_mule", "m_scam", "m_cashout",
            "score", "reasons", "explain", "risk", "is_fraud"]
    F.loc[F["transaction_id"].isin(stage_ids["transaction_id"]), keep].to_csv(f"{root}/scored_stage{stage}.csv", index=False)
    F.attrs["mules"].to_csv(f"{root}/mules_stage{stage}.csv")
    F.attrs["merchants"].to_csv(f"{root}/merchants_profile_stage{stage}.csv")
    return F, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", type=int, default=1); ap.add_argument("--team", default="alpha")
    ap.add_argument("--off", default="", help="comma-separated rules to disable, e.g. new_cat_big,night_big")
    a = ap.parse_args()
    OFF.update(x for x in a.off.split(",") if x)
    F, out = run(a.stage, a.team)
    print(F["risk"].value_counts()); print("flagged", out.is_fraud.sum(), "of", len(out))
