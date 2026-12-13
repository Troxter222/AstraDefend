"""Генератор ДЕМО-данных в формате хакатона (Ташкент, суммы в сумах).

Нужен только для разработки и проверки, пока нет настоящих данных.
Пишет в demo/data/stage1/ (раскладка как у ядра, не в data/!) + demo/_truth.csv с истинной разметкой
внедрённых схем, чтобы можно было посчитать F2 на синтетике.

    python gen_demo_data.py [--root demo] [--seed 42]
"""
import argparse
import os

import numpy as np
import pandas as pd

CITIES = {
    "Tashkent": (41.311, 69.279), "Samarkand": (39.654, 66.959), "Bukhara": (39.767, 64.421),
    "Fergana": (40.384, 71.784), "Namangan": (40.998, 71.672), "Nukus": (42.460, 59.603),
}
CATS = ["Продукты", "Кафе и рестораны", "Транспорт", "АЗС", "Аптека", "Одежда", "Электроника",
        "Связь и интернет", "Онлайн-сервисы", "Ювелирные изделия", "Обмен валют", "Маркетплейс"]
CAT_W = np.array([22, 16, 10, 8, 7, 7, 5, 8, 8, 2, 2, 5], float)


def main(root="demo", seed=42, n_clients=2500, days=60):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-08-01")
    end = start + pd.Timedelta(days=days)
    out = os.path.join(root, "data", "stage1")
    os.makedirs(out, exist_ok=True)

    # ---------- мерчанты ----------
    merchants = []
    def add_merchant(city=None, cat=None, reg=None, online=False):
        mid = f"MR{len(merchants) + 1:05d}"
        if cat is None:
            cat = rng.choice(CATS, p=CAT_W / CAT_W.sum())
        if online:
            lat = lon = np.nan
        else:
            c = CITIES[city or "Tashkent"]
            spread = 0.08 if (city or "Tashkent") == "Tashkent" else 0.04
            lat, lon = c[0] + rng.normal(0, spread), c[1] + rng.normal(0, spread)
        if reg is None:
            reg = pd.Timestamp("2018-01-01") + pd.Timedelta(days=int(rng.integers(0, 2700)))
        merchants.append(dict(merchant_id=mid, registration_date=reg.date(), merchant_category=cat,
                              latitude=lat, longitude=lon))
        return mid

    tash = [add_merchant("Tashkent") for _ in range(230)]
    online = [add_merchant(online=True, cat=rng.choice(["Онлайн-сервисы", "Маркетплейс", "Связь и интернет", "Электроника"]))
              for _ in range(50)]
    other = {c: [add_merchant(c) for _ in range(12)] for c in CITIES if c != "Tashkent"}

    # ---------- клиенты ----------
    cids = [f"CL{i + 1:06d}" for i in range(n_clients)]
    clients = [dict(client_id=c, registration_date=(pd.Timestamp("2018-01-01") + pd.Timedelta(days=int(rng.integers(0, 2800)))).date())
               for c in cids]
    def new_client(reg):
        cid = f"CL{len(clients) + 1:06d}"
        clients.append(dict(client_id=cid, registration_date=reg.date()))
        return cid

    rows, truth = [], []
    def tx(ts, cid, amount, typ, mid=None, rid=None, status="success", fraud=0, scheme=""):
        rows.append(dict(timestamp=ts, client_id=cid, amount=float(round(amount, -2)), status=status, type=typ,
                         merchant_id=mid, recipient_id=rid, _fraud=fraud, _scheme=scheme))

    prof = {}
    for c in cids:
        lam = rng.gamma(2.0, 0.45)
        med = float(np.exp(rng.normal(np.log(60000), 0.6)))
        fav_m = list(rng.choice(tash, 7, replace=False)) + list(rng.choice(online, 2, replace=False))
        fav_p = list(rng.choice(cids, 4, replace=False))
        prof[c] = dict(med=med, fav_m=fav_m, fav_p=fav_p)
        n = rng.poisson(lam * days)
        day = rng.integers(0, days, n)
        hour = rng.choice(24, n, p=_hour_p())
        secs = day * 86400 + hour * 3600 + rng.integers(0, 3600, n)
        for s in np.sort(secs):
            ts = start + pd.Timedelta(seconds=int(s))
            fail = "failed" if rng.random() < 0.03 else "success"
            if rng.random() < 0.25:
                rid = rng.choice(fav_p) if rng.random() < 0.85 else rng.choice(cids)
                if rid == c:
                    continue
                tx(ts, c, med * 3 * rng.lognormal(0, 0.7), "p2p", rid=rid, status=fail)
            else:
                mid = rng.choice(fav_m) if rng.random() < 0.85 else rng.choice(tash + online)
                tx(ts, c, med * rng.lognormal(0, 0.7), "payment", mid=mid, status=fail)
        if rng.random() < 0.12:  # обычная поездка в другой город: 2-3 покупки, крупных нет
            city = rng.choice(list(other))
            d0 = start + pd.Timedelta(days=int(rng.integers(0, days - 2)), hours=10)
            for k in range(int(rng.integers(2, 4))):
                tx(d0 + pd.Timedelta(hours=int(k * 3)), c, med * rng.lognormal(0, 0.5), "payment", mid=rng.choice(other[city]))

    pool = list(rng.permutation(cids))
    victims = lambda k: [pool.pop() for _ in range(k)]
    rand_ts = lambda lo=1, hi=None: start + pd.Timedelta(days=int(rng.integers(lo, hi or days - 1)), hours=int(rng.integers(9, 21)),
                                                          minutes=int(rng.integers(0, 60)))
    complaints = []

    # 1) Кольца дропов: жертвы -> дроп1 -> дроп2 -> обнал у мерчанта
    for ring in range(10):
        m1, m2 = new_client(start - pd.Timedelta(days=int(rng.integers(5, 60)))), new_client(start - pd.Timedelta(days=int(rng.integers(5, 60))))
        cash = add_merchant("Tashkent", cat=rng.choice(["Ювелирные изделия", "Обмен валют"]))
        for _ in range(int(rng.integers(5, 15))):  # фон мерчанта обнала
            c = rng.choice(cids)
            tx(rand_ts(), c, prof[c]["med"] * rng.lognormal(0, 0.5), "payment", mid=cash)
        t0 = rand_ts(3, days - 4)
        ids = []
        for v in victims(int(rng.integers(4, 7))):
            t = t0 + pd.Timedelta(minutes=int(rng.integers(0, 2400)))
            a = prof[v]["med"] * rng.uniform(8, 25)
            tx(t, v, a, "p2p", rid=m1, fraud=1, scheme="mule")
            ids.append(len(rows) - 1)
            a2 = a * rng.uniform(0.85, 0.97)
            t2 = t + pd.Timedelta(minutes=int(rng.integers(15, 110)))
            tx(t2, m1, a2, "p2p", rid=m2, fraud=1, scheme="mule")
            tx(t2 + pd.Timedelta(minutes=int(rng.integers(20, 80))), m2, a2 * rng.uniform(0.9, 0.98), "payment", mid=cash, fraud=1, scheme="mule")
        if ring < 2:
            complaints.append((rows[ids[0]]["client_id"], [ids[0]], "Перевёл деньги «сотруднику банка» по телефону, теперь не отвечает."))

    # 2) Скам-магазины: новый онлайн-мерчант живёт несколько дней, каждый платит один раз
    for k in range(5):
        life0 = rand_ts(2, days - 7)
        shop = add_merchant(online=True, cat=rng.choice(["Маркетплейс", "Электроника", "Одежда"]), reg=life0 - pd.Timedelta(days=1))
        buyers = victims(int(rng.integers(25, 45)))
        for i, v in enumerate(buyers):
            tx(life0 + pd.Timedelta(minutes=int(rng.integers(0, 5 * 1440))), v, rng.uniform(150000, 900000), "payment", mid=shop, fraud=1, scheme="scam_shop")
            if k < 2 and i == 0:
                complaints.append((v, [len(rows) - 1], "Оплатил товар в интернет-магазине, товар не пришёл, сайт исчез."))

    # 3) Карточный тест: мелкие списания, затем крупное
    for k in range(30):
        v = victims(1)[0]
        mid = rng.choice(online)
        t = rand_ts()
        ids = []
        for j in range(int(rng.integers(3, 5))):
            tx(t + pd.Timedelta(minutes=j * int(rng.integers(1, 5))), v, rng.uniform(1000, 9000), "payment", mid=mid, fraud=1, scheme="card_test")
            ids.append(len(rows) - 1)
        tx(t + pd.Timedelta(minutes=int(rng.integers(20, 60))), v, max(2e6, prof[v]["med"] * rng.uniform(30, 60)), "payment", mid=mid, fraud=1, scheme="card_test")
        ids.append(len(rows) - 1)
        if k < 2:
            complaints.append((v, ids, "Пришли SMS о нескольких мелких списаниях, потом списали крупную сумму. Я ничего не покупал."))

    # 4) Отказ на огромную сумму, затем дробление
    for k in range(20):
        v = victims(1)[0]
        r = new_client(start - pd.Timedelta(days=int(rng.integers(1, 30))))
        t = rand_ts()
        big = rng.uniform(20e6, 50e6)
        tx(t, v, big, "p2p", rid=r, status="failed", fraud=1, scheme="fail_split")
        ids = [len(rows) - 1]
        n = int(rng.integers(3, 5))
        for j in range(n):
            tx(t + pd.Timedelta(minutes=10 + j * int(rng.integers(5, 30))), v, big / n * rng.uniform(0.8, 1.0), "p2p", rid=r, fraud=1, scheme="fail_split")
            ids.append(len(rows) - 1)
        if k < 1:
            complaints.append((v, ids, "Кто-то пытался перевести все мои деньги, потом перевёл частями."))

    # 5) Захват аккаунта: ночью серия переводов новым получателям
    for k in range(20):
        v = victims(1)[0]
        t = start + pd.Timedelta(days=int(rng.integers(1, days - 1)), hours=int(rng.integers(1, 4)), minutes=int(rng.integers(0, 60)))
        ids = []
        for j in range(int(rng.integers(3, 6))):
            tx(t + pd.Timedelta(minutes=j * int(rng.integers(3, 20))), v, rng.uniform(1.5e6, 5e6), "p2p", rid=rng.choice(cids), fraud=1, scheme="takeover")
            ids.append(len(rows) - 1)
        if k < 1:
            complaints.append((v, ids, "Ночью с моего счёта ушли переводы незнакомым людям, я спал."))

    # 6) Структурирование: ≥15 млн частями одному получателю
    for k in range(16):
        v = victims(1)[0]
        r = new_client(start - pd.Timedelta(days=int(rng.integers(1, 30))))
        t = rand_ts()
        ids = []
        for j in range(int(rng.integers(5, 8))):
            tx(t + pd.Timedelta(minutes=j * int(rng.integers(20, 90))), v, rng.uniform(2.5e6, 4.5e6), "p2p", rid=r, fraud=1, scheme="structuring")
            ids.append(len(rows) - 1)
        if k < 1:
            complaints.append((v, ids[:3], "Мошенник убедил меня переводить «на безопасный счёт» частями."))

    # 7) Мимикрия: много новых мерчантов за день + крупная покупка далеко от дома
    for k in range(16):
        v = victims(1)[0]
        t = rand_ts()
        ids = []
        for j, mid in enumerate(rng.choice(tash, int(rng.integers(4, 6)), replace=False)):
            tx(t + pd.Timedelta(minutes=j * int(rng.integers(10, 40))), v, prof[v]["med"] * rng.uniform(0.8, 2), "payment", mid=mid, fraud=1, scheme="mimicry")
            ids.append(len(rows) - 1)
        city = rng.choice(list(other))
        tx(t + pd.Timedelta(hours=4), v, rng.uniform(3e6, 8e6), "payment", mid=rng.choice(other[city]), fraud=1, scheme="mimicry")
        ids.append(len(rows) - 1)
        if k < 1:
            complaints.append((v, ids[-2:], "Списания в другом городе, где я не был."))

    df = pd.DataFrame(rows).sort_values("timestamp").reset_index()
    df["transaction_id"] = [f"TX{i + 1:08d}" for i in range(len(df))]
    id_of = dict(zip(df["index"], df["transaction_id"]))
    df = df[(df.timestamp >= start) & (df.timestamp < end)]
    df["timestamp"] = df.timestamp.dt.strftime("%Y-%m-%d %H:%M:%S")
    cols = ["timestamp", "transaction_id", "client_id", "amount", "status", "type", "merchant_id", "recipient_id"]
    df[cols].to_csv(os.path.join(out, "transactions.csv"), index=False)
    pd.DataFrame(clients).to_csv(os.path.join(out, "clients.csv"), index=False)
    pd.DataFrame(merchants).to_csv(os.path.join(out, "merchants.csv"), index=False)
    # формат как у настоящих жалоб: без ID операций, только клиент, дата и текст
    ts_of = dict(zip(df["transaction_id"], pd.to_datetime(df["timestamp"])))
    comp = pd.DataFrame([dict(complaint_id=f"K{i + 1:02d}", client_id=c,
                              complaint_date=(max(ts_of[id_of[j]] for j in ids).normalize() + pd.Timedelta(days=int(rng.integers(0, 2)))).date(), text=t)
                         for i, (c, ids, t) in enumerate(complaints)])
    comp.to_csv(os.path.join(out, "complaints.csv"), index=False)
    n_c = sum(len(ids) for _, ids, _ in complaints)
    df[["transaction_id", "_fraud", "_scheme"]].rename(columns={"_fraud": "is_fraud_true", "_scheme": "scheme"}).to_csv(os.path.join(root, "_truth.csv"), index=False)
    print(f"demo: {len(df)} tx, fraud {df._fraud.sum()} ({df._fraud.mean():.2%}), complaints {len(comp)} / {n_c} tx -> {out}")


def _hour_p():
    w = np.array([1, .5, .3, .3, .3, .6, 2, 5, 7, 7, 7, 7, 8, 8, 7, 7, 7, 8, 9, 9, 8, 6, 4, 2], float)
    return w / w.sum()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="demo")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    main(a.root, a.seed)
