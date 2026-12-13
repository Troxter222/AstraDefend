"""AstraDefend API + веб-интерфейс оповещений.

    python -m uvicorn server:app --port 8000      ->  http://localhost:8000

Источник is_fraud — ядро команды (antifraud_core.py); сервер читает его выходы через core_adapter.py.
env: AF_OUT (корень с выходами ядра и data/; по умолчанию . если есть данные, иначе demo), AF_STAGE (по умолчанию — максимальный),
     CLICK_WEBHOOK_URL (куда слать оповещения), LLM_* (см. llm_explain.py)
"""
import asyncio
import glob
import json
import math
import os
import re
import time
from datetime import datetime

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse

import core_adapter as A
import llm_explain as L

OUT = A.find_root(os.environ.get("AF_OUT"))
HERE = os.path.dirname(os.path.abspath(__file__))
ALERT_LOG = os.path.join(OUT, "click_alerts_log.jsonl")
RISK_ORDER = {"Подозрительный": 2, "Простой": 1, "Лёгкий": 0}

from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(_app):
    load()
    yield


app = FastAPI(title="AstraDefend", lifespan=lifespan)
S = {}  # состояние


def _stage():
    if os.environ.get("AF_STAGE"):
        return int(os.environ["AF_STAGE"])
    found = A.stages(OUT)
    if not found:
        raise SystemExit(f"Нет {OUT}/scored_stage*.csv — сначала: python run_detector.py --stage 1")
    return max(found)


def primary(reasons):
    if not isinstance(reasons, str) or not reasons:
        return ""
    rs = reasons.split(",")
    return max(rs, key=lambda r: A.RULES.get(r, (0,))[0])


def load():
    st = _stage()
    s = A.load_scored(OUT, st)
    s["ts"] = pd.to_datetime(s.timestamp)
    s = s.sort_values("ts").reset_index(drop=True)
    s["scheme"] = s.reasons.map(primary)
    llm_p = os.path.join(OUT, f"llm_stage{st}.csv")
    if os.path.exists(llm_p):
        l = pd.read_csv(llm_p, dtype=str).fillna("")
        s = s.merge(l[["transaction_id", "rule_level", "llm_level", "final_level", "llm_explanation", "upgrade_reason", "source"]], on="transaction_id", how="left")
        stale = s.rule_level.notna() & (s.rule_level != s.risk)  # разбор от прошлого прогона детектора — не используем
        s.loc[stale, ["llm_level", "final_level", "llm_explanation", "upgrade_reason", "source"]] = np.nan
        s = s.drop(columns="rule_level")
    for c in ("llm_level", "final_level", "llm_explanation", "upgrade_reason", "source"):
        if c not in s:
            s[c] = ""
    s["final_level"] = s.final_level.where(s.final_level.astype(str).str.len() > 0, s.risk).fillna(s.risk)
    mules = A.load_mules(OUT, st)
    prof = A.load_merchants(OUT, st)
    S.update(stage=st, df=s, mules=mules, prof=prof, root=OUT, idx={t: i for i, t in enumerate(s.transaction_id)},
             by_client={c: g.index.to_numpy() for c, g in s.groupby("client_id")},
             mule_level=dict(zip(mules.account, mules.level)) if len(mules) else {},
             cash_m=set(prof.merchant_id[prof.cashout]) if len(prof) else set(),
             scam_m=set(prof.merchant_id[prof.scam_shop]) if len(prof) else set(),
             complaints=A.complaint_windows(s, OUT, st))
    print(f"[server] stage {st}: {len(s)} операций, флагов {int(s.is_fraud.sum())}, LLM-разбор: {int((s.source == 'llm').sum())}")


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def rec(r):
    d = {k: (None if (isinstance(v, float) and math.isnan(v)) else v) for k, v in r.items() if k != "ts"}
    for k, v in d.items():
        if isinstance(v, (np.integer,)):
            d[k] = int(v)
        elif isinstance(v, (np.floating,)):
            d[k] = None if math.isnan(v) else float(v)
        elif isinstance(v, (np.bool_,)):
            d[k] = bool(v)
    d["explain_ai"] = d.get("llm_explanation") or d.get("explain")
    d["level"] = d.get("final_level") or d.get("risk")
    return d


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "web", "index.html"))


# ---- read-only дополнения для презентационного фронта (офлайн-статика, запасной интерфейс, лента для частиц)
from fastapi.staticfiles import StaticFiles  # noqa: E402

from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

app.mount("/static", StaticFiles(directory=os.path.join(HERE, "web")), name="static")
# относительные пути index.html (vendor/…, data/…) работают и с сервера, и при открытии файла напрямую
app.mount("/vendor", StaticFiles(directory=os.path.join(HERE, "web", "vendor")), name="vendor")
app.mount("/data", StaticFiles(directory=os.path.join(HERE, "web", "data")), name="webdata")
# страница, открытая файлом или через Live Server, тоже достучится до API
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/classic")
def classic():
    return FileResponse(os.path.join(HERE, "web", "classic.html"))


@app.get("/api/feed")
def feed(n: int = 600, flagged_share: float = 0.06):
    """Хронологическая выборка для анимации потока: подозрительные из случайного окна + фоновые обычные операции."""
    s = S["df"]
    n = max(50, min(n, 2000))
    fl = s[s.is_fraud == 1]
    k = min(len(fl), max(1, int(n * flagged_share)))
    rng = np.random.default_rng()
    if len(fl):
        start = int(rng.integers(0, max(1, len(fl) - k + 1)))
        pick_f = fl.iloc[start:start + k]
        t0, t1 = pick_f.ts.min(), pick_f.ts.max()
    else:
        pick_f, t0, t1 = fl, s.ts.min(), s.ts.max()
    rest = s[(s.is_fraud == 0) & (s.ts >= t0 - pd.Timedelta(hours=6)) & (s.ts <= t1 + pd.Timedelta(hours=6))]
    if len(rest) > n - k:
        rest = rest.sample(n - k, random_state=int(rng.integers(0, 1 << 30)))
    rows = pd.concat([pick_f, rest]).sort_values("ts")
    keep = ["transaction_id", "timestamp", "client_id", "amount", "type", "risk", "final_level", "is_fraud", "score", "reasons",
            "explain", "llm_explanation", "source", "recipient_id", "merchant_id", "category"]
    return dict(items=[rec(r) for r in rows[keep].to_dict("records")])


@app.post("/api/reload")
def reload_():
    load()
    return {"ok": True, "stage": S["stage"]}


@app.get("/api/stats")
def stats():
    s = S["df"]
    fl = s[s.is_fraud == 1]
    day = s.ts.dt.strftime("%Y-%m-%d")
    by_day = pd.DataFrame({"n": s.groupby(day).size(), "flagged": fl.groupby(day[fl.index]).size(),
                           "simple": s[s.risk == "Простой"].groupby(day[s.risk == "Простой"]).size()}).fillna(0).astype(int)
    rules = {r: int(s.reasons.str.contains(rf"\b{r}\b").sum()) for r in A.RULES}
    schemes = fl.scheme.value_counts().to_dict()
    comp = [c for c in S["complaints"] if c["window_tx"]]  # жалобы, чьё окно попадает в этот этап
    return dict(stage=S["stage"], n=len(s), flagged=int(len(fl)), rate=float(len(fl) / max(len(s), 1)),
                simple=int((s.risk == "Простой").sum()), light=int((s.risk == "Лёгкий").sum()),
                amount_flagged=float(fl.amount.sum()), clients_hit=int(fl.client_id.nunique()),
                mules=int(len(S["mules"])), cashout_merchants=len(S["cash_m"]), scam_shops=len(S["scam_m"]),
                rules=rules, schemes=schemes, rule_text={k: v[1] for k, v in A.RULES.items()},
                by_day=[dict(day=k, **v) for k, v in by_day.to_dict("index").items()],
                by_hour=fl.ts.dt.hour.value_counts().reindex(range(24), fill_value=0).tolist(),
                complaints=len(comp), complaints_caught=sum(1 for c in comp if c["flagged_tx"]),
                llm=dict(configured=L.configured(), model=L.MODEL, explained=int((s.source == "llm").sum()),
                         upgraded=int((s.final_level != s.risk).sum())),
                click_webhook=bool(os.environ.get("CLICK_WEBHOOK_URL")),
                period=[str(s.ts.min()), str(s.ts.max())])


@app.get("/api/transactions")
def transactions(risk: str = "", rule: str = "", client: str = "", q: str = "", page: int = 1, size: int = 50, sort: str = "score"):
    s = S["df"]
    m = pd.Series(True, index=s.index)
    if risk:
        m &= s.final_level.eq(risk) | s.risk.eq(risk)
    if rule:
        m &= s.reasons.str.contains(rf"\b{re.escape(rule)}\b")
    if client:
        m &= s.client_id.eq(client)
    if q:
        m &= s.transaction_id.str.contains(q, case=False) | s.client_id.str.contains(q, case=False) | \
             s.merchant_id.fillna("").str.contains(q, case=False) | s.recipient_id.fillna("").str.contains(q, case=False)
    r = s[m]
    r = r.sort_values(["score", "ts"], ascending=[False, False]) if sort == "score" else r.sort_values("ts", ascending=False)
    size = max(1, min(size, 500))
    items = [rec(x) for x in r.iloc[(page - 1) * size: page * size].to_dict("records")]
    return dict(total=int(len(r)), page=page, size=size, items=items)


def money_path(r):
    """Путь денег от операции: жертва -> получатель -> (дроп-2) -> обнал. Ищем крупнейшую пересылку за 3 ч на каждом шаге."""
    s, nodes, edges = S["df"], {}, []
    ml, cash = S["mule_level"], S["cash_m"]

    def node(kind, id_):
        if id_ not in nodes:
            lvl = ml.get(id_)
            role = "мерчант-обнал" if (kind == "m" and id_ in cash) else "скам-магазин" if (kind == "m" and id_ in S["scam_m"]) else \
                "мерчант" if kind == "m" else f"дроп {lvl}-го уровня" if lvl else "клиент"
            nodes[id_] = dict(id=id_, label=f"{id_}\n{role}", role=role, kind=kind, mule=int(lvl or 0))
        return id_

    src = node("c", r["client_id"])
    nodes[src]["role"] = "жертва" if r["is_fraud"] else "клиент"
    nodes[src]["label"] = f"{src}\nотправитель"
    cur_acct = r["recipient_id"] if r["type"] == "p2p" else None
    if r["type"] == "payment" and r.get("merchant_id"):
        edges.append(dict(source=src, target=node("m", r["merchant_id"]), amount=r["amount"], ts=r["timestamp"]))
        return dict(nodes=list(nodes.values()), edges=edges)
    if not cur_acct:
        return dict(nodes=list(nodes.values()), edges=edges)
    edges.append(dict(source=src, target=node("c", cur_acct), amount=r["amount"], ts=r["timestamp"]))
    t, amt = r["ts"], r["amount"]
    for _ in range(4):
        ix = S["by_client"].get(cur_acct)
        if ix is None:
            break
        g = s.loc[ix]
        g = g[(g.ts > t) & (g.ts <= t + pd.Timedelta(hours=3)) & (g.status == "success") & (g.amount >= 0.5 * amt)]
        if g.empty:
            break
        n = g.sort_values("amount", ascending=False).iloc[0]
        if n["type"] == "payment":
            edges.append(dict(source=cur_acct, target=node("m", n["merchant_id"]), amount=n["amount"], ts=n["timestamp"]))
            break
        edges.append(dict(source=cur_acct, target=node("c", n["recipient_id"]), amount=n["amount"], ts=n["timestamp"]))
        cur_acct, t, amt = n["recipient_id"], n["ts"], n["amount"]
    return dict(nodes=list(nodes.values()), edges=edges)


@app.get("/api/tx/{tx_id}")
async def tx(tx_id: str, live_llm: bool = True):
    i = S["idx"].get(tx_id)
    if i is None:
        raise HTTPException(404, "операция не найдена")
    s = S["df"]
    r = s.loc[i]
    hist = s.loc[S["by_client"][r.client_id]]
    before = hist[hist.ts < r.ts].tail(30)
    d = rec(r.to_dict())
    if d.get("source") != "llm" and live_llm and L.configured() and r.risk != "Лёгкий":
        p = await run_in_threadpool(L.explain, r.to_dict(), before.tail(6).to_dict("records"))
        if p.get("source") == "llm":
            d.update(llm_level=p["llm_level"], llm_explanation=p["llm_explanation"], upgrade_reason=p["upgrade_reason"], source="llm",
                     final_level=L.merge_level(r.risk, p), explain_ai=p["llm_explanation"], level=L.merge_level(r.risk, p))
    d["history"] = [rec(x) for x in before.iloc[::-1].to_dict("records")]
    d["client_stats"] = dict(n=int(len(hist)), median=float(r.cli_med), flagged=int(hist.is_fraud.sum()),
                             first=str(hist.ts.min()), last=str(hist.ts.max()))
    d["path"] = money_path(r.to_dict())
    d["rules_text"] = [dict(rule=x, text=A.RULES[x][1], points=A.RULES[x][0]) for x in r.reasons.split(",") if x in A.RULES]
    return d


@app.get("/api/timeline/{client_id}")
def timeline(client_id: str):
    ix = S["by_client"].get(client_id)
    if ix is None:
        raise HTTPException(404, "клиент не найден")
    g = S["df"].loc[ix]
    return dict(client_id=client_id, median=float(g.cli_med.iloc[0]), items=[rec(x) for x in g.to_dict("records")])


@app.get("/api/complaints")
def complaints():
    """Жалобы: client_id + дата; смотрим операции клиента в окне [дата−4 дня; дата+1 день]."""
    items = []
    for c in S["complaints"]:
        items.append(dict(c, tx=c["flagged_tx"], caught=len(c["flagged_tx"]),
                          client_id=c["client_id"] if c["client_id"] in S["by_client"] else None))
    return dict(items=items)


@app.get("/api/graph")
def graph(limit: int = 400):
    """Сеть дропов: жертвы -> дроп-1 -> дроп-2 -> мерчант-обнал."""
    s, ml, cash = S["df"], S["mule_level"], S["cash_m"]
    if not ml:
        return dict(nodes=[], edges=[])
    mule_set = set(ml)
    e = s[(s.status == "success") & ((s.recipient_id.isin(mule_set) & (s.type == "p2p")) |
                                     (s.client_id.isin(mule_set) & (s.after_in if "after_in" in s else s.reasons.str.contains("mule_out|cashout"))))]
    e = e[(e.type == "p2p") | e.merchant_id.isin(cash)].head(limit)
    nodes, edges = {}, []
    for r in e.itertuples():
        tgt = r.recipient_id if r.type == "p2p" else r.merchant_id
        for nid, is_m in ((r.client_id, False), (tgt, r.type == "payment")):
            if nid not in nodes:
                lvl = ml.get(nid, 0)
                grp = "cash" if is_m else f"mule{lvl}" if lvl else "victim"
                nodes[nid] = dict(id=nid, group=grp, label=nid, mule=int(lvl), flagged=0, amount=0.0)
        nodes[tgt]["amount"] += r.amount
        nodes[r.client_id]["flagged"] += int(r.is_fraud)
        edges.append(dict(source=r.client_id, target=tgt, amount=float(r.amount), ts=r.timestamp, tx=r.transaction_id, fraud=int(r.is_fraud)))
    return dict(nodes=list(nodes.values()), edges=edges, mules=S["mules"].to_dict("records"))


@app.get("/api/map")
def map_():
    s = S["df"]
    pay = s[(s.type == "payment") & s.latitude.notna()]
    g = pay.groupby("merchant_id").agg(lat=("latitude", "first"), lon=("longitude", "first"), cat=("category", "first"),
                                       n=("amount", "size"), flagged=("is_fraud", "sum"), amount=("amount", "sum"))
    g["cashout"] = g.index.isin(S["cash_m"])
    merchants = [dict(id=k, **{kk: (bool(vv) if kk == "cashout" else float(vv) if kk in ("lat", "lon", "amount") else vv if kk == "cat" else int(vv))
                               for kk, vv in v.items()}) for k, v in g.to_dict("index").items()]
    # «невозможные перемещения»: две офлайн-покупки клиента, между которыми скорость > 300 км/ч
    p = pay.sort_values(["client_id", "ts"])
    prev = p.groupby("client_id")[["latitude", "longitude", "ts", "transaction_id"]].shift()
    km = haversine(prev.latitude, prev.longitude, p.latitude, p.longitude)
    hrs = (p.ts - prev.ts).dt.total_seconds() / 3600
    speed = km / hrs.clip(lower=1 / 60)
    bad = p[(km > 100) & (speed > 300)].assign(km=km, speed=speed, plat=prev.latitude, plon=prev.longitude, pts=prev.ts, ptx=prev.transaction_id)
    bad = bad.sort_values("speed", ascending=False).head(300)
    travels = [dict(client_id=r.client_id, from_=[r.plat, r.plon], to=[r.latitude, r.longitude], km=round(r.km), speed=round(r.speed),
                    t1=str(r.pts), t2=r.timestamp, tx=r.transaction_id, prev_tx=r.ptx, flagged=int(r.is_fraud)) for r in bad.itertuples()]
    return dict(merchants=merchants, travels=travels)


@app.get("/api/detective")
def detective():
    for st in (S["stage"], 1):
        p = os.path.join(OUT, f"detective_stage{st}.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return json.load(f)
    return dict(hypotheses=[], source=None)


@app.post("/api/detective/run")
async def detective_run():
    import llm_detective
    return await run_in_threadpool(llm_detective.main, 1 if 1 in A.stages(OUT) else S["stage"], OUT)


# ---------------------------------------------------------------- поток (SSE)
@app.get("/api/stream")
async def stream(request: Request, speed: float = 600.0, normal_every: int = 25, start: str = "", limit: int = 0):
    """Проигрывает операции во времени. speed — во сколько раз быстрее реального времени.
    Отдаёт все «Подозрительные» и «Простые» + каждую normal_every-ю обычную (иначе поток будет нечитаемым)."""
    s = S["df"]
    if start:
        s = s[s.ts >= pd.Timestamp(start)]
    keep = (s.risk != "Лёгкий") | (np.arange(len(s)) % max(normal_every, 1) == 0)
    rows = s[keep]
    if limit:
        rows = rows.head(limit)

    async def gen():
        prev = None
        yield "retry: 3000\n\n"
        for r in rows.itertuples(index=False):
            if await request.is_disconnected():
                break
            if prev is not None:
                await asyncio.sleep(min(max((r.ts - prev).total_seconds() / speed, 0), 1.5))
            prev = r.ts
            d = rec(r._asdict())
            yield f"event: tx\ndata: {json.dumps(d, ensure_ascii=False, default=str)}\n\n"
        yield "event: end\ndata: {}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ---------------------------------------------------------------- оповещение в Click
@app.post("/api/click/alert")
async def click_alert(req: Request):
    body = await req.json()
    tx_id = body.get("transaction_id")
    i = S["idx"].get(tx_id)
    if i is None:
        raise HTTPException(404, "операция не найдена")
    r = S["df"].loc[i]
    alert = dict(alert_id=f"AD-{int(time.time() * 1000)}", created_at=datetime.now().isoformat(timespec="seconds"),
                 action=body.get("action", "notify"),  # notify | block | confirm_client | ask_client
                 operator_comment=body.get("comment", ""), transaction_id=tx_id, client_id=r.client_id,
                 amount=float(r.amount), level=r.final_level or r.risk, is_fraud=int(r.is_fraud), score=float(r.score),
                 rules=r.reasons, explanation=(r.llm_explanation or r.explain), timestamp=r.timestamp, source="AstraDefend")
    forwarded, status = False, None
    url = os.environ.get("CLICK_WEBHOOK_URL")
    if url:
        import httpx
        try:
            async with httpx.AsyncClient(timeout=3) as c:
                resp = await c.post(url, json=alert)
            forwarded, status = resp.is_success, resp.status_code
        except Exception as e:
            status = f"error: {type(e).__name__}"
    alert.update(forwarded=forwarded, webhook_status=status)
    with open(ALERT_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(alert, ensure_ascii=False) + "\n")
    return alert


@app.get("/api/click/alerts")
def click_alerts(limit: int = 50):
    if not os.path.exists(ALERT_LOG):
        return dict(items=[])
    with open(ALERT_LOG, encoding="utf-8") as f:
        lines = f.readlines()[-limit:]
    return dict(items=[json.loads(x) for x in reversed(lines) if x.strip()])


@app.post("/api/click/mock")
async def click_mock(req: Request):
    """Учебный приёмник вебхука «системы Click» для демо: CLICK_WEBHOOK_URL=http://localhost:8000/api/click/mock"""
    body = await req.json()
    return {"received": True, "alert_id": body.get("alert_id"), "status": "queued_for_client_push"}
