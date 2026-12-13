"""Запасной дашборд на Streamlit (если веб-интерфейс недоступен):  streamlit run app.py"""
import glob
import json
import os
import re
from datetime import datetime

import pandas as pd
import streamlit as st

import antifraud as af
import llm_explain as L

st.set_page_config(page_title="AstraDefend", page_icon="🛡️", layout="wide")
OUT = os.environ.get("AF_OUT", ".")
stages = sorted(int(re.findall(r"\d+", os.path.basename(p))[0]) for p in glob.glob(os.path.join(OUT, "scored_stage*.csv")))
if not stages:
    st.error("Нет scored_stage*.csv — запустите: python antifraud.py --stage 1")
    st.stop()
stage = st.sidebar.selectbox("Этап", stages, index=len(stages) - 1)


@st.cache_data
def load(stage):
    s = pd.read_csv(os.path.join(OUT, f"scored_stage{stage}.csv"), dtype={"transaction_id": str, "client_id": str})
    s["reasons"] = s.reasons.fillna("")
    p = os.path.join(OUT, f"llm_stage{stage}.csv")
    if os.path.exists(p):
        s = s.merge(pd.read_csv(p, dtype=str)[["transaction_id", "final_level", "llm_explanation"]], on="transaction_id", how="left")
    return s


s = load(stage)
st.title("🛡️ AstraDefend — антифрод с ИИ")
c = st.columns(5)
c[0].metric("Операций", f"{len(s):,}".replace(",", " "))
c[1].metric("Подозрительных", int(s.is_fraud.sum()), f"{s.is_fraud.mean():.2%}")
c[2].metric("Простых", int((s.risk == "Простой").sum()))
c[3].metric("Сумма под угрозой, млн", f"{s[s.is_fraud == 1].amount.sum() / 1e6:,.0f}".replace(",", " "))
c[4].metric("ИИ", L.MODEL if L.configured() else "правила (fallback)")

t1, t2, t3 = st.tabs(["Подозрительные", "Разбор операции", "Правила"])
with t1:
    risk = st.multiselect("Уровень", ["Подозрительный", "Простой", "Лёгкий"], ["Подозрительный"])
    v = s[s.risk.isin(risk)].sort_values("score", ascending=False)
    st.dataframe(v[["timestamp", "transaction_id", "client_id", "type", "amount", "ratio", "score", "risk", "reasons", "explain"]].head(1000), width="stretch")
with t2:
    tid = st.text_input("ID операции", v.transaction_id.iloc[0] if len(v) else "")
    r = s[s.transaction_id == tid]
    if len(r):
        r = r.iloc[0]
        st.subheader(f"{r.amount:,.0f} сум · {r.risk} · балл {r.score}".replace(",", " "))
        if st.button("🤖 Объяснить через ИИ"):
            hist = s[(s.client_id == r.client_id) & (s.timestamp < r.timestamp)].tail(6).to_dict("records")
            p = L.explain(r.to_dict(), hist)
            st.info(f"[{p['source']}] {p['llm_level']}: {p['llm_explanation']}")
        else:
            st.info(r.get("llm_explanation") if isinstance(r.get("llm_explanation"), str) and r.get("llm_explanation") else r.explain)
        if st.button("📣 Оповестить Click"):
            alert = dict(created_at=datetime.now().isoformat(timespec="seconds"), action="notify", transaction_id=tid, client_id=r.client_id,
                         amount=float(r.amount), level=r.risk, explanation=r.explain, source="AstraDefend/streamlit")
            if os.environ.get("CLICK_WEBHOOK_URL"):
                import httpx
                try:
                    alert["webhook_status"] = httpx.post(os.environ["CLICK_WEBHOOK_URL"], json=alert, timeout=3).status_code
                except Exception as e:
                    alert["webhook_status"] = f"error: {type(e).__name__}"
            with open(os.path.join(OUT, "click_alerts_log.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(alert, ensure_ascii=False) + "\n")
            st.success("Оповещение отправлено")
        st.dataframe(s[s.client_id == r.client_id][["timestamp", "type", "amount", "merchant_id", "recipient_id", "risk", "reasons"]], width="stretch")
with t3:
    st.table(pd.DataFrame([dict(правило=k, баллы=v[0], описание=v[1], срабатываний=int(s.reasons.str.contains(rf"\b{k}\b").sum())) for k, v in af.RULES.items()]))
