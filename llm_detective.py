"""LLM-«детектив»: читает жалобы + признаки их операций + каталог правил и предлагает гипотезы НОВЫХ правил.
Каждая гипотеза — безопасное выражение над признаками; мы сразу проверяем её на данных:
сколько операций она помечает и сколько жалоб покрывает (есть ли совпадение в окне жалобы [дата−4 дня; дата+1 день]).
Работает поверх выходов ядра antifraud_core (через core_adapter).

    python llm_detective.py --stage 1 [--out .]
Без LLM_API_KEY — офлайн-детектив: ищет признаки, которые у операций из жалоб встречаются
в разы чаще, чем в среднем (lift), и предлагает их комбинации.
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd

import core_adapter as A
import llm_explain as L

FEATS = {  # что доступно гипотезам (колонки scored_stageN.csv + производные)
    "amount": "сумма, сум", "ratio": "сумма / медиана клиента", "cli_med": "медиана клиента",
    "new_cp": "новый контрагент (0/1)", "night": "ночь 0–6 ч (0/1)", "sess_n": "операций клиента за последний час",
    "new6h": "новых получателей p2p за 6 ч", "geo_km": "км от «дома» клиента", "rcp_fast_fwd": "доля быстро пересылаемых денег у получателя",
    "is_p2p": "перевод (0/1)", "is_pay": "оплата (0/1)", "failed": "отказ (0/1)", "online": "онлайн-мерчант (0/1)", "hour": "час суток",
    "rcp_mule": "получатель — дроп (0/1/2 уровень)", "snd_mule": "отправитель — дроп (0/1/2)", "m_scam": "мерчант — скам-магазин (0/1)",
    "m_cashout": "мерчант обнала (0/1)",
}
SAFE = re.compile(r"^[\sA-Za-z_0-9\.\(\)<>=!&|~+\-*/]+$")


def frame(out, stage):
    s = A.load_scored(out, stage)
    s["is_p2p"] = (s.type == "p2p").astype(int)
    s["is_pay"] = (s.type == "payment").astype(int)
    s["failed"] = (s.status != "success").astype(int)
    s["online"] = ((s.type == "payment") & s.latitude.isna()).astype(int)
    s["hour"] = pd.to_datetime(s.timestamp).dt.hour
    for c in ("new_cp", "night"):
        s[c] = s[c].astype(str).str.lower().isin(["true", "1"]).astype(int)
    return s


def evaluate(s, windows, expr):
    """Безопасная проверка выражения: только имена признаков, числа и операторы."""
    names = set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", expr)) - {"and", "or", "not"}
    if not SAFE.match(expr) or not names <= set(FEATS):
        return dict(ok=False, error=f"недопустимые имена: {sorted(names - set(FEATS))}")
    try:
        m = s.eval(expr.replace("&&", "&").replace("||", "|"), engine="python").astype(bool)
    except Exception as e:
        return dict(ok=False, error=str(e)[:120])
    hit_ids = set(s.transaction_id[m])
    return dict(ok=True, flags=int(m.sum()), rate=round(float(m.mean()), 5),
                complaints_hit=sum(1 for w in windows if hit_ids & set(w["window_tx"])), complaints_total=len(windows),
                new_vs_rules=int((m & (s.is_fraud == 0)).sum()))


def offline_hypotheses(s, comp):
    bools = {"ночь": s.night == 1, "новый контрагент": s.new_cp == 1, "сумма ≥5× нормы": s.ratio >= 5, "сумма ≥20× нормы": s.ratio >= 20,
             "≥3 операций за час": s.sess_n >= 3, "≥2 новых получателя за 6 ч": s.new6h >= 2, ">150 км от дома": s.geo_km > 150,
             "онлайн": s.online == 1, "перевод": s.is_p2p == 1, "отказ": s.failed == 1, "получатель пересылает ≥70%": s.rcp_fast_fwd >= 0.7}
    expr = {"ночь": "night == 1", "новый контрагент": "new_cp == 1", "сумма ≥5× нормы": "ratio >= 5", "сумма ≥20× нормы": "ratio >= 20",
            "≥3 операций за час": "sess_n >= 3", "≥2 новых получателя за 6 ч": "new6h >= 2", ">150 км от дома": "geo_km > 150",
            "онлайн": "online == 1", "перевод": "is_p2p == 1", "отказ": "failed == 1", "получатель пересылает ≥70%": "rcp_fast_fwd >= 0.7"}
    c = s.transaction_id.isin(comp)
    lift = {k: (v[c].mean() + 1e-9) / (v.mean() + 1e-9) for k, v in bools.items() if v[c].mean() >= 0.3}
    top = sorted(lift, key=lift.get, reverse=True)[:5]
    hyps = []
    for i, a in enumerate(top):
        for b in top[i + 1:]:
            if expr[a].split()[0] == expr[b].split()[0]:
                continue  # пара по одному и тому же признаку бессмысленна
            hyps.append(dict(name=f"{a} + {b}", description=f"У операций из жалоб «{a}» встречается в {lift[a]:.0f}× чаще нормы, «{b}» — в {lift[b]:.0f}×.",
                             expression=f"({expr[a]}) & ({expr[b]})", rationale="офлайн-детектив: перебор пар признаков с максимальным lift"))
    return hyps[:6]


def llm_hypotheses(s, comp, complaints_text):
    cs = s[s.transaction_id.isin(comp)]
    cols = ["transaction_id", "timestamp", "type", "status", "amount", "ratio", "new_cp", "night", "sess_n", "new6h", "geo_km", "rcp_fast_fwd", "reasons"]
    base = s[list(FEATS)[:10]].describe().loc[["mean", "50%"]].round(2).to_string()
    rules = "\n".join(f"- {k}: {v[1]}" for k, v in A.RULES.items())
    prompt = f"""Жалобы клиентов:
{complaints_text}

Операции жалующихся клиентов в окне жалобы (признаки и сработавшие правила):
{cs[cols].to_string(index=False)[:6000]}

Средние по всем операциям:
{base}

Уже есть правила:
{rules}

Доступные признаки: {json.dumps(FEATS, ensure_ascii=False)}

Предложи 3–5 НОВЫХ поведенческих правил, которых нет в списке, для схем, которые могут появиться в новых данных.
Каждое правило — выражение pandas.eval над признаками (только имена признаков, числа, & | ~ ( ) < > == ...).
Верни JSON: {{"hypotheses": [{{"name": "...", "description": "что за схема (1 фраза)", "expression": "...", "rationale": "почему"}}]}}"""
    r = L._client().chat.completions.create(model=L.MODEL, temperature=0.4, max_tokens=900, response_format={"type": "json_object"},
                                            messages=[{"role": "system", "content": "Ты — эксперт по платёжному мошенничеству и аналитик данных."},
                                                      {"role": "user", "content": prompt}])
    return json.loads(r.choices[0].message.content).get("hypotheses", [])


def main(stage=1, out=None):
    out = A.find_root(out)
    s = frame(out, stage)
    windows = A.complaint_windows(s, out, stage)
    comp = sorted({t for w in windows for t in w["window_tx"]})
    cp = A.complaints_path(out, stage)
    ctext = pd.read_csv(cp, dtype=str).fillna("").to_string(index=False)[:4000] if cp else "(жалоб нет)"
    source = "offline"
    hyps = []
    if L.configured():
        try:
            hyps, source = llm_hypotheses(s, comp, ctext), "llm"
        except Exception as e:
            print("LLM detective error:", type(e).__name__, e)
    if not hyps:
        hyps = offline_hypotheses(s, comp)
    for h in hyps:
        h["check"] = evaluate(s, windows, str(h.get("expression", "")))
    res = dict(stage=stage, source=source, model=L.MODEL if source == "llm" else None, hypotheses=hyps)
    path = os.path.join(out, f"detective_stage{stage}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))
    print(f"[detective] {source}: {len(hyps)} гипотез -> {path}")
    for h in hyps:
        c = h["check"]
        print(f"  • {h.get('name')}: {h.get('expression')} -> " + (f"флагов {c['flags']} ({c['rate']:.2%}), жалобы {c['complaints_hit']}/{c['complaints_total']}" if c["ok"] else c["error"]))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    main(a.stage, a.out)
