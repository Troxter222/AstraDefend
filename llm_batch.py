"""Батч-разбор всех «Подозрительных» и «Простых» операций через LLM.

    python llm_batch.py --stage 2 [--out .] [--limit 0] [--concurrency 20]
Читает выходы ядра (scored_stageN.csv) через core_adapter.

- асинхронно, ≤ --concurrency параллельных запросов, ретраи с экспоненциальной паузой;
- кэш llm_cache.jsonl по (transaction_id, model) — повторный запуск не тратит деньги;
- без LLM_API_KEY или при ошибке — объяснение из правил (source=rules);
- результат: llm_stage<N>.csv (transaction_id, rule_level, llm_level, final_level, llm_explanation, upgrade_reason, scheme, source).
is_fraud в сабмите НЕ меняется: LLM влияет только на уровень/объяснение для оператора.
"""
import argparse
import asyncio
import json
import os
import random
import time

import pandas as pd

import core_adapter as A
import llm_explain as L

CACHE = "llm_cache.jsonl"


def load_cache(path=CACHE):
    c = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    c[(d["transaction_id"], d["model"])] = d
                except (json.JSONDecodeError, KeyError):
                    pass
    return c


async def one(client, sem, row, hist, retries=4):
    async with sem:
        for i in range(retries):
            try:
                r = await client.chat.completions.create(
                    model=L.MODEL, temperature=0.1, max_tokens=250, response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": L.SYSTEM}, {"role": "user", "content": L.build_prompt(row, hist)}])
                p = L.parse(r.choices[0].message.content, row["risk"])
                if p:
                    p["source"] = "llm"
                    return p
            except Exception as e:
                if i == retries - 1:
                    print("  fail", row["transaction_id"], type(e).__name__)
            await asyncio.sleep(min(20, 2 ** i + random.random()))
    return None


async def run_async(todo, hist_of, concurrency, cache_path):
    client = L._client(async_=True)
    sem = asyncio.Semaphore(concurrency)
    out = {}

    async def job(r):
        return r, await one(client, sem, r, hist_of(r))

    with open(cache_path, "a", encoding="utf-8") as f:
        for n, fut in enumerate(asyncio.as_completed([job(r) for r in todo]), 1):
            r, p = await fut
            if p:  # пишем в кэш сразу — падение посередине не теряет оплаченные ответы
                rec = dict(transaction_id=r["transaction_id"], model=L.MODEL, **p)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                out[r["transaction_id"]] = rec
            if n % 50 == 0:
                print(f"  {n}/{len(todo)}")
    return out


def main(stage=2, out=None, limit=0, concurrency=20, cache_path=CACHE):
    t0 = time.time()
    out = A.find_root(out)
    s = A.load_scored(out, stage)  # выходы ядра antifraud_core через адаптер
    s = s.sort_values("timestamp")
    sel = s[s.risk.isin(L.LEVELS[1:])].sort_values("score", ascending=False)
    if limit:
        sel = sel.head(limit)
    rows = sel.to_dict("records")
    by_client = {c: g for c, g in s.groupby("client_id")}

    def hist_of(r):
        g = by_client[r["client_id"]]
        return g[g.timestamp < r["timestamp"]].tail(6).to_dict("records")

    cache = load_cache(cache_path)
    todo = [r for r in rows if (r["transaction_id"], L.MODEL) not in cache]
    print(f"[llm] к разбору {len(rows)}, в кэше {len(rows) - len(todo)}, новых запросов {len(todo)}; LLM {'ON ' + L.MODEL if L.configured() else 'OFF -> fallback'}")
    if todo and L.configured():
        cache.update({(k, L.MODEL): v for k, v in asyncio.run(run_async(todo, hist_of, concurrency, cache_path)).items()})

    res = []
    for r in rows:
        p = cache.get((r["transaction_id"], L.MODEL)) or L.fallback(r)
        res.append(dict(transaction_id=r["transaction_id"], rule_level=r["risk"], llm_level=p["llm_level"],
                        final_level=L.merge_level(r["risk"], p), llm_explanation=p["llm_explanation"],
                        upgrade_reason=p.get("upgrade_reason", ""), scheme=p.get("scheme", ""), source=p.get("source", "llm")))
    df = pd.DataFrame(res, columns=["transaction_id", "rule_level", "llm_level", "final_level", "llm_explanation", "upgrade_reason", "scheme", "source"])
    path = os.path.join(out, f"llm_stage{stage}.csv")
    df.to_csv(path, index=False)
    up = (df.final_level != df.rule_level).sum()
    agree = (df.llm_level == df.rule_level).mean() if len(df) else 0
    print(f"[llm] -> {path}: {len(df)} строк, источник {df.source.value_counts().to_dict()}, LLM повысил уровень {up}, "
          f"согласие с правилами {agree:.0%}, {time.time() - t0:.0f}s")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=2)
    ap.add_argument("--out", default=None, help="корень с выходами ядра (по умолчанию . или demo)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=20)
    a = ap.parse_args()
    main(a.stage, a.out, a.limit, a.concurrency)
