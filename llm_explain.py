"""Объяснение операции через LLM (любой OpenAI-совместимый API) с офлайн-fallback на правила.

env: LLM_API_KEY, LLM_BASE_URL (опц.), LLM_MODEL (по умолчанию gpt-4o-mini)
"""
import json
import os

LEVELS = ["Лёгкий", "Простой", "Подозрительный"]
MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")

SYSTEM = """Ты — аналитик антифрода платёжной системы в Узбекистане (суммы в сумах).
Тебе дают признаки одной операции, сработавшие поведенческие правила и короткую историю клиента.
Оцени риск и объясни его простыми словами для оператора и клиента.
Уровни: «Лёгкий» (обычная операция), «Простой» (стоит уточнить у клиента), «Подозрительный» (похоже на мошенничество, блокировать).
Ответь СТРОГО JSON: {"level": "<Лёгкий|Простой|Подозрительный>", "explanation": "<1–2 фразы по-русски, с конкретными цифрами>",
"upgrade_reason": "<если твой уровень выше уровня правил — конкретная причина, иначе пустая строка>",
"scheme": "<короткое название схемы или пусто>"}
Не выдумывай факты, которых нет во входных данных."""


def configured():
    return bool(os.environ.get("LLM_API_KEY"))


def _client(async_=False):
    from openai import AsyncOpenAI, OpenAI
    kw = dict(api_key=os.environ["LLM_API_KEY"], timeout=30, max_retries=0)
    if os.environ.get("LLM_BASE_URL"):
        kw["base_url"] = os.environ["LLM_BASE_URL"]
    return AsyncOpenAI(**kw) if async_ else OpenAI(**kw)


def _f(x, nd=0):
    try:
        return f"{float(x):,.{nd}f}".replace(",", " ")
    except (TypeError, ValueError):
        return str(x)


def build_prompt(row, history=None):
    """row: dict из scored_stageN.csv; history: список dict прошлых операций клиента (опц.)."""
    cp = row.get("merchant_id") if row.get("type") == "payment" else row.get("recipient_id")
    lines = [
        f"Операция {row['transaction_id']} {row['timestamp']}: {row['type']} {row['status']}, сумма {_f(row['amount'])} сум, контрагент {cp}, категория {row.get('category')}",
        f"Норма клиента (медиана): {_f(row['cli_med'])} сум; сумма выше нормы в {_f(row['ratio'], 1)}×",
        f"Новый контрагент: {bool(row.get('new_cp'))}; ночь: {bool(row.get('night'))}; операций клиента за час: {_f(row.get('sess_n'))}; "
        f"новых получателей за 6 ч: {_f(row.get('new6h'))}; расстояние от «дома»: {_f(row.get('geo_km'))} км; "
        f"доля быстро пересылаемых денег у получателя: {_f(row.get('rcp_fast_fwd'), 2)}",
        f"Сработавшие правила: {row.get('reasons') or 'нет'}; балл {row.get('score')}; уровень по правилам: {row.get('risk')}",
        f"Объяснение правил: {row.get('explain')}",
    ]
    if history:
        lines.append("Последние операции клиента:")
        for h in history[-6:]:
            lines.append(f"  {h['timestamp']} {h['type']} {_f(h['amount'])} сум -> {h.get('merchant_id') or h.get('recipient_id')} [{h.get('risk')}]")
    return "\n".join(lines)


def parse(text, rule_level):
    try:
        s = text[text.index("{"): text.rindex("}") + 1]
        d = json.loads(s)
    except (ValueError, json.JSONDecodeError):
        return None
    lvl = d.get("level")
    if lvl not in LEVELS:
        lvl = rule_level
    return dict(llm_level=lvl, llm_explanation=str(d.get("explanation", "")).strip(),
                upgrade_reason=str(d.get("upgrade_reason", "")).strip(), scheme=str(d.get("scheme", "")).strip())


def merge_level(rule_level, llm):
    """Итоговый уровень = max(правила, LLM), но LLM может только ПОВЫШАТЬ и только с явной причиной.
    is_fraud при этом не меняется — он определяется правилами (F2 воспроизводим без сети)."""
    if llm and LEVELS.index(llm["llm_level"]) > LEVELS.index(rule_level) and llm.get("upgrade_reason"):
        return llm["llm_level"]
    return rule_level


def fallback(row):
    return dict(llm_level=row["risk"], llm_explanation=row.get("explain", ""), upgrade_reason="", scheme="", source="rules")


def explain(row, history=None):
    """Синхронный вызов для одной операции (дашборд). Никогда не бросает исключение."""
    if not configured():
        return fallback(row)
    try:
        r = _client().chat.completions.create(
            model=MODEL, temperature=0.1, max_tokens=250, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_prompt(row, history)}])
        p = parse(r.choices[0].message.content, row["risk"])
        if p:
            p["source"] = "llm"
            return p
    except Exception as e:  # сеть, лимиты, ключ — всегда деградируем к правилам
        print("LLM error:", type(e).__name__, e)
    return fallback(row)
