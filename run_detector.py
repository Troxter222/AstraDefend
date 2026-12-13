"""Запуск детектора команды (antifraud_core.py) — единственного источника is_fraud.
Обёртка только выбирает корень данных; логику ядра не меняет.

    python run_detector.py --stage 1 --team alpha [--root .] [--off rule1,rule2]
Корень: ./data/stageN (настоящие данные), иначе demo/data/stageN (демо, python gen_demo_data.py).
Выходы ядра кладутся в корень: team_<team>_stage<N>.csv, scored_stage<N>.csv, mules_stage<N>.csv, merchants_profile_stage<N>.csv
"""
import argparse
import os
import sys
import time

import antifraud_core as core


def find_root(root=None):
    if root:
        return root
    if os.path.exists(os.path.join("data", "stage1", "transactions.csv")):
        return "."
    if os.path.exists(os.path.join("demo", "data", "stage1", "transactions.csv")):
        print("! data/stage1 не найден — запускаю на ДЕМО-данных demo/ (это не результат для сдачи)", file=sys.stderr)
        return "demo"
    raise SystemExit("Нет данных: положите CSV в data/stage1/ (или python gen_demo_data.py для демо)")


def main(stage=1, team="alpha", root=None, off=()):
    root = find_root(root)
    core.OFF.clear()
    core.OFF.update(off)
    t0 = time.time()
    F, out = core.run(stage, team, root)
    n, k = len(out), int(out.is_fraud.sum())
    print(F.loc[F.transaction_id.isin(out.transaction_id), "risk"].value_counts().to_string())
    print(f"[core stage {stage}] root={root} операций {n}, помечено {k} ({k / max(n, 1):.2%}), {time.time() - t0:.1f}s "
          f"-> {os.path.join(root, f'team_{team}_stage{stage}.csv')}")
    return root, F, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--team", default="alpha")
    ap.add_argument("--root", default=None)
    ap.add_argument("--off", default="")
    a = ap.parse_args()
    main(a.stage, a.team, a.root, [x for x in a.off.split(",") if x])
