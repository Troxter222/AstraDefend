"""Финальный архив для сдачи:  python make_zip.py --team alpha --stage 2"""
import argparse
import os
import zipfile

FILES = ["antifraud.py", "llm_explain.py", "llm_batch.py", "llm_detective.py", "server.py", "app.py", "gen_demo_data.py",
         "make_fake_stage2.py", "make_zip.py", "solution.ipynb", "requirements.txt", "run_all.sh", "run_all.ps1", "README.md", "PITCH.md",
         "web/index.html", "tests/test_complaints.py", "tests/test_stage2.py", "tests/test_llm.py", "tests/test_server.py"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", default="alpha")
    ap.add_argument("--stage", type=int, default=2)
    a = ap.parse_args()
    sub = f"team_{a.team}_stage{a.stage}.csv"
    extra = [sub, f"llm_stage{a.stage}.csv", "detective_stage1.json"]
    if not os.path.exists(sub):
        raise SystemExit(f"Нет {sub}: сначала python antifraud.py --stage {a.stage} --team {a.team}")
    name = f"team_{a.team}_AstraDefend.zip"
    with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES + extra:
            if os.path.exists(f):
                z.write(f)
            else:
                print("  пропущен:", f)
    print(f"-> {name} ({os.path.getsize(name) // 1024} КБ)")
