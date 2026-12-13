"""Финальный архив для сдачи:  python make_zip.py --team alpha --stage 2 [--root .]"""
import argparse
import os
import zipfile

FILES = ["antifraud_core.py", "run_detector.py", "core_adapter.py", "anomaly_gate.py", "llm_explain.py", "llm_batch.py", "llm_detective.py",
         "server.py", "app.py", "gen_demo_data.py", "make_fake_stage2.py", "make_zip.py", "solution.ipynb", "requirements.txt",
         "run_all.sh", "run_all.ps1", "README.md", "PITCH.md", "complaints.csv", "web/index.html",
         "tests/test_complaints.py", "tests/test_stage2.py", "tests/test_llm.py", "tests/test_server.py", "tests/test_anomaly_gate.py"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", default="alpha")
    ap.add_argument("--stage", type=int, default=2)
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    sub = os.path.join(a.root, f"team_{a.team}_stage{a.stage}.csv")
    if not os.path.exists(sub):
        raise SystemExit(f"Нет {sub}: сначала python run_detector.py --stage {a.stage} --team {a.team}")
    extra = [(sub, os.path.basename(sub))] + [(os.path.join(a.root, f), f) for f in
                                              (f"llm_stage{a.stage}.csv", f"anomaly_stage{a.stage}.json", "detective_stage1.json")]
    name = f"team_{a.team}_AstraDefend.zip"
    with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
        for src, arc in [(f, f) for f in FILES] + extra:
            if os.path.exists(src):
                z.write(src, arc)
            else:
                print("  пропущен:", src)
    print(f"-> {name} ({os.path.getsize(name) // 1024} КБ)")
