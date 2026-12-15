"""Assemble the folder to put on GitHub and deploy on Render.

    python deploy/build_space.py

Creates deploy/render-app/ with only what the website needs: no raw dataset,
no local database (so nobody's saved profiles go online), no tests or .venv.
"""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "deploy" / "render-app"

COPY = [
    "webapp",
    "skillgap",
    "data/processed/jobs_clean.csv",
    "data/eval/judgments.csv",
    "data/eval/test_profiles.csv",
    "data/opportunities.csv",
    "reports/preprocessing_log.csv",
]
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "dashboard.py")   # dashboard.py needs Streamlit


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for rel in COPY:
        src, dst = ROOT / rel, OUT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=SKIP)
        else:
            shutil.copy2(src, dst)
    here = ROOT / "deploy"
    shutil.copy2(here / "Dockerfile", OUT / "Dockerfile")
    shutil.copy2(here / "requirements.txt", OUT / "requirements.txt")
    shutil.copy2(here / "render.yaml", OUT / "render.yaml")
    shutil.copy2(here / "REPO_README.md", OUT / "README.md")
    (OUT / ".gitignore").write_text("__pycache__/\n*.pyc\ndata/app.db\n.venv/\n", encoding="utf-8")

    files = [p for p in OUT.rglob("*") if p.is_file()]
    size = sum(p.stat().st_size for p in files) / 1e6
    print(f"Ready: {OUT}  ({len(files)} files, {size:.1f} MB)")


if __name__ == "__main__":
    main()
