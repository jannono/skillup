"""Skill Gap Recommendation System: TF-IDF + Cosine Similarity job matching."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA = PROJECT_ROOT / "data" / "raw" / "Job Posting.csv"
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed" / "jobs_clean.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
EVAL_DIR = PROJECT_ROOT / "data" / "eval"
OPPORTUNITIES = PROJECT_ROOT / "data" / "opportunities.csv"

# Separator used to store a posting's skill list in a single CSV cell.
SKILL_SEP = " | "
