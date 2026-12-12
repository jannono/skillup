"""Data understanding (CRISP-DM phase 2).

Produces the variable summary and figures for FYP Chapter 4.4:
missing values per column, language distribution, O*NET family distribution,
keyword-count histogram/boxplot (outliers) and the most demanded skills.

Usage:
    python -m skillgap.understanding [path/to/Job Posting.csv]
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from . import FIGURES_DIR, PROCESSED_DATA, RAW_DATA, REPORTS_DIR, SKILL_SEP  # noqa: E402
from .preprocess import (COL_KEYWORDS, COL_LANGUAGE, COL_ONET_FAMILY,  # noqa: E402
                         keyword_outlier_bounds, load_raw)
from .text import parse_keywords  # noqa: E402


def variable_summary(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "non_null": df.notna().sum(),
        "missing": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(1),
        "unique": df.nunique(),
    })


def _save(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=150)
    plt.close(fig)


def plot_missing(df):
    pct = (df.isna().mean() * 100).sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(pct.index, pct.values, color="#4C72B0")
    ax.set_xlabel("Missing values (%)")
    ax.set_title("Missing values per variable (raw dataset)")
    _save(fig, "01_missing_values.png")


def plot_language(df):
    counts = df[COL_LANGUAGE].fillna("missing").value_counts().head(10)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(counts.index.astype(str), counts.values, color="#4C72B0")
    ax.set_ylabel("Postings")
    ax.set_title("Job Language distribution (top 10)")
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=8)
    _save(fig, "02_job_language.png")


def plot_onet_family(df, name, title):
    counts = df[COL_ONET_FAMILY].fillna("Unclassified").value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(counts.index, counts.values, color="#55A868")
    ax.set_xlabel("Postings")
    ax.set_title(title)
    _save(fig, name)


def plot_keyword_counts(counts: pd.Series):
    _, high = keyword_outlier_bounds(counts)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.hist(counts, bins=40, color="#4C72B0")
    if high != float("inf"):
        ax1.axvline(high, color="#C44E52", linestyle="--", label=f"Upper fence = {high:.0f}")
    ax1.set_xlabel("Keywords per posting")
    ax1.set_ylabel("Postings")
    ax1.set_title("Histogram of keyword count")
    ax1.legend()
    ax2.boxplot(counts, orientation="horizontal", whis=3.0)
    ax2.set_xlabel("Keywords per posting")
    ax2.set_title("Boxplot (whiskers at 3 x IQR)")
    _save(fig, "04_keyword_count_outliers.png")


def plot_top_skills(skill_lists, n=25):
    counts = Counter(s for skills in skill_lists for s in skills).most_common(n)
    labels, values = zip(*reversed(counts)) if counts else ((), ())
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(labels, values, color="#8172B2")
    ax.set_xlabel("Postings mentioning the skill")
    ax.set_title(f"Top {n} most demanded skills (clean dataset)")
    _save(fig, "05_top_skills.png")


def plot_skill_counts(clean):
    """Skills per posting before and after Description enrichment."""
    top = int(max(clean["keyword_count"].max(), clean["enriched_count"].quantile(0.99)))
    bins = range(0, top + 2)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(clean["keyword_count"], bins=bins, alpha=0.6, label="Keywords only")
    ax.hist(clean["enriched_count"], bins=bins, alpha=0.6, label="Keywords + Description")
    ax.set_xlabel("Skills per posting")
    ax.set_ylabel("Postings")
    ax.set_title("Skills per posting before and after enrichment")
    ax.legend()
    _save(fig, "07_skills_per_posting_enrichment.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("raw_csv", nargs="?", default=str(RAW_DATA))
    args = parser.parse_args(argv)

    raw_path = Path(args.raw_csv)
    if not raw_path.exists():
        sys.exit(f"Raw dataset not found at {raw_path}.")
    raw = load_raw(raw_path)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = variable_summary(raw)
    summary.to_csv(REPORTS_DIR / "variable_summary.csv")
    print(summary.to_string())

    plot_missing(raw)
    plot_language(raw)
    plot_onet_family(raw, "03_onet_family_raw.png", "O*NET Family distribution (raw)")
    raw_counts = raw[COL_KEYWORDS].map(parse_keywords).str.len()
    plot_keyword_counts(raw_counts[raw_counts > 0])

    if PROCESSED_DATA.exists():
        clean = pd.read_csv(PROCESSED_DATA, keep_default_na=False)
        plot_top_skills(clean["skills_enriched"].str.split(SKILL_SEP, regex=False))
        plot_skill_counts(clean)
        plot_onet_family(clean.rename(columns={"onet_family": COL_ONET_FAMILY}),
                         "06_onet_family_clean.png", "O*NET Family distribution (clean)")
    else:
        print("Run `python -m skillgap.preprocess` first for the clean-data figures.")

    print(f"\nFigures saved to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
