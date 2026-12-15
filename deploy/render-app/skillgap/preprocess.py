"""Data preparation (CRISP-DM phase 3).

Turns the raw Techsalerator "Job Posting.csv" into a clean, entry-level,
English-only matching pool, and records how many rows every step removed so
the row-count flow can be reported in the FYP (Chapter 4.3).

Usage:
    python -m skillgap.preprocess [path/to/Job Posting.csv]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from collections import Counter

from . import PROCESSED_DATA, RAW_DATA, REPORTS_DIR, SKILL_SEP
from .skills import (ALIASES, MIN_KEYWORD_FREQ_FOR_EXTRACTION, NOISE_KEYWORDS,
                     NOT_FROM_DESCRIPTION, curated_skills)
from .text import SkillExtractor, normalise_skill, parse_keywords, strip_boilerplate

# Raw column names exactly as published on Kaggle.
COL_TITLE = "Job Opening Title"
COL_URL = "Job Opening URL"
COL_DOMAIN = "Website Domain"
COL_LOCATION = "Location"
COL_CATEGORY = "Category"
COL_SENIORITY = "Seniority"
COL_KEYWORDS = "Keywords"
COL_DESCRIPTION = "Description"
COL_LANGUAGE = "Job Language"
COL_ONET_CODE = "O*NET Code"
COL_ONET_FAMILY = "O*NET Family"
COL_ONET_OCCUPATION = "O*NET Occupation Name"

REQUIRED_COLUMNS = [COL_TITLE, COL_KEYWORDS, COL_LANGUAGE, COL_SENIORITY]

# Seniority levels kept for a fresh-graduate audience.
ENTRY_LEVEL_SENIORITY = {"non_manager"}

# Postings whose keyword count lies beyond Q3 + k*IQR are treated as outliers.
IQR_MULTIPLIER = 3.0


def is_english(language) -> bool:
    lang = str(language).strip().lower()
    return lang in {"en", "english"} or lang.startswith(("en-", "en_"))


def load_raw(path: Path) -> pd.DataFrame:
    # The Kaggle download is Mac Roman encoded, not UTF-8 (e.g. byte 0xD0 is
    # an en dash); UTF-8 is still tried first in case a re-saved copy is used.
    try:
        df = pd.read_csv(path, low_memory=False, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(path, low_memory=False, encoding="mac_roman")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing expected columns: {missing}")
    return df


def keyword_outlier_bounds(counts: pd.Series, k: float = IQR_MULTIPLIER):
    """Only the upper tail is trimmed: every posting already has >= 1 keyword,
    and short keyword lists are legitimate. With IQR = 0 no fence is defined."""
    q1, q3 = counts.quantile([0.25, 0.75])
    iqr = q3 - q1
    return 1, (q3 + k * iqr) if iqr > 0 else float("inf")


def run_pipeline(raw: pd.DataFrame, iqr_k: float = IQR_MULTIPLIER):
    """Return (clean_df, log_df). Each log row is one preparation step."""
    log = []

    def record(step, before, after, note):
        log.append({"step": step, "rows_before": before, "rows_after": after,
                    "rows_removed": before - after, "note": note})

    df = raw.copy()
    record("Load raw dataset", len(df), len(df), f"{df.shape[1]} columns")

    # 1. Missing values: Keywords cannot be imputed without inventing skills.
    df["skills_list"] = df[COL_KEYWORDS].map(parse_keywords)
    before = len(df)
    df = df[df["skills_list"].str.len() > 0]
    record("Remove missing / empty Keywords", before, len(df),
           "Imputation would invent skills")

    # 1b. Noise: tags that are not skills (platform / company names, "growth").
    df["skills_list"] = df["skills_list"].map(
        lambda skills: [s for s in skills if s not in NOISE_KEYWORDS])
    before = len(df)
    df = df[df["skills_list"].str.len() > 0]
    record("Remove non-skill keyword tags", before, len(df),
           f"{len(NOISE_KEYWORDS)} noise tags removed; postings left with none dropped")

    # 2. Language filter: TF-IDF vocabularies must share one language.
    before = len(df)
    df = df[df[COL_LANGUAGE].map(is_english)]
    record("Keep English-language postings", before, len(df),
           "TF-IDF terms are only comparable within one language")

    # 3. Entry-level filter for the fresh-graduate target user.
    before = len(df)
    df = df[df[COL_SENIORITY].astype(str).str.strip().str.lower()
            .isin(ENTRY_LEVEL_SENIORITY)]
    record("Keep non-manager (entry-level) postings", before, len(df),
           f"Seniority in {sorted(ENTRY_LEVEL_SENIORITY)}")

    # 4. Duplicates: same URL, then same title with the same skill set
    #    (the same job re-posted on several regional sites).
    before = len(df)
    if COL_URL in df.columns:
        df = df.drop_duplicates(subset=[COL_URL])
    df["_title_norm"] = df[COL_TITLE].map(normalise_skill)
    df["_skills_key"] = df["skills_list"].map(lambda s: tuple(sorted(s)))
    df = df.drop_duplicates(subset=["_title_norm", "_skills_key"])
    record("Remove duplicate postings", before, len(df),
           "Duplicate URL, or identical title + skill set")

    # 5. Outliers: postings with an extreme number of keywords.
    df["keyword_count"] = df["skills_list"].str.len()
    low, high = keyword_outlier_bounds(df["keyword_count"], iqr_k)
    before = len(df)
    df = df[df["keyword_count"].between(low, high)]
    record("Remove keyword-count outliers", before, len(df),
           f"IQR rule (k={iqr_k}): keep {low:.0f} to {high:g} keywords")

    # 6. Enrichment: extract known skill phrases from the job-related parts
    #    of the Description (boilerplate sections removed first).
    vocabulary = build_extraction_vocabulary(df["skills_list"])
    extractor = SkillExtractor(vocabulary)
    descriptions = df.get(COL_DESCRIPTION, pd.Series("", index=df.index))
    df["description_skills"] = descriptions.map(strip_boilerplate).map(extractor.extract)
    df["enriched_skills"] = [
        list(dict.fromkeys(k + d))
        for k, d in zip(df["skills_list"], df["description_skills"])
    ]
    record("Extract skills from Description", len(df), len(df),
           f"{len(vocabulary)}-phrase dictionary; mean skills per posting "
           f"{df['keyword_count'].mean():.1f} -> {df['enriched_skills'].str.len().mean():.1f}")

    clean = pd.DataFrame({
        "job_id": range(len(df)),
        "title": df[COL_TITLE].astype(str).str.strip().values,
        "company": df.get(COL_DOMAIN, pd.Series("", index=df.index)).fillna("").values,
        "location": df.get(COL_LOCATION, pd.Series("", index=df.index)).fillna("").values,
        "category": df.get(COL_CATEGORY, pd.Series("", index=df.index)).fillna("").values,
        "onet_code": df.get(COL_ONET_CODE, pd.Series("", index=df.index)).fillna("").values,
        "onet_family": df.get(COL_ONET_FAMILY, pd.Series("", index=df.index)).fillna("Unclassified").values,
        "onet_occupation": df.get(COL_ONET_OCCUPATION, pd.Series("", index=df.index)).fillna("").values,
        "url": df.get(COL_URL, pd.Series("", index=df.index)).fillna("").values,
        "description": df.get(COL_DESCRIPTION, pd.Series("", index=df.index))
                         .fillna("").astype(str).str.slice(0, 600).values,
        "keyword_count": df["keyword_count"].values,
        "enriched_count": df["enriched_skills"].str.len().values,
        "skills_keywords": df["skills_list"].map(SKILL_SEP.join).values,
        "skills_description": df["description_skills"].map(SKILL_SEP.join).values,
        "skills_enriched": df["enriched_skills"].map(SKILL_SEP.join).values,
    })
    record("Final matching pool", len(clean), len(clean), "")
    return clean, pd.DataFrame(log)


def build_extraction_vocabulary(keyword_lists) -> set[str]:
    """Curated graduate skills + Keywords skills common enough to trust,
    plus multi-character alias spellings (normalised back on extraction)."""
    freq = Counter(s for skills in keyword_lists for s in skills)
    from_keywords = {s for s, c in freq.items() if c >= MIN_KEYWORD_FREQ_FOR_EXTRACTION}
    aliases = {a for a in ALIASES if len(a) > 3}
    vocab = curated_skills() | from_keywords | aliases
    return {v for v in vocab if v not in NOT_FROM_DESCRIPTION and v not in NOISE_KEYWORDS}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("raw_csv", nargs="?", default=str(RAW_DATA))
    parser.add_argument("--iqr-k", type=float, default=IQR_MULTIPLIER)
    args = parser.parse_args(argv)

    raw_path = Path(args.raw_csv)
    if not raw_path.exists():
        sys.exit(f"Raw dataset not found at {raw_path}.\n"
                 f"Download 'Job Posting.csv' from Kaggle into {RAW_DATA.parent}.")

    clean, log = run_pipeline(load_raw(raw_path), args.iqr_k)

    PROCESSED_DATA.parent.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    clean.to_csv(PROCESSED_DATA, index=False)
    log.to_csv(REPORTS_DIR / "preprocessing_log.csv", index=False)

    # Extraction dictionary, for the report appendix.
    curated = curated_skills()
    vocab = build_extraction_vocabulary(
        clean["skills_keywords"].str.split(SKILL_SEP, regex=False))
    pd.DataFrame({
        "phrase": sorted(vocab),
        "canonical_skill": [normalise_skill(v) for v in sorted(vocab)],
        "source": ["curated" if v in curated else "alias" if v in ALIASES else "keywords"
                   for v in sorted(vocab)],
    }).to_csv(REPORTS_DIR / "skill_extraction_dictionary.csv", index=False)

    print(log.to_string(index=False))
    print(f"\nSaved {len(clean)} postings to {PROCESSED_DATA}")


if __name__ == "__main__":
    main()
