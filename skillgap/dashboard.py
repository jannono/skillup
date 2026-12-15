"""Shared, cached loaders for the Streamlit pages.

Paths are read from the `skillgap` package at call time (not import time) so
tests can point the dashboard at a temporary dataset.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

import skillgap
from skillgap.recommender import SkillGapRecommender


@st.cache_data
def _read_csv(path: str, mtime: float) -> pd.DataFrame:
    # mtime is part of the cache key so re-running the pipeline refreshes data.
    return pd.read_csv(path, keep_default_na=False)


def read_csv(path: Path) -> pd.DataFrame | None:
    path = Path(path)
    return _read_csv(str(path), path.stat().st_mtime) if path.exists() else None


def load_jobs() -> pd.DataFrame:
    jobs = read_csv(skillgap.PROCESSED_DATA)
    if jobs is None:
        st.error("No processed dataset found. Put `Job Posting.csv` in `data/raw/` "
                 "and run `python -m skillgap.preprocess` first.")
        st.stop()
    return jobs


@st.cache_resource
def _model(path: str, mtime: float, technique: str) -> SkillGapRecommender:
    return SkillGapRecommender(_read_csv(path, mtime), technique)


def load_model(technique: str) -> SkillGapRecommender:
    load_jobs()  # stops the page with a message if the dataset is missing
    path = Path(skillgap.PROCESSED_DATA)
    return _model(str(path), path.stat().st_mtime, technique)


def proxy_dataset_note():
    st.caption("Source: Techsalerator job postings (Kaggle), global postings used "
               "as a proxy for the Brunei labour market. Entry-level, English-language "
               "postings only.")
