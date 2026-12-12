"""Aggregate skill-demand analysis for career counsellors and policymakers.

All functions take the processed jobs table and the name of the skills column
to use ("skills_enriched" by default), and return plain DataFrames.
"""

import pandas as pd

from . import SKILL_SEP

DEFAULT_COLUMN = "skills_enriched"


def explode_skills(jobs: pd.DataFrame, column: str = DEFAULT_COLUMN) -> pd.DataFrame:
    """One row per (posting, skill)."""
    long = jobs[["job_id", "title", "onet_family", "onet_occupation", column]].copy()
    long["skill"] = long[column].fillna("").str.split(SKILL_SEP, regex=False)
    long = long.explode("skill").drop(columns=column)
    return long[long["skill"].fillna("") != ""].reset_index(drop=True)


def filter_families(jobs: pd.DataFrame, families=None) -> pd.DataFrame:
    return jobs[jobs["onet_family"].isin(families)] if families else jobs


def skill_demand(jobs: pd.DataFrame, column: str = DEFAULT_COLUMN, top_n: int | None = 20) -> pd.DataFrame:
    """How many postings ask for each skill, and the share of all postings."""
    long = explode_skills(jobs, column)
    counts = long.groupby("skill")["job_id"].nunique().sort_values(ascending=False)
    out = pd.DataFrame({
        "skill": counts.index,
        "postings": counts.values,
        "share_of_postings": (counts.values / max(len(jobs), 1)).round(3),
    })
    return out.head(top_n) if top_n else out


def family_skill_matrix(jobs: pd.DataFrame, column: str = DEFAULT_COLUMN,
                        top_skills: int = 15, top_families: int = 8) -> pd.DataFrame:
    """Long table of (family, skill, share of that family's postings needing
    the skill) for the most demanded skills and largest families."""
    families = jobs["onet_family"].value_counts().head(top_families).index
    subset = jobs[jobs["onet_family"].isin(families)]
    skills = skill_demand(subset, column, top_skills)["skill"]
    long = explode_skills(subset, column)
    long = long[long["skill"].isin(skills)]
    counts = long.groupby(["onet_family", "skill"])["job_id"].nunique()
    totals = subset["onet_family"].value_counts()
    grid = pd.MultiIndex.from_product([families, skills], names=["onet_family", "skill"])
    counts = counts.reindex(grid, fill_value=0)
    share = counts / counts.index.get_level_values("onet_family").map(totals).to_numpy()
    return share.round(3).rename("share").reset_index()


def co_occurring_skills(jobs: pd.DataFrame, skill: str, column: str = DEFAULT_COLUMN,
                        top_n: int = 15) -> pd.DataFrame:
    """Skills most often required together with `skill`: the share of
    postings needing `skill` that also need each other skill."""
    long = explode_skills(jobs, column)
    with_skill = set(long.loc[long["skill"] == skill, "job_id"])
    if not with_skill:
        return pd.DataFrame(columns=["skill", "postings", "share_with_skill"])
    others = long[long["job_id"].isin(with_skill) & (long["skill"] != skill)]
    counts = others.groupby("skill")["job_id"].nunique().sort_values(ascending=False).head(top_n)
    return pd.DataFrame({
        "skill": counts.index,
        "postings": counts.values,
        "share_with_skill": (counts.values / len(with_skill)).round(3),
    })


def occupations_for_skill(jobs: pd.DataFrame, skill: str, column: str = DEFAULT_COLUMN,
                          top_n: int = 10) -> pd.DataFrame:
    long = explode_skills(jobs, column)
    hits = long[long["skill"] == skill].drop_duplicates("job_id")
    counts = hits["onet_occupation"].replace("", "Unclassified").value_counts().head(top_n)
    return pd.DataFrame({"occupation": counts.index, "postings": counts.values})
