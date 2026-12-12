"""Modelling (CRISP-DM phase 4).

Technique 1 - "keywords":  TF-IDF + Cosine Similarity on the Keywords field only
                           (the design proposed in the IR).
Technique 2 - "enriched":  TF-IDF + Cosine Similarity on Keywords plus skills
                           extracted from the Description text.
Technique 3 - "binary":    unweighted (binary) vectors + Cosine Similarity on
                           the enriched skills: the baseline that shows what
                           TF-IDF weighting adds (cf. Januzaj & Luma, 2022).

Every vector is L2-normalised, so the cosine similarity between a graduate
and a posting is exactly their dot product. That makes each shared skill's
contribution to the score exact: contribution = q_t * d_t.
"""

from collections import Counter
from difflib import get_close_matches

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from . import SKILL_SEP
from .text import parse_user_skills

TECHNIQUES = {
    "enriched": {"label": "TF-IDF, Keywords + Description skills",
                 "column": "skills_enriched", "idf": True},
    "keywords": {"label": "TF-IDF, Keywords only",
                 "column": "skills_keywords", "idf": True},
    "binary": {"label": "Unweighted, Keywords + Description skills",
               "column": "skills_enriched", "idf": False},
}


RESULT_COLUMNS = ["rank", "job_index", "job_id", "title", "company", "location",
                  "onet_family", "onet_occupation", "url", "score", "relevance",
                  "matched_skills", "missing_skills"]


def technique_label(name: str) -> str:
    return TECHNIQUES[name]["label"]

# Lower bound of each relevance band, highest first.
RELEVANCE_BANDS = [
    (0.50, "Strong match"),
    (0.30, "Good match"),
    (0.15, "Moderate match"),
    (0.00, "Weak match"),
]


def relevance_band(score: float) -> str:
    for lower, label in RELEVANCE_BANDS:
        if score >= lower:
            return label
    return RELEVANCE_BANDS[-1][1]


def _skills_as_tokens(doc):
    # Each document is already a list of whole-phrase skills.
    return doc


def split_skills(cell) -> list[str]:
    return [s for s in str(cell).split(SKILL_SEP) if s] if cell else []


class SkillGapRecommender:
    def __init__(self, jobs: pd.DataFrame, technique: str = "enriched"):
        if technique not in TECHNIQUES:
            raise ValueError(f"technique must be one of {list(TECHNIQUES)}")
        self.technique = technique
        spec = TECHNIQUES[technique]
        self.jobs = jobs.reset_index(drop=True)
        self.job_skills = [split_skills(s) for s in self.jobs[spec["column"]].fillna("")]

        # Each skill appears at most once per posting, so term frequency is
        # binary in every technique; they differ only in IDF weighting.
        self.vectorizer = TfidfVectorizer(
            analyzer=_skills_as_tokens,
            use_idf=spec["idf"],
            binary=True,
            norm="l2",
        )
        self.matrix = self.vectorizer.fit_transform(self.job_skills)
        self.vocabulary = self.vectorizer.vocabulary_
        self.skill_frequency = Counter(s for skills in self.job_skills for s in skills)

    # ---- input handling -------------------------------------------------
    def split_known(self, user_skills):
        skills = parse_user_skills(user_skills)
        known = [s for s in skills if s in self.vocabulary]
        unknown = [s for s in skills if s not in self.vocabulary]
        return known, unknown

    def suggest(self, skill: str, n: int = 3) -> list[str]:
        return get_close_matches(skill, list(self.vocabulary), n=n, cutoff=0.75)

    def popular_skills(self, n: int | None = None) -> list[str]:
        return [s for s, _ in self.skill_frequency.most_common(n)]

    def query_vector(self, known_skills):
        return self.vectorizer.transform([known_skills])

    # ---- matching -------------------------------------------------------
    def scores(self, user_skills) -> np.ndarray:
        known, _ = self.split_known(user_skills)
        if not known:
            return np.zeros(len(self.jobs))
        q = self.query_vector(known)
        return (self.matrix @ q.T).toarray().ravel()

    def recommend(self, user_skills, top_n: int = 5, families=None) -> pd.DataFrame:
        """Top-N postings ranked by cosine similarity, with the skill gap
        (set difference: posting skills - graduate skills) for each."""
        known, _ = self.split_known(user_skills)
        user_set = set(known)
        scores = self.scores(known)

        candidates = np.flatnonzero(scores > 0)
        if families:
            allowed = self.jobs["onet_family"].isin(families).to_numpy()
            candidates = candidates[allowed[candidates]]
        # Stable sort so ties keep dataset order and results are reproducible.
        order = candidates[np.argsort(-scores[candidates], kind="stable")][:top_n]

        rows = []
        for rank, i in enumerate(order, start=1):
            job = self.jobs.iloc[i]
            skills = self.job_skills[i]
            rows.append({
                "rank": rank,
                "job_index": int(i),
                "job_id": job.get("job_id", i),
                "title": job["title"],
                "company": job.get("company", ""),
                "location": job.get("location", ""),
                "onet_family": job.get("onet_family", ""),
                "onet_occupation": job.get("onet_occupation", ""),
                "url": job.get("url", ""),
                "score": round(float(scores[i]), 4),
                "relevance": relevance_band(scores[i]),
                "matched_skills": [s for s in skills if s in user_set],
                "missing_skills": [s for s in skills if s not in user_set],
            })
        return pd.DataFrame(rows, columns=RESULT_COLUMNS)

    def skill_gap_summary(self, recommendations: pd.DataFrame, n: int = 15) -> pd.DataFrame:
        """Missing skills aggregated over the Top-N postings: how many of the
        recommended jobs ask for each one, ranked by that count then by the
        skill's distinctiveness (IDF)."""
        if recommendations.empty:
            return pd.DataFrame(columns=["skill", "needed_by_jobs", "share_of_top_n"])
        counts = Counter(s for gap in recommendations["missing_skills"] for s in gap)
        idf = dict(zip(self.vectorizer.get_feature_names_out(),
                       getattr(self.vectorizer, "idf_", np.ones(len(self.vocabulary)))))
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], -idf.get(kv[0], 0)))[:n]
        total = len(recommendations)
        return pd.DataFrame([
            {"skill": s, "needed_by_jobs": c, "share_of_top_n": round(c / total, 2)}
            for s, c in ranked
        ])

    # ---- interpretability ----------------------------------------------
    def term_contributions(self, user_skills, job_index: int) -> pd.DataFrame:
        """Exact per-skill contribution to one posting's cosine score.
        Because both vectors are L2-normalised, the contributions sum to the
        score itself (no approximation, unlike SHAP/LIME)."""
        known, _ = self.split_known(user_skills)
        if not known:
            return pd.DataFrame(columns=["skill", "graduate_weight", "job_weight",
                                         "contribution", "share_of_score"])
        q = self.query_vector(known).toarray().ravel()
        d = self.matrix[job_index].toarray().ravel()
        names = self.vectorizer.get_feature_names_out()
        shared = np.flatnonzero((q > 0) & (d > 0))
        contrib = q[shared] * d[shared]
        total = contrib.sum()
        out = pd.DataFrame({
            "skill": names[shared],
            "graduate_weight": q[shared].round(4),
            "job_weight": d[shared].round(4),
            "contribution": contrib.round(4),
            "share_of_score": (contrib / total).round(3) if total else 0.0,
        })
        return out.sort_values("contribution", ascending=False, ignore_index=True)
