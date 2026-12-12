"""Model service used by the website: keeps the three fitted techniques in
memory and refits them whenever the job pool changes (admin data entry)."""

import re
import threading
from functools import lru_cache

import numpy as np
import pandas as pd

from . import SKILL_SEP
from .preprocess import build_extraction_vocabulary
from .recommender import TECHNIQUES, SkillGapRecommender
from .skills import CERTIFICATES, NOISE_KEYWORDS
from .text import SkillExtractor, parse_keywords, strip_boilerplate


@lru_cache(maxsize=None)
def _phrase(pattern: str) -> re.Pattern:
    """Whole-phrase, case-insensitive match (so "acca" doesn't match inside a word)."""
    return re.compile(rf"(?<![\w+#]){re.escape(pattern)}(?![\w+#])", re.IGNORECASE)


def native(value):
    """numpy / pandas scalars -> plain Python, for JSON responses."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (list, tuple)):
        return [native(v) for v in value]
    if isinstance(value, dict):
        return {k: native(v) for k, v in value.items()}
    if value is pd.NA:
        return None
    return value


def records(df: pd.DataFrame) -> list[dict]:
    return [native(r) for r in df.to_dict("records")]


class ModelService:
    def __init__(self, load_jobs):
        self._load_jobs = load_jobs
        self._lock = threading.Lock()
        self.refit()

    def refit(self):
        jobs = self._load_jobs()
        models = {name: SkillGapRecommender(jobs, name) for name in TECHNIQUES}
        keyword_lists = jobs["skills_keywords"].map(
            lambda s: [x for x in str(s).split(SKILL_SEP) if x])
        extractor = SkillExtractor(build_extraction_vocabulary(keyword_lists))
        with self._lock:
            self.jobs, self.models, self.extractor = jobs, models, extractor

    def model(self, technique: str) -> SkillGapRecommender:
        if technique not in self.models:
            raise KeyError(technique)
        return self.models[technique]

    # ---- data entry: a new posting gets the same skill processing as the dataset
    def enrich_posting(self, keywords_text: str, description: str) -> dict:
        keywords = [s for s in parse_keywords(keywords_text) if s not in NOISE_KEYWORDS]
        description_skills = self.extractor.extract(strip_boilerplate(description or ""))
        enriched = list(dict.fromkeys(keywords + description_skills))
        return {
            "skills_keywords": SKILL_SEP.join(keywords),
            "skills_description": SKILL_SEP.join(description_skills),
            "skills_enriched": SKILL_SEP.join(enriched),
            "keyword_count": len(keywords),
            "enriched_count": len(enriched),
        }

    # ---- student CV / certificate: the same dictionary extraction as job descriptions
    def skills_from_document(self, text: str) -> dict:
        """Skills found in a CV or certificate. Only skills the recommender knows
        are returned for matching; the rest are listed so the student can see them."""
        found = self.extractor.extract(text)
        certificates = []
        for name, (patterns, skills) in CERTIFICATES.items():
            if any(_phrase(p).search(text) for p in patterns):
                certificates.append({"name": name, "skills": skills})
                found += skills
        found = list(dict.fromkeys(found))
        known, other = self.model("enriched").split_known(found)
        return {"skills": known, "not_in_job_postings": other, "certificates": certificates}

    # ---- recommendation ----------------------------------------------------------
    def recommend(self, skills, technique="enriched", top_n=5, families=None) -> dict:
        model = self.model(technique)
        known, unknown = model.split_known(skills)
        recs = model.recommend(known, top_n=top_n, families=families or None)
        results = []
        for rec in records(recs):
            rec["contributions"] = records(model.term_contributions(known, rec["job_index"]))
            results.append(rec)
        return {
            "technique": technique,
            "known_skills": known,
            "unknown_skills": [{"skill": s, "suggestions": model.suggest(s)} for s in unknown],
            "results": results,
            "skill_gap": records(model.skill_gap_summary(recs)),
        }
