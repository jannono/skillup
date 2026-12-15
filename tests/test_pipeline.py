"""Pipeline and model tests on the synthetic fixtures in conftest.py."""

import numpy as np
import pandas as pd
import pytest

from conftest import RAW_COLUMNS, raw_row
from skillgap.evaluate import precision_recall_f1
from skillgap.preprocess import run_pipeline
from skillgap.recommender import SkillGapRecommender, relevance_band
from skillgap.text import SkillExtractor, parse_keywords, strip_boilerplate

@pytest.mark.parametrize("cell, expected", [
    ('["Python", "Machine  Learning"]', ["python", "machine learning"]),
    ("['SQL', 'sql', 'Excel']", ["sql", "excel"]),
    ("Python, SQL; Git | Docker", ["python", "sql", "git", "docker"]),
    ("", []),
    (None, []),
    (float("nan"), []),
])
def test_parse_keywords_formats(cell, expected):
    assert parse_keywords(cell) == expected


def test_aliases_and_dotted_skills():
    assert parse_keywords("Microsoft Excel, .NET, Amazon Web Services, Node.js") == \
        ["excel", ".net", "aws", "node.js"]


DESCRIPTION = """**Data Analyst Intern**

**Company Description**
We are a leading manufacturing group using SAP and machine learning everywhere.

**Job Description**
Build dashboards in Power BI and Microsoft Excel. Automate reports with Python.

**Qualifications**
* Strong SQL and communication skills; knowledge of SAP SuccessFactors.
* Able to react quickly to change.

**Additional Information**
Benefits include training in project management.
"""


def test_strip_boilerplate_keeps_job_sections_only():
    kept = strip_boilerplate(DESCRIPTION)
    assert "Power BI" in kept and "SQL" in kept
    assert "manufacturing group" not in kept
    assert "project management" not in kept


def test_extractor_longest_match_aliases_and_boundaries():
    extractor = SkillExtractor({"sap", "sap successfactors", "power bi", "microsoft excel",
                                "python", "sql", "communication", "machine learning",
                                "nosql"})
    skills = extractor.extract(strip_boilerplate(DESCRIPTION))
    assert skills == ["power bi", "excel", "python", "sql", "communication",
                      "sap successfactors"]
    assert extractor.extract("NoSQL stores and sqlite") == ["nosql"]


def test_noise_keywords_removed(raw):
    raw.loc[len(raw)] = raw_row(10, "Growth Intern", "Growth, Internship")
    raw.loc[len(raw)] = raw_row(11, "Data Intern", "Python, Growth, Pandas")
    clean, log = run_pipeline(raw)
    removed = dict(zip(log["step"], log["rows_removed"]))
    assert removed["Remove non-skill keyword tags"] == 1
    intern = clean[clean["title"] == "Data Intern"].iloc[0]
    assert intern["skills_keywords"] == "python | pandas"


def test_description_enrichment(raw):
    raw.loc[0, "Description"] = DESCRIPTION
    clean, _ = run_pipeline(raw)
    analyst = clean[clean["title"] == "Data Analyst"].iloc[0]
    assert analyst["skills_keywords"] == "python | sql | tableau | excel"
    assert "power bi" in analyst["skills_description"]
    enriched = analyst["skills_enriched"].split(" | ")
    assert enriched[:4] == ["python", "sql", "tableau", "excel"]
    assert "power bi" in enriched and "communication" in enriched
    assert len(enriched) == len(set(enriched))
    assert analyst["enriched_count"] == len(enriched)

    keywords_only = SkillGapRecommender(clean, "keywords")
    enriched_model = SkillGapRecommender(clean, "enriched")
    assert keywords_only.recommend("power bi").iloc[0]["title"] == "Business Analyst"
    titles = set(enriched_model.recommend("power bi", top_n=5)["title"])
    assert {"Business Analyst", "Data Analyst"} <= titles


def test_pipeline_filters_and_logs(raw):
    clean, log = run_pipeline(raw)
    removed = dict(zip(log["step"], log["rows_removed"]))
    assert removed["Remove missing / empty Keywords"] == 1
    assert removed["Keep English-language postings"] == 1
    assert removed["Keep non-manager (entry-level) postings"] == 1
    assert removed["Remove duplicate postings"] == 1
    assert len(clean) == 6
    assert log.iloc[-1]["rows_after"] == len(clean)


def test_keyword_count_outlier_removed():
    rows = [raw_row(i, f"Job {i}", ", ".join(f"s{j}" for j in range(n)))
            for i, n in enumerate([2, 3, 3, 4, 4, 5, 5, 6, 40])]
    clean, log = run_pipeline(pd.DataFrame(rows, columns=RAW_COLUMNS))
    assert clean["keyword_count"].max() == 6
    assert log.set_index("step").loc["Remove keyword-count outliers", "rows_removed"] == 1


def test_cosine_equals_sum_of_contributions(jobs):
    model = SkillGapRecommender(jobs, "enriched")
    skills = ["python", "sql", "docker"]
    scores = model.scores(skills)
    for i in np.flatnonzero(scores > 0):
        contrib = model.term_contributions(skills, i)
        assert contrib["contribution"].sum() == pytest.approx(scores[i], abs=1e-3)


def test_recommend_ranks_and_computes_gap(jobs):
    model = SkillGapRecommender(jobs, "enriched")
    recs = model.recommend("Python, SQL", top_n=5)
    assert recs.iloc[0]["title"] == "Data Analyst"
    assert list(recs["score"]) == sorted(recs["score"], reverse=True)
    top = recs.iloc[0]
    assert set(top["matched_skills"]) == {"python", "sql"}
    assert set(top["missing_skills"]) == {"tableau", "excel"}


def test_no_match_returns_empty_table_with_columns(jobs):
    recs = SkillGapRecommender(jobs).recommend("underwater basket weaving")
    assert recs.empty and "job_index" in recs.columns


def test_unknown_skills_are_reported(jobs):
    model = SkillGapRecommender(jobs)
    known, unknown = model.split_known("python, underwater basket weaving")
    assert known == ["python"] and unknown == ["underwater basket weaving"]


def test_family_filter_and_binary_baseline(jobs):
    model = SkillGapRecommender(jobs, "binary")
    recs = model.recommend("excel, sql", top_n=10,
                           families=["Business and Financial Operations"])
    assert set(recs["onet_family"]) == {"Business and Financial Operations"}


def test_metrics():
    p, r, f1 = precision_recall_f1([1, 2, 3, 4, 5], {1, 3, 9}, k=5)
    assert (p, r) == (pytest.approx(0.4), pytest.approx(2 / 3))
    assert f1 == pytest.approx(2 * 0.4 * (2 / 3) / (0.4 + 2 / 3))


def test_relevance_bands():
    assert relevance_band(0.72) == "Strong match"
    assert relevance_band(0.31) == "Good match"
    assert relevance_band(0.05) == "Weak match"
