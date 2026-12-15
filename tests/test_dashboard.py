"""Skill-demand functions and headless runs of every dashboard page."""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import skillgap
from skillgap.evaluate import build_pool
from skillgap.insights import (co_occurring_skills, family_skill_matrix,
                               occupations_for_skill, skill_demand)
from skillgap.preprocess import run_pipeline


def test_skill_demand_counts(jobs):
    demand = skill_demand(jobs, "skills_keywords", top_n=None).set_index("skill")
    assert demand.loc["sql", "postings"] == 3        # analyst, software engineer, business analyst
    assert demand.loc["sql", "share_of_postings"] == round(3 / len(jobs), 3)
    assert demand["postings"].is_monotonic_decreasing


def test_family_matrix_shares(jobs):
    m = family_skill_matrix(jobs, "skills_keywords", top_skills=5, top_families=2)
    excel_bfo = m[(m["onet_family"] == "Business and Financial Operations") & (m["skill"] == "excel")]
    assert excel_bfo["share"].item() == 1.0           # both BFO postings need excel
    assert m["share"].between(0, 1).all()


def test_co_occurrence_and_occupations(jobs):
    co = co_occurring_skills(jobs, "docker", "skills_keywords").set_index("skill")
    assert co.loc["aws", "postings"] == 2 and co.loc["aws", "share_with_skill"] == pytest.approx(0.667, abs=1e-3)
    assert "docker" not in co.index
    assert co_occurring_skills(jobs, "not-a-skill", "skills_keywords").empty
    occ = occupations_for_skill(jobs, "excel", "skills_keywords")
    assert set(occ["occupation"]) == {"Data Analyst", "Accountant", "Business Analyst"}


@pytest.fixture
def dashboard(raw, tmp_path, monkeypatch):
    """Point the dashboard at a temporary processed dataset, preparation log,
    test profiles and a partly labelled judgment pool."""
    clean, log = run_pipeline(raw)
    reports, eval_dir = tmp_path / "reports", tmp_path / "eval"
    reports.mkdir()
    eval_dir.mkdir()
    clean.to_csv(tmp_path / "jobs_clean.csv", index=False)
    log.to_csv(reports / "preprocessing_log.csv", index=False)
    profiles = pd.DataFrame({
        "profile_id": ["P01", "P02"],
        "graduate_profile": ["Data graduate", "Finance graduate"],
        "skills": ["python, sql, excel", "accounting, excel, sap"],
        "target_onet_families": ["Computer and Mathematical",
                                 "Business and Financial Operations"],
    })
    profiles.to_csv(eval_dir / "test_profiles.csv", index=False)
    pool = build_pool(clean, profiles, k=3)
    pool.loc[pool.index[:2], "relevant"] = "1"
    pool.to_csv(eval_dir / "judgments.csv", index=False)

    monkeypatch.setattr(skillgap, "PROCESSED_DATA", tmp_path / "jobs_clean.csv")
    monkeypatch.setattr(skillgap, "REPORTS_DIR", reports)
    monkeypatch.setattr(skillgap, "EVAL_DIR", eval_dir)
    return AppTest.from_file(str(skillgap.PROJECT_ROOT / "app.py"), default_timeout=60)


def test_recommender_page(dashboard):
    at = dashboard.run()
    assert not at.exception
    assert at.title[0].value == "Skill Gap Recommender"
    at.text_area[0].input("python, sql, quantum knitting").run()
    assert not at.exception
    assert "quantum knitting" in at.warning[0].value
    assert at.dataframe[0].value.iloc[0]["title"] == "Data Analyst"


def test_skill_demand_page(dashboard):
    at = dashboard.run()
    at.switch_page("views/skill_demand.py").run()
    assert not at.exception
    assert at.title[0].value == "Skill Demand Insights"
    assert at.metric[0].value == "6"
    at.selectbox[0].select("excel").run()
    assert not at.exception


def test_model_evaluation_page(dashboard):
    at = dashboard.run()
    at.switch_page("views/model_evaluation.py").run()
    assert not at.exception
    assert at.title[0].value == "Model Evaluation"
    assert "proxy" in at.warning[0].value          # pool only partly labelled
    at.selectbox[0].select_index(1).run()          # first test profile
    assert not at.exception
