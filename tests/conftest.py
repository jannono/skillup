"""Shared fixtures: a small synthetic dataset with the real Kaggle column
layout. The rows are invented for testing only; they are not the project
dataset."""

import pandas as pd
import pytest

from skillgap.preprocess import run_pipeline

RAW_COLUMNS = [
    "Website Domain", "Ticker", "Job Opening Title", "Job Opening URL",
    "First Seen At", "Last Seen At", "Location", "Location Data", "Category",
    "Seniority", "Keywords", "Description", "Salary", "Salary Data",
    "Contract Types", "Job Status", "Job Language", "Job Last Processed At",
    "O*NET Code", "O*NET Family", "O*NET Occupation Name",
]


def raw_row(i, title, keywords, lang="en", seniority="non_manager",
            family="Computer and Mathematical", url=None):
    row = dict.fromkeys(RAW_COLUMNS)
    row.update({
        "Website Domain": "example.com", "Job Opening Title": title,
        "Job Opening URL": url or f"https://example.com/jobs/{i}",
        "Location": "Kuala Lumpur, Malaysia", "Seniority": seniority,
        "Keywords": keywords, "Job Language": lang, "O*NET Family": family,
        "O*NET Occupation Name": title,
    })
    return row


@pytest.fixture
def raw():
    rows = [
        raw_row(0, "Data Analyst", '["Python", "SQL", "Tableau", "Excel"]'),
        raw_row(1, "Software Engineer", "Java, Git, SQL, Docker"),
        raw_row(2, "Accountant", "['accounting', 'excel', 'sap']",
                family="Business and Financial Operations"),
        raw_row(3, "ML Engineer", "python; machine learning; docker; aws"),
        raw_row(4, "Datenanalyst", "Python, SQL", lang="de"),            # non-English
        raw_row(5, "Head of Data", "Python, SQL", seniority="manager"),  # manager
        raw_row(6, "Intern", None),                                      # missing keywords
        raw_row(7, "Data Analyst", '["Python", "SQL", "Tableau", "Excel"]',
                url="https://other.com/7"),                              # duplicate job
        raw_row(8, "Cloud Engineer", "AWS, Linux, Docker, Kubernetes"),
        raw_row(9, "Business Analyst", "Excel, SQL, Communication, Power BI",
                family="Business and Financial Operations"),
    ]
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


@pytest.fixture
def jobs(raw):
    clean, _ = run_pipeline(raw)
    return clean
