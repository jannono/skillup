"""Evaluation (CRISP-DM phase 5): Precision@K, Recall@K and F1@K.

Relevance judgments are built by pooling (as in TREC): for every test graduate
profile, the top-K postings from all three techniques are merged into one pool,
and each pooled posting is labelled relevant (1) or not (0) by hand.

    1. python -m skillgap.evaluate pool          -> data/eval/judgments.csv
    2. open judgments.csv and fill the `relevant` column with 1 / 0
       (`suggested` is a hint: 1 if the posting's O*NET family is one of the
       profile's target families)
    3. python -m skillgap.evaluate run            -> reports/evaluation_*.csv

`run --proxy` uses `suggested` wherever `relevant` is blank, so numbers can be
produced before manual labelling; report those as a proxy, not as results.
"""

import argparse
import sys

import pandas as pd

from . import EVAL_DIR, PROCESSED_DATA, REPORTS_DIR
from .recommender import TECHNIQUES, SkillGapRecommender, technique_label

PROFILES = EVAL_DIR / "test_profiles.csv"
JUDGMENTS = EVAL_DIR / "judgments.csv"


def _families(cell) -> set[str]:
    return {f.strip().lower() for f in str(cell).split("|") if f.strip()}


def load_models(jobs):
    return {t: SkillGapRecommender(jobs, t) for t in TECHNIQUES}


def build_pool(jobs, profiles, k: int = 10) -> pd.DataFrame:
    models = load_models(jobs)
    rows = []
    for p in profiles.itertuples(index=False):
        targets = _families(p.target_onet_families)
        retrieved_by = {}
        for name, model in models.items():
            for job_index in model.recommend(p.skills, top_n=k)["job_index"]:
                retrieved_by.setdefault(job_index, []).append(name)
        for job_index, techniques in retrieved_by.items():
            job = jobs.iloc[job_index]
            rows.append({
                "profile_id": p.profile_id,
                "job_id": job["job_id"],
                "title": job["title"],
                "onet_family": job["onet_family"],
                "onet_occupation": job["onet_occupation"],
                "skills": job["skills_enriched"],
                "url": job["url"],
                "retrieved_by": "+".join(techniques),
                "suggested": int(str(job["onet_family"]).lower() in targets),
                "relevant": "",
            })
    return pd.DataFrame(rows)


def precision_recall_f1(ranked_ids, relevant_ids, k):
    top = list(ranked_ids)[:k]
    hits = sum(1 for j in top if j in relevant_ids)
    precision = hits / k if k else 0.0
    recall = hits / len(relevant_ids) if relevant_ids else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def evaluate(jobs, profiles, judgments, k: int = 5, proxy: bool = False):
    j = judgments.copy()
    labelled = pd.to_numeric(j["relevant"], errors="coerce")
    if proxy:
        labelled = labelled.fillna(j["suggested"])
    elif labelled.isna().any():
        missing = int(labelled.isna().sum())
        raise ValueError(f"{missing} pooled postings are not labelled yet. "
                         "Fill the `relevant` column, or use --proxy.")
    j["relevant"] = labelled.astype(int)

    models = load_models(jobs)
    per_profile = []
    for p in profiles.itertuples(index=False):
        rel = set(j.loc[(j["profile_id"] == p.profile_id) & (j["relevant"] == 1), "job_id"])
        for name, model in models.items():
            ranked = model.recommend(p.skills, top_n=k)["job_id"]
            prec, rec, f1 = precision_recall_f1(ranked, rel, k)
            per_profile.append({"profile_id": p.profile_id, "technique": name,
                                f"precision@{k}": prec, f"recall@{k}": rec,
                                f"f1@{k}": f1, "relevant_in_pool": len(rel)})

    per_profile = pd.DataFrame(per_profile)
    summary = (per_profile.drop(columns=["profile_id", "relevant_in_pool"])
               .groupby("technique").mean().round(3))
    summary.index = summary.index.map(technique_label)
    return per_profile.round(3), summary


def _load_jobs():
    if not PROCESSED_DATA.exists():
        sys.exit("Run `python -m skillgap.preprocess` first.")
    return pd.read_csv(PROCESSED_DATA, keep_default_na=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    pool_cmd = sub.add_parser("pool", help="build the judgment pool to label")
    pool_cmd.add_argument("--k", type=int, default=10)
    run_cmd = sub.add_parser("run", help="compute Precision/Recall/F1@K")
    run_cmd.add_argument("--k", type=int, default=5)
    run_cmd.add_argument("--proxy", action="store_true",
                         help="use O*NET-family suggestions for unlabelled rows")
    args = parser.parse_args(argv)

    jobs = _load_jobs()
    profiles = pd.read_csv(PROFILES)

    if args.command == "pool":
        if JUDGMENTS.exists():
            sys.exit(f"{JUDGMENTS} already exists; delete or rename it to rebuild "
                     "(this protects your manual labels).")
        pool = build_pool(jobs, profiles, args.k)
        pool.to_csv(JUDGMENTS, index=False)
        print(f"Wrote {len(pool)} postings to label in {JUDGMENTS}")
        return

    per_profile, summary = evaluate(jobs, profiles, pd.read_csv(JUDGMENTS),
                                    args.k, args.proxy)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = "proxy" if args.proxy else "manual"
    per_profile.to_csv(REPORTS_DIR / f"evaluation_per_profile_{tag}.csv", index=False)
    summary.to_csv(REPORTS_DIR / f"evaluation_summary_{tag}.csv")
    print(per_profile.to_string(index=False))
    print(f"\nMean over {len(profiles)} profiles ({tag} judgments):")
    print(summary.to_string())


if __name__ == "__main__":
    main()
