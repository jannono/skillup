"""Page 3: data preparation flow, technique comparison and evaluation."""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import skillgap
from skillgap.dashboard import load_jobs, load_model, read_csv
from skillgap.evaluate import evaluate
from skillgap.recommender import TECHNIQUES, technique_label

jobs = load_jobs()

st.title("Model Evaluation")
st.caption("How the data was prepared, how the three matching techniques differ, "
           "and how well each one ranks relevant jobs.")

# ---- 1. Data preparation ----------------------------------------------------
st.header("1. Data preparation")
log = read_csv(Path(skillgap.REPORTS_DIR) / "preprocessing_log.csv")
if log is None:
    st.info("Run `python -m skillgap.preprocess` to produce the preparation log.")
else:
    flow = log[~log["step"].isin(["Final matching pool"])].copy()
    flow["order"] = range(len(flow))
    chart = (alt.Chart(flow)
             .mark_bar()
             .encode(x=alt.X("rows_after:Q", title="Postings remaining"),
                     y=alt.Y("step:N", sort=alt.SortField("order"), title=None,
                             axis=alt.Axis(labelLimit=320)),
                     tooltip=["step", "rows_before", "rows_after", "rows_removed", "note"])
             .properties(height=40 * len(flow)))
    st.altair_chart(chart, width="stretch")
    st.dataframe(log, hide_index=True, width="stretch")

# ---- 2. Technique characteristics ------------------------------------------
st.header("2. Techniques compared")
rows = []
for name, spec in TECHNIQUES.items():
    model = load_model(name)
    counts = pd.Series([len(s) for s in model.job_skills])
    rows.append({
        "technique": spec["label"],
        "skills used": "Keywords + Description" if spec["column"] == "skills_enriched"
                       else "Keywords only",
        "weighting": "TF-IDF" if spec["idf"] else "none (binary)",
        "vocabulary size": len(model.vocabulary),
        "mean skills per posting": round(counts.mean(), 2),
        "postings with one skill": f"{(counts == 1).mean():.1%}",
    })
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

# ---- 3. Precision / Recall / F1 --------------------------------------------
st.header("3. Ranking quality: Precision, Recall and F1 at K")
profiles = read_csv(Path(skillgap.EVAL_DIR) / "test_profiles.csv")
judgments = read_csv(Path(skillgap.EVAL_DIR) / "judgments.csv")

if profiles is None or judgments is None:
    st.info("Build the judgment pool with `python -m skillgap.evaluate pool`, "
            "then label it, to see evaluation results here.")
else:
    labelled = pd.to_numeric(judgments["relevant"], errors="coerce").notna()
    done, total = int(labelled.sum()), len(judgments)
    st.progress(done / total if total else 0.0,
                text=f"Manual relevance labels: {done} of {total} pooled postings")
    proxy = done < total
    if proxy:
        st.warning("Not every pooled posting is labelled yet, so unlabelled rows use "
                   "the O*NET-family hint. Treat these numbers as a proxy, not as "
                   "final results.")

    k = st.select_slider("K (number of recommendations evaluated)", [3, 5, 10], value=5)

    per_profile, summary = evaluate(jobs, profiles, judgments, k=k, proxy=proxy)

    long = summary.reset_index().melt(id_vars="technique", var_name="metric", value_name="value")
    bars = (alt.Chart(long)
            .mark_bar()
            .encode(x=alt.X("metric:N", title=None, sort=[f"precision@{k}", f"recall@{k}", f"f1@{k}"],
                            axis=alt.Axis(labelAngle=0)),
                    xOffset="technique:N",
                    y=alt.Y("value:Q", title="Mean over test profiles", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("technique:N", legend=alt.Legend(
                        orient="bottom", title=None, direction="vertical", labelLimit=400)),
                    tooltip=["technique", "metric", alt.Tooltip("value:Q", format=".3f")])
            .properties(height=320))
    st.altair_chart(bars, width="stretch")
    st.dataframe(summary, width="stretch")

    st.subheader("F1 per test profile")
    pivot = (per_profile.assign(technique=per_profile["technique"].map(technique_label))
             .pivot(index="profile_id", columns="technique", values=f"f1@{k}"))
    pivot = pivot.join(profiles.set_index("profile_id")["graduate_profile"]).set_index(
        "graduate_profile", append=True)
    st.dataframe(pivot.style.format("{:.3f}").background_gradient(cmap="Blues", vmin=0, vmax=1),
                 width="stretch")

# ---- 4. Side-by-side ----------------------------------------------------------
st.header("4. Side-by-side comparison")
options = {"Custom skills": None}
if profiles is not None:
    options.update({f"{p.profile_id} · {p.graduate_profile}": p.skills
                    for p in profiles.itertuples()})
choice = st.selectbox("Graduate profile", list(options))
skills = options[choice]
if skills is None:
    skills = st.text_input("Skills (comma separated)", "python, sql, excel")
else:
    st.caption(f"Skills: {skills}")

columns = st.columns(len(TECHNIQUES))
for col, name in zip(columns, TECHNIQUES):
    model = load_model(name)
    known, unknown = model.split_known(skills)
    recs = model.recommend(known, top_n=5)
    with col:
        st.markdown(f"**{technique_label(name)}**")
        st.caption(f"{len(known)} of {len(known) + len(unknown)} skills recognised")
        if recs.empty:
            st.write("No matches.")
        else:
            st.dataframe(recs[["rank", "title", "score"]], hide_index=True, width="stretch")
