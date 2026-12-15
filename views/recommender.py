"""Page 1: graduate enters skills -> ranked jobs, skill gap, explanations."""

import streamlit as st

from skillgap.dashboard import load_jobs, load_model, proxy_dataset_note
from skillgap.recommender import RELEVANCE_BANDS, TECHNIQUES, technique_label

jobs = load_jobs()

st.title("Skill Gap Recommender")
st.caption("Enter the skills you have. The system ranks matching job postings "
           "by TF-IDF cosine similarity and shows the skills you are missing.")

with st.sidebar:
    st.header("Settings")
    top_n = st.slider("Number of recommendations (Top-N)", 5, 30, 5)
    technique = st.radio("Matching technique", list(TECHNIQUES),
                         format_func=technique_label, index=0)
    families = st.multiselect("Limit to O*NET job families (optional)",
                              sorted(jobs["onet_family"].unique()))
    st.divider()
    st.markdown("**Relevance bands** (cosine similarity)")
    for lower, label in RELEVANCE_BANDS:
        st.markdown(f"- {label}: ≥ {lower:.2f}")
    st.caption(f"Matching pool: {len(jobs):,} entry-level postings")

model = load_model(technique)

col_pick, col_type = st.columns(2)
with col_pick:
    picked = st.multiselect("Pick skills (most in-demand first)",
                            model.popular_skills(), placeholder="e.g. python, sql")
with col_type:
    typed = st.text_area("…or type skills, separated by commas",
                         placeholder="python, data analysis, excel")

user_skills = list(dict.fromkeys(picked + [s.strip() for s in typed.split(",") if s.strip()]))
known, unknown = model.split_known(user_skills)

if unknown:
    hints = []
    for s in unknown:
        close = model.suggest(s)
        hints.append(f"**{s}**" + (f" (did you mean: {', '.join(close)}?)" if close else ""))
    st.warning("Not found in any job posting, so ignored: " + "; ".join(hints))

if not known:
    st.info("Add at least one skill to see recommendations.")
    proxy_dataset_note()
    st.stop()

recs = model.recommend(known, top_n=top_n, families=families or None)
if recs.empty:
    st.warning("No posting shares any of these skills. Try broader or different skills.")
    st.stop()

st.subheader(f"Top {len(recs)} recommended jobs")
table = recs[["rank", "title", "company", "location", "onet_occupation", "score", "relevance"]]
st.dataframe(
    table.rename(columns={"onet_occupation": "occupation (O*NET)", "score": "similarity"}),
    hide_index=True, width="stretch",
    column_config={"similarity": st.column_config.ProgressColumn(
        "similarity", min_value=0.0, max_value=1.0, format="%.3f")},
)

st.subheader("Your skill gap")
gap = model.skill_gap_summary(recs)
if gap.empty:
    st.success("You already have every skill listed in these postings.")
else:
    st.caption(f"Skills you do not have, ranked by how many of the top {len(recs)} "
               "jobs ask for them.")
    st.bar_chart(gap.set_index("skill")["needed_by_jobs"], horizontal=True)

st.subheader("Why each job was recommended")
for rec in recs.itertuples():
    with st.expander(f"#{rec.rank}  {rec.title}  ·  {rec.score:.3f} ({rec.relevance})"):
        left, right = st.columns(2)
        left.markdown("**Skills you have**")
        left.write(", ".join(rec.matched_skills) or "None")
        right.markdown("**Skills to acquire**")
        right.write(", ".join(rec.missing_skills) or "None")

        contrib = model.term_contributions(known, rec.job_index)
        st.markdown("**Exact contribution of each shared skill to the score**")
        st.dataframe(contrib, hide_index=True, width="stretch")
        st.caption(f"Contributions sum to {contrib['contribution'].sum():.4f}, "
                   f"which equals the similarity score of {rec.score:.4f}.")
        if rec.url:
            st.markdown(f"[View original posting]({rec.url})")

proxy_dataset_note()
