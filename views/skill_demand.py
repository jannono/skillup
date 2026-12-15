"""Page 2: aggregate skill demand for career counsellors and policymakers."""

import altair as alt
import streamlit as st

from skillgap.dashboard import load_jobs, proxy_dataset_note
from skillgap.insights import (co_occurring_skills, family_skill_matrix,
                               filter_families, occupations_for_skill, skill_demand)

SOURCES = {
    "skills_enriched": "Keywords + Description",
    "skills_keywords": "Keywords field only",
}

jobs = load_jobs()

st.title("Skill Demand Insights")
st.caption("Which skills entry-level employers ask for, by job family. Intended "
           "for career counsellors advising students and for policymakers "
           "planning training programmes.")

with st.sidebar:
    st.header("Filters")
    families = st.multiselect("O*NET job families", sorted(jobs["onet_family"].unique()),
                              placeholder="All families")
    column = st.radio("Skill source", list(SOURCES), format_func=SOURCES.get)
    top_n = st.slider("Skills to show", 10, 40, 20)

subset = filter_families(jobs, families)
if subset.empty:
    st.warning("No postings in the selected families.")
    st.stop()

demand_all = skill_demand(subset, column, top_n=None)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Entry-level postings", f"{len(subset):,}")
m2.metric("Distinct skills", f"{len(demand_all):,}")
m3.metric("Avg. skills per posting",
          f"{subset[column].str.split(' | ', regex=False).str.len().mean():.1f}")
m4.metric("Job families", subset["onet_family"].nunique())

# ---- Most demanded skills ---------------------------------------------------
st.subheader("Most demanded skills")
top = demand_all.head(top_n)
bar = (alt.Chart(top)
       .mark_bar()
       .encode(x=alt.X("share_of_postings:Q", title="Share of postings", axis=alt.Axis(format="%")),
               y=alt.Y("skill:N", sort="-x", title=None,
                       axis=alt.Axis(labelOverlap=False, labelLimit=250)),
               tooltip=["skill", "postings", alt.Tooltip("share_of_postings:Q", format=".1%")])
       .properties(height=max(300, 22 * len(top))))
st.altair_chart(bar, width="stretch")

# ---- Postings per family ----------------------------------------------------
st.subheader("Entry-level postings by job family")
per_family = subset["onet_family"].value_counts().rename_axis("family").reset_index(name="postings")
fam_chart = (alt.Chart(per_family)
             .mark_bar()
             .encode(x=alt.X("postings:Q", title="Postings"),
                     y=alt.Y("family:N", sort="-x", title=None,
                             axis=alt.Axis(labelOverlap=False, labelLimit=320)),
                     tooltip=["family", "postings"])
             .properties(height=max(250, 22 * len(per_family))))
st.altair_chart(fam_chart, width="stretch")

# ---- Family x skill heatmap -------------------------------------------------
if subset["onet_family"].nunique() > 1:
    st.subheader("Skill demand by job family")
    st.caption("Share of each family's postings that ask for the skill. Darker means "
               "the skill matters more for that family.")
    matrix = family_skill_matrix(subset, column, top_skills=15, top_families=8)
    heat = (alt.Chart(matrix)
            .mark_rect()
            .encode(x=alt.X("skill:N", title=None, sort=None, axis=alt.Axis(labelAngle=-45, labelOverlap=False)),
                    y=alt.Y("onet_family:N", title=None, axis=alt.Axis(labelLimit=320)),
                    color=alt.Color("share:Q", title="Share", scale=alt.Scale(scheme="blues"),
                                    legend=alt.Legend(format="%")),
                    tooltip=["onet_family", "skill", alt.Tooltip("share:Q", format=".1%")])
            .properties(height=320))
    st.altair_chart(heat, width="stretch")

# ---- Explore one skill ------------------------------------------------------
st.subheader("Explore a skill")
skill = st.selectbox("Skill", demand_all["skill"], index=0)
row = demand_all.set_index("skill").loc[skill]
st.markdown(f"**{skill}** is requested in **{int(row.postings):,}** postings "
            f"(**{row.share_of_postings:.1%}** of the selection).")
left, right = st.columns(2)
with left:
    st.markdown("**Often required together with it**")
    st.dataframe(co_occurring_skills(subset, skill, column, 10), hide_index=True,
                 width="stretch",
                 column_config={"share_with_skill": st.column_config.ProgressColumn(
                     "share of these postings", min_value=0.0, max_value=1.0, format="%.2f")})
with right:
    st.markdown("**Occupations asking for it**")
    st.dataframe(occupations_for_skill(subset, skill, column, 10), hide_index=True,
                 width="stretch")

st.download_button("Download full skill demand table (CSV)",
                   demand_all.to_csv(index=False).encode("utf-8"),
                   file_name="skill_demand.csv", mime="text/csv")
proxy_dataset_note()
