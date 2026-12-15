"""Streamlit dashboard (CRISP-DM phase 6: deployment).

Run with:  streamlit run app.py
"""

import streamlit as st

st.set_page_config(page_title="SkillUp", page_icon="🎓", layout="wide")

pages = st.navigation({
    "For graduates": [
        st.Page("views/recommender.py", title="Skill Gap Recommender",
                icon=":material/school:", default=True),
    ],
    "For counsellors & policymakers": [
        st.Page("views/skill_demand.py", title="Skill Demand Insights",
                icon=":material/insights:"),
    ],
    "For examiners": [
        st.Page("views/model_evaluation.py", title="Model Evaluation",
                icon=":material/fact_check:"),
    ],
})
pages.run()
