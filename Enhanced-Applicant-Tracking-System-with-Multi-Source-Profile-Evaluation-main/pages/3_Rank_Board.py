"""Ranked candidate board."""

import streamlit as st
import pandas as pd
from app_state import bootstrap_state, render_sidebar_controls
from ui_helpers import result_rows

st.set_page_config(page_title="Rank Board", page_icon="\U0001F3C6", layout="wide")
bootstrap_state(st)
render_sidebar_controls(st, title="Rank Board")
st.title("\U0001F3C6 Candidate Rank Board")

results = st.session_state.get("results", [])
if not results:
    st.info("No candidates evaluated yet. Upload resumes from Candidate Intake.")
    st.stop()

# --- Filters ---
col1, col2, col3 = st.columns([2, 2, 1])
with col1:
    search = st.text_input("Search by name", "")
with col2:
    score_range = st.slider("Final score range", 0, 100, (0, 100))
with col3:
    sort_by = st.selectbox("Sort by", ["Final", "GitHub", "LeetCode", "Resume"])

sort_map = {
    "Final": "Final",
    "GitHub": "GitHub",
    "LeetCode": "LeetCode",
    "Resume": "Resume",
}

df = pd.DataFrame(result_rows(results))

# Apply filters
if isinstance(search, str) and search.strip():
    df = df[df["Candidate"].str.contains(search, case=False, na=False)]

df = df[(df["Final"] >= score_range[0]) & (df["Final"] <= score_range[1])]
df = df.sort_values(sort_map[sort_by], ascending=False).reset_index(drop=True)


# --- Color coding ---
def color_row(row):
    score = row["Final"]
    if score >= 75:
        return ["background-color: #1a472a; color: white"] * len(row)
    elif score >= 50:
        return ["background-color: #4a3f00; color: white"] * len(row)
    else:
        return ["background-color: #4a1a1a; color: white"] * len(row)


styled = df.style.apply(color_row, axis=1).format({
    "GitHub": "{:.1f}",
    "LeetCode": "{:.1f}",
    "Resume": "{:.1f}",
    "Final": "{:.1f}",
})

st.dataframe(styled, use_container_width=True, height=min(600, 50 + len(df) * 38))

st.markdown(f"Showing **{len(df)}** of **{len(results)}** candidates")

# --- Legend ---
st.markdown("---")
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("**Priority** (>= 75)")
with c2:
    st.markdown("**Review** (50-74)")
with c3:
    st.markdown("**Needs Evidence** (< 50)")
