"""Portfolio analytics page."""

import streamlit as st
import pandas as pd
from app_state import bootstrap_state, render_sidebar_controls

st.set_page_config(page_title="Signal Analytics", page_icon="\U0001F4CA", layout="wide")
bootstrap_state(st)
render_sidebar_controls(st, title="Signal Analytics")
st.title("\U0001F4CA Signal Analytics")

results = st.session_state.get("results", [])
if not results:
    st.info("No candidates evaluated yet.")
    st.stop()

# --- Average Metrics ---
avg_gh = sum(r["github_score"] for r in results) / len(results)
avg_lc = sum(r["leetcode_score"] for r in results) / len(results)
avg_res = sum(r["resume_score"] for r in results) / len(results)
avg_final = sum(r["final_score"] for r in results) / len(results)

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric("Avg GitHub", f"{avg_gh:.1f}")
with c2:
    st.metric("Avg LeetCode", f"{avg_lc:.1f}")
with c3:
    st.metric("Avg Resume", f"{avg_res:.1f}")
with c4:
    st.metric("Avg Final", f"{avg_final:.1f}")

st.markdown("---")

# --- Top 3 ---
st.subheader("Top Candidates")
medals = ["\U0001F947", "\U0001F948", "\U0001F949"]
top3_cols = st.columns(min(3, len(results)))
for i, col in enumerate(top3_cols):
    if i < len(results):
        r = results[i]
        with col:
            st.markdown(f"### {medals[i]} {r['candidate_name']}")
            st.metric("Final", f"{r['final_score']:.1f}")
            st.caption(f"GH: {r['github_score']:.0f} | LC: {r['leetcode_score']:.0f} | Res: {r['resume_score']:.0f}")

st.markdown("---")

df = pd.DataFrame(results)

col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Ranked Final Scores")
    ranked = df[["candidate_name", "final_score"]].sort_values("final_score", ascending=False)
    for _, row in ranked.iterrows():
        st.progress(
            int(max(0, min(row["final_score"], 100))),
            text=f"{row['candidate_name']}: {row['final_score']:.1f}",
        )
    st.dataframe(ranked.rename(columns={"candidate_name": "Candidate", "final_score": "Final"}), use_container_width=True, hide_index=True)

with col_right:
    st.subheader("Decision Band Distribution")
    high = sum(1 for r in results if r["final_score"] >= 75)
    med = sum(1 for r in results if 50 <= r["final_score"] < 75)
    low = sum(1 for r in results if r["final_score"] < 50)
    band_rows = pd.DataFrame({
        "Band": ["Priority (>=75)", "Review (50-74)", "Needs Evidence (<50)"],
        "Candidates": [high, med, low],
    })
    st.dataframe(band_rows, use_container_width=True, hide_index=True)

col_left2, col_right2 = st.columns(2)

with col_left2:
    st.subheader("GitHub vs LeetCode")
    comparison = df[["candidate_name", "github_score", "leetcode_score", "final_score"]].rename(
        columns={
            "candidate_name": "Candidate",
            "github_score": "GitHub",
            "leetcode_score": "LeetCode",
            "final_score": "Final",
        }
    )
    st.dataframe(comparison, use_container_width=True, hide_index=True)

with col_right2:
    st.subheader("Final Score Spread")
    bins = [0, 25, 50, 75, 101]
    labels = ["0-24", "25-49", "50-74", "75-100"]
    spread = pd.cut(df["final_score"], bins=bins, labels=labels, include_lowest=True, right=False)
    spread_rows = spread.value_counts().reindex(labels, fill_value=0).reset_index()
    spread_rows.columns = ["Score Range", "Candidates"]
    st.dataframe(spread_rows, use_container_width=True, hide_index=True)
