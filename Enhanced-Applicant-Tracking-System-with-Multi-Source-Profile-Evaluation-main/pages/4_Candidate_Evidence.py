"""Individual candidate evidence view."""

import streamlit as st
import pandas as pd
from app_state import bootstrap_state, render_sidebar_controls
from ui_helpers import band_color

st.set_page_config(page_title="Candidate Evidence", page_icon="\U0001F464", layout="wide")
bootstrap_state(st)
render_sidebar_controls(st, title="Candidate Evidence")
st.title("\U0001F464 Candidate Evidence")

results = st.session_state.get("results", [])
if not results:
    st.info("No candidates evaluated yet.")
    st.stop()

# --- Select Candidate ---
options = [f"#{r['rank']} {r['candidate_name']} ({r['final_score']:.1f})" for r in results]
selected = st.selectbox("Select candidate", options)
idx = options.index(selected)
c = results[idx]

st.markdown("---")

# --- Info + Score Chart ---
col_info, col_chart = st.columns([1, 1])

with col_info:
    st.subheader("Identity & Links")
    st.markdown(f"**Name:** {c['candidate_name']}")
    st.markdown(f"**Email:** {c['email'] or 'N/A'}")
    st.markdown(f"**Band:** :{band_color(c['final_score'])}[{c.get('score_band', 'Review')}]")

    if c["github_url"]:
        st.markdown(f"**GitHub:** [{c['github_url']}]({c['github_url']})")
    else:
        st.error("GitHub: Not Found")

    if c["leetcode_url"]:
        st.markdown(f"**LeetCode:** [{c['leetcode_url']}]({c['leetcode_url']})")
    else:
        st.error("LeetCode: Not Found")

    if c["flags"]:
        for flag in c["flags"]:
            st.warning(flag)

with col_chart:
    st.subheader("Signal Breakdown")
    score_rows = pd.DataFrame({
        "Signal": ["GitHub", "LeetCode", "Resume", "Final"],
        "Score": [c["github_score"], c["leetcode_score"], c["resume_score"], c["final_score"]],
    })
    for _, row in score_rows.iterrows():
        st.progress(int(max(0, min(row["Score"], 100))), text=f"{row['Signal']}: {row['Score']:.1f}")
    st.dataframe(score_rows, use_container_width=True, hide_index=True)

st.markdown("---")

# --- Radar Chart ---
col_radar, col_skills = st.columns([1, 1])

with col_radar:
    st.subheader("Evidence Radar")
    categories = ["GitHub", "LeetCode", "Resume", "Skills Match", "Experience"]

    skills_pct = len(c["skills_matched"]) / max(len(c["skills_matched"]) + len(c["skills_missing"]), 1) * 100
    exp_years = c.get("resume_data", {}).get("experience", {}).get("estimated_years", 0)
    exp_score = min(100, exp_years * 15)

    values = [c["github_score"], c["leetcode_score"], c["resume_score"], skills_pct, exp_score]

    radar_rows = pd.DataFrame({"Evidence": categories, "Score": values})
    for _, row in radar_rows.iterrows():
        st.progress(int(max(0, min(row["Score"], 100))), text=f"{row['Evidence']}: {row['Score']:.1f}")

with col_skills:
    st.subheader("Skill Coverage")

    if c["skills_matched"]:
        st.markdown("**Matched Skills:**")
        st.markdown(" ".join(f':green[`{s}`]' for s in c["skills_matched"]))

    if c["skills_missing"]:
        st.markdown("**Missing Skills:**")
        st.markdown(" ".join(f':red[`{s}`]' for s in c["skills_missing"]))

    if not c["skills_matched"] and not c["skills_missing"]:
        st.info("No skill alignment data available.")

# --- GitHub Repos Analyzed ---
st.markdown("---")
gh_details = c.get("github_details", {})
if gh_details:
    st.subheader("GitHub Evidence Reviewed")
    top_repos = gh_details.get("top_repos", [])
    repo_details = gh_details.get("repo_details", [])

    if repo_details:
        for repo in repo_details:
            name = repo.get("repo_name", "Unknown")
            url = repo.get("repo_url", "")
            jd_score = repo.get("repo_jd_score", 0)
            rel_score = repo.get("relevance_score", 0)
            qual_score = repo.get("quality_score", 0)
            auth = repo.get("authorship", 0)
            recency = repo.get("recency_weight", 0)
            matched = repo.get("matched_skills", [])

            color = "green" if jd_score >= 60 else "orange" if jd_score >= 40 else "red"
            with st.expander(f":{color}[{name}] - JD Score: {jd_score:.1f}"):
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown(f"**URL:** [{url}]({url})")
                    st.markdown(f"**Role Relevance:** {rel_score:.1f}")
                    st.markdown(f"**Quality:** {qual_score:.1f}")
                with col_b:
                    st.markdown(f"**Authorship:** {auth:.2f}")
                    st.markdown(f"**Recency:** {recency:.2f}")
                    st.markdown(f"**Scale:** {repo.get('scale_score', 0):.1f}")
                if matched:
                    st.markdown(f"**Matched Skills:** {', '.join(matched)}")
    elif top_repos:
        for repo_name in top_repos:
            st.markdown(f"- {repo_name}")
    else:
        st.info("No GitHub repos were analyzed.")

    # Show evidence
    evidence = gh_details.get("evidence", [])
    if evidence:
        st.markdown("**GitHub Score Evidence:**")
        for e in evidence:
            st.markdown(f"- `{e}`")
else:
    st.info("No GitHub analysis data available.")
