"""Home dashboard for the multi-source candidate signal console."""

import streamlit as st
from app_state import bootstrap_state, render_sidebar_controls
from ui_helpers import score_marker

st.set_page_config(
    page_title="Talent Signal Console",
    page_icon="\U0001F4BC",
    layout="wide",
    initial_sidebar_state="expanded",
)

bootstrap_state(st)
render_sidebar_controls(st, title="Home")

st.title("\U0001F4BC Talent Signal Console")
st.markdown(
    "Evaluate candidates with one combined view across **GitHub**, **LeetCode**, "
    "and **Resume** evidence."
)

st.markdown("---")

results = st.session_state.results
if results:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Candidates", len(results))
    with col2:
        avg = sum(r["final_score"] for r in results) / len(results)
        st.metric("Average Final Score", f"{avg:.1f}")
    with col3:
        top = results[0]  # already sorted by rank
        st.metric("Top Candidate", f"{top['candidate_name']}", f"{top['final_score']:.1f}")

    st.markdown("---")

    st.subheader("Current Shortlist")
    for r in results[:5]:
        band = r.get("score_band", "Review")
        st.markdown(
            f"{score_marker(r['final_score'])} **#{r['rank']} {r['candidate_name']}** "
            f"- **{r['final_score']:.1f}** ({band})"
        )
else:
    st.info("No candidates have been processed yet. Start with the role profile.")

st.markdown("---")

st.subheader("Workflow")
st.markdown("""
1. **Role Profile** - Paste or upload the job description
2. **Candidate Intake** - Upload resumes in PDF or DOCX format
3. **Evaluation** - Run the full GitHub, LeetCode, and resume analysis
4. **Review** - Compare rankings, evidence, and candidate detail
5. **Export** - Download the final package as CSV, JSON, text, or PDF
""")

st.markdown("---")
st.caption("Signal blend: GitHub 45% + LeetCode 30% + Resume 25%")
