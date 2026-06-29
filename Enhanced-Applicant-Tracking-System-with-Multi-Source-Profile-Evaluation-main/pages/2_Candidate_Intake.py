"""Candidate intake and processing page."""

import streamlit as st
from app_state import bootstrap_state, persist_state, render_sidebar_controls
from ui_helpers import score_marker

st.set_page_config(page_title="Candidate Intake", page_icon="\U0001F4C4", layout="wide")
bootstrap_state(st)
render_sidebar_controls(st, title="Candidate Intake")
st.title("\U0001F4C4 Candidate Intake")

# --- Check JD ---
if not st.session_state.get("jd_profile"):
    st.warning("Build a role profile first.")
    st.stop()

if st.session_state.jd_profile.get("error"):
    st.error("The current role profile has an error. Rebuild it before evaluating candidates.")
    st.stop()

st.success(f"Role profile loaded: {st.session_state.jd_profile.get('primary_domain', '')} - "
           f"{st.session_state.jd_profile.get('role_level', '')}")

# --- File Upload ---
uploaded_files = st.file_uploader(
    "Upload candidate resumes (PDF or DOCX)",
    type=["pdf", "docx"],
    accept_multiple_files=True,
)

if uploaded_files:
    st.markdown(f"**{len(uploaded_files)} resume file(s) queued:**")
    for f in uploaded_files:
        st.markdown(f"- \u2705 {f.name}")

st.markdown("---")

# --- Process Button ---
if st.button("Evaluate Candidates", type="primary", disabled=not uploaded_files):
    from resume_extractor import extract_from_resume
    from integrator import process_all_candidates

    jd_text = st.session_state.jd_text

    # Step 1: Extract resume data
    resumes_raw = []
    extract_status = st.status("Reading resumes and profile links...", expanded=True)

    for i, f in enumerate(uploaded_files):
        with extract_status:
            st.write(f"Reading {f.name}...")
            data = extract_from_resume(f.read(), f.name)
            f.seek(0)  # Reset for potential re-read

            gh_icon = "\u2705" if data["github_username"] else "\u274C"
            lc_icon = "\u2705" if data["leetcode_username"] else "\u274C"
            st.write(f"  {gh_icon} GitHub: {data['github_username'] or 'Not Found'}")
            gh_repos = data.get("github_repos", [])
            if gh_repos:
                st.write(f"  \u2705 Repos found: {', '.join(r['repo'] for r in gh_repos)}")
            st.write(f"  {lc_icon} LeetCode: {data['leetcode_username'] or 'Not Found'}")
            st.write(f"  \u2705 Skills: {len(data['skills'])} found")
            resumes_raw.append(data)

    extract_status.update(label=f"Extracted {len(resumes_raw)} resumes", state="complete")
    st.session_state.resumes_raw = resumes_raw
    persist_state(st)

    # Step 2: Process candidates
    progress_bar = st.progress(0, text="Evaluating candidates...")
    status_text = st.empty()

    def progress_cb(idx, total, msg):
        pct = min((idx + 1) / max(total, 1), 1.0)
        progress_bar.progress(pct, text=msg)
        status_text.text(msg)

    results = process_all_candidates(resumes_raw, jd_text, progress_callback=progress_cb)
    st.session_state.results = results
    persist_state(st)

    progress_bar.progress(1.0, text="Evaluation complete.")
    st.success(f"Evaluated {len(results)} candidates. Open the Leaderboard for the ranked view.")

    # Quick preview
    if results:
        st.markdown("### Intake Preview")
        for r in results[:5]:
            st.markdown(
                f"{score_marker(r['final_score'])} **#{r['rank']} {r['candidate_name']}** - "
                f"GitHub: {r['github_score']:.0f} | LeetCode: {r['leetcode_score']:.0f} | "
                f"Resume: {r['resume_score']:.0f} | **Final: {r['final_score']:.1f}**"
            )
