"""Role profile input and parsing page."""

import streamlit as st
from app_state import bootstrap_state, persist_state, render_sidebar_controls

st.set_page_config(page_title="Role Profile", page_icon="\U0001F4CB", layout="wide")
bootstrap_state(st)
render_sidebar_controls(st, title="Role Profile")
st.title("\U0001F4CB Role Profile Builder")
st.markdown("Create the role signal used to evaluate resumes, GitHub work, and LeetCode history.")

# --- Input Methods ---
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Paste Role Description")
    jd_input = st.text_area(
        "Role Description",
        value=st.session_state.get("jd_text", ""),
        height=350,
        placeholder="Paste the complete role description here...",
    )

with col_right:
    st.subheader("Upload Source File")
    uploaded_jd = st.file_uploader("Upload role file (.txt or .pdf)", type=["txt", "pdf"])
    if uploaded_jd:
        if uploaded_jd.name.endswith(".txt"):
            jd_input = uploaded_jd.read().decode("utf-8", errors="replace")
            st.success(f"Loaded: {uploaded_jd.name}")
        elif uploaded_jd.name.endswith(".pdf"):
            try:
                import pdfplumber, io
                with pdfplumber.open(io.BytesIO(uploaded_jd.read())) as pdf:
                    jd_input = "\n\n".join(p.extract_text() or "" for p in pdf.pages)
                st.success(f"Loaded: {uploaded_jd.name}")
            except Exception as e:
                st.error(f"PDF extraction failed: {e}")

st.markdown("---")

# --- Parse Button ---
if st.button("Build Role Profile", type="primary"):
    if not jd_input or len(jd_input.strip()) < 10:
        st.error("Please provide the role description first.")
    else:
        with st.spinner("Building role profile..."):
            try:
                from integrator import parse_jd
                profile = parse_jd(jd_input.strip())
                st.session_state.jd_text = jd_input.strip()
                st.session_state.jd_profile = profile
                persist_state(st)
                if profile.get("error"):
                    st.warning(f"Role parsing had issues: {profile['error']}")
                else:
                    st.success("Role profile built successfully.")
            except Exception as e:
                st.session_state.jd_profile = None
                st.error(f"Parsing failed: {e}")

# --- Display Parsed JD ---
profile = st.session_state.get("jd_profile")
if profile and not profile.get("error"):
    st.markdown("---")
    st.subheader("Role Signal Summary")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Primary Domain", profile.get("primary_domain", "Unknown"))
    with c2:
        st.metric("Role Level", profile.get("role_level", "Unknown"))
    with c3:
        st.metric("Core Skills Count", len(profile.get("core_skills", [])))

    st.markdown("**Core Skills:**")
    skills = profile.get("core_skills", [])
    if skills:
        badges = " ".join(f'`{s}`' for s in skills)
        st.markdown(badges)
    else:
        st.info("No specific skills were extracted.")

    preferred = profile.get("preferred_tools", [])
    if preferred:
        st.markdown("**Preferred Signals:**")
        st.markdown(" ".join(f'`{s}`' for s in preferred))

    st.markdown("**Role Responsibilities:**")
    for r in profile.get("responsibilities", [])[:5]:
        st.markdown(f"- {r}")
elif profile and profile.get("error"):
    st.warning(f"Role parsing had issues: {profile['error']}")
