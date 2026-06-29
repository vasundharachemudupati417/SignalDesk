"""Export ranked candidate results."""

import streamlit as st
import pandas as pd
import json
from app_state import bootstrap_state, render_sidebar_controls
from ui_helpers import band_color, result_rows

st.set_page_config(page_title="Export Package", page_icon="\U0001F4E5", layout="wide")
bootstrap_state(st)
render_sidebar_controls(st, title="Export Package")
st.title("\U0001F4E5 Export Package")

results = st.session_state.get("results", [])
if not results:
    st.info("No candidates evaluated yet.")
    st.stop()

# --- Preview ---
st.subheader("Preview")
df = pd.DataFrame(result_rows(results))
st.dataframe(df, use_container_width=True)
st.subheader("Candidate Evidence Reports")

for r in results:
    score_color = band_color(r["final_score"])
    band = r.get("score_band", "Review")
    with st.expander(f":{score_color}[#{r['rank']} {r['candidate_name']}] - Final: {r['final_score']:.1f} ({band})"):
        # Basic info
        st.markdown(f"**Email:** {r['email'] or 'N/A'}")
        st.markdown(f"**GitHub:** {r['github_url'] or 'Not Found'} | **LeetCode:** {r['leetcode_url'] or 'Not Found'}")

        # Score summary
        st.markdown("#### Score Breakdown")
        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("GitHub", f"{r['github_score']:.1f}")
        sc2.metric("LeetCode", f"{r['leetcode_score']:.1f}")
        sc3.metric("Resume", f"{r['resume_score']:.1f}")
        sc4.metric("Final", f"{r['final_score']:.1f}")

        # Flags
        if r["flags"]:
            st.markdown("**Flags:** " + " | ".join(f"`{f}`" for f in r["flags"]))

        # Skills
        if r["skills_matched"] or r["skills_missing"]:
            st.markdown("#### Skills Alignment")
            if r["skills_matched"]:
                st.markdown("**Matched:** " + ", ".join(f"`{s}`" for s in r["skills_matched"]))
            if r["skills_missing"]:
                st.markdown("**Missing:** " + ", ".join(f"`{s}`" for s in r["skills_missing"]))

        # GitHub repos analyzed
        gh_details = r.get("github_details", {})
        repo_details = gh_details.get("repo_details", [])
        if repo_details:
            st.markdown("#### GitHub Evidence Reviewed")
            for repo in repo_details:
                name = repo.get("repo_name", "Unknown")
                url = repo.get("repo_url", "")
                jd = repo.get("repo_jd_score", 0)
                rel = repo.get("relevance_score", 0)
                qual = repo.get("quality_score", 0)
                auth = repo.get("authorship", 0)
                rec = repo.get("recency_weight", 0)
                scale = repo.get("scale_score", 0)
                matched = repo.get("matched_skills", [])
                fork = repo.get("is_fork", False)

                icon = "green" if jd >= 60 else "orange" if jd >= 40 else "red"
                st.markdown(
                    f":{icon}[**{name}**] &nbsp; JD: **{jd:.1f}** | "
                    f"Relevance: {rel:.1f} | Quality: {qual:.1f} | "
                    f"Scale: {scale:.1f} | Auth: {auth:.2f} | Recency: {rec:.2f}"
                    f"{' | Fork' if fork else ''}"
                )
                if matched:
                    st.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;Skills: {', '.join(matched)}")

            # Evidence
            evidence = gh_details.get("evidence", [])
            if evidence:
                st.markdown("**GitHub Score Evidence:**")
                for e in evidence:
                    st.text(f"  {e}")

        # LeetCode details
        lc_details = r.get("leetcode_details", {})
        lc_analysis = lc_details.get("leetcode_analysis", {})
        if lc_analysis:
            st.markdown("#### LeetCode Signal")
            diff = lc_analysis.get("difficulty_metrics", {})
            if diff:
                st.markdown(
                    f"**Problems Solved:** Easy: {diff.get('easy_count', 0)} | "
                    f"Medium: {diff.get('medium_count', 0)} | "
                    f"Hard: {diff.get('hard_count', 0)} | "
                    f"Total: {diff.get('total_solved', 0)}"
                )
            topic_align = lc_analysis.get("topic_alignment", {})
            if topic_align:
                coverage = topic_align.get("jd_topic_coverage", 0)
                alignment = topic_align.get("jd_alignment_score", 0)
                st.markdown(f"**JD Topic Coverage:** {coverage:.0f}% | **Alignment Score:** {alignment:.1f}")
                matched_topics = topic_align.get("matched_topics", [])
                if matched_topics:
                    st.markdown(f"**Matched Topics:** {', '.join(matched_topics)}")
            st.markdown(
                f"**Capability:** {lc_analysis.get('capability_classification', 'N/A')} | "
                f"**Confidence:** {lc_analysis.get('confidence_level', 'N/A')} | "
                f"**Segment:** {lc_analysis.get('candidate_segment', 'N/A')}"
            )

        # Final decision from LeetCode
        final_dec = lc_details.get("final_decision", {})
        if final_dec:
            st.markdown("#### LeetCode Assessment")
            st.markdown(f"**Rating:** {final_dec.get('suitability_rating', 'N/A')}")
            st.markdown(f"**Recommendation:** {final_dec.get('recommendation', 'N/A')}")
            strengths = final_dec.get("strengths", [])
            if strengths:
                st.markdown("**Strengths:** " + " | ".join(strengths))
            weaknesses = final_dec.get("weaknesses", [])
            if weaknesses:
                st.markdown("**Weaknesses:** " + " | ".join(weaknesses))

st.markdown("---")

# --- Download Buttons ---
st.subheader("Download Package")
col1, col2, col3, col4 = st.columns(4)

# CSV
with col1:
    csv_data = df.to_csv(index=False)
    st.download_button(
        label="Download CSV",
        data=csv_data,
        file_name="candidate_signal_board.csv",
        mime="text/csv",
    )

# JSON (full details)
with col2:
    export_data = []
    for r in results:
        entry = {
            "rank": r["rank"],
            "candidate_name": r["candidate_name"],
            "email": r["email"],
            "github_url": r["github_url"],
            "leetcode_url": r["leetcode_url"],
            "scores": {
                "github": r["github_score"],
                "leetcode": r["leetcode_score"],
                "resume": r["resume_score"],
                "final": r["final_score"],
            },
            "decision_band": r.get("score_band", "Review"),
            "flags": r["flags"],
            "skills_matched": r["skills_matched"],
            "skills_missing": r["skills_missing"],
            "github_repos_analyzed": [],
            "leetcode_summary": {},
        }
        # Add repo details
        gh_d = r.get("github_details", {})
        for repo in gh_d.get("repo_details", []):
            entry["github_repos_analyzed"].append({
                "name": repo.get("repo_name", ""),
                "url": repo.get("repo_url", ""),
                "jd_score": repo.get("repo_jd_score", 0),
                "relevance": repo.get("relevance_score", 0),
                "quality": repo.get("quality_score", 0),
                "scale": repo.get("scale_score", 0),
                "authorship": repo.get("authorship", 0),
                "recency": repo.get("recency_weight", 0),
                "matched_skills": repo.get("matched_skills", []),
            })
        # Add LeetCode summary
        lc_d = r.get("leetcode_details", {})
        lc_a = lc_d.get("leetcode_analysis", {})
        if lc_a:
            entry["leetcode_summary"] = {
                "skill_score": lc_a.get("skill_score", 0),
                "capability": lc_a.get("capability_classification", ""),
                "difficulty": lc_a.get("difficulty_metrics", {}),
                "topic_alignment": lc_a.get("topic_alignment", {}),
            }
        export_data.append(entry)

    json_str = json.dumps(export_data, indent=2, ensure_ascii=False)
    st.download_button(
        label="Download JSON",
        data=json_str,
        file_name="candidate_signal_package.json",
        mime="application/json",
    )

# Text Report
with col3:
    def generate_text_report() -> str:
        lines = []
        lines.append("=" * 80)
        lines.append("CANDIDATE SIGNAL PACKAGE")
        lines.append("=" * 80)
        lines.append(f"Total Candidates: {len(results)}")
        avg = sum(r["final_score"] for r in results) / len(results)
        lines.append(f"Average Final Score: {avg:.1f}")
        lines.append("Score Blend: GitHub 45% | LeetCode 30% | Resume 25%")
        lines.append("")

        # Summary table
        lines.append("-" * 80)
        lines.append(f"{'#':<4} {'Name':<25} {'Band':<16} {'GitHub':>8} {'LC':>8} {'Resume':>8} {'Final':>8}")
        lines.append("-" * 80)
        for r in results:
            lines.append(
                f"{r['rank']:<4} {r['candidate_name']:<25} {r.get('score_band', 'Review'):<16} "
                f"{r['github_score']:>8.1f} {r['leetcode_score']:>8.1f} "
                f"{r['resume_score']:>8.1f} {r['final_score']:>8.1f}"
            )
        lines.append("")

        # Per candidate
        for r in results:
            lines.append("=" * 80)
            lines.append(f"#{r['rank']} - {r['candidate_name']}")
            lines.append("=" * 80)
            lines.append(f"Email:    {r['email'] or 'N/A'}")
            lines.append(f"GitHub:   {r['github_url'] or 'Not Found'}")
            lines.append(f"LeetCode: {r['leetcode_url'] or 'Not Found'}")
            lines.append(f"Band:     {r.get('score_band', 'Review')}")
            lines.append("")
            lines.append(f"  GitHub Score:   {r['github_score']:6.1f}")
            lines.append(f"  LeetCode Score: {r['leetcode_score']:6.1f}")
            lines.append(f"  Resume Score:   {r['resume_score']:6.1f}")
            lines.append(f"  FINAL SCORE:    {r['final_score']:6.1f}")
            lines.append("")

            if r["flags"]:
                lines.append("  Flags:")
                for f in r["flags"]:
                    lines.append(f"    - {f}")
                lines.append("")

            if r["skills_matched"]:
                lines.append(f"  Matched Skills: {', '.join(r['skills_matched'])}")
            if r["skills_missing"]:
                lines.append(f"  Missing Skills: {', '.join(r['skills_missing'])}")
            lines.append("")

            # GitHub repos
            gh_details = r.get("github_details", {})
            repo_details = gh_details.get("repo_details", [])
            if repo_details:
                lines.append("  GitHub Evidence Reviewed:")
                lines.append(f"  {'Repo':<40} {'JD':>6} {'Rel':>6} {'Qual':>6} {'Scale':>6} {'Auth':>6} {'Rec':>6}")
                lines.append("  " + "-" * 76)
                for repo in repo_details:
                    name = repo.get("repo_name", "?")
                    if len(name) > 38:
                        name = name[:35] + "..."
                    lines.append(
                        f"  {name:<40} "
                        f"{repo.get('repo_jd_score', 0):>6.1f} "
                        f"{repo.get('relevance_score', 0):>6.1f} "
                        f"{repo.get('quality_score', 0):>6.1f} "
                        f"{repo.get('scale_score', 0):>6.1f} "
                        f"{repo.get('authorship', 0):>6.2f} "
                        f"{repo.get('recency_weight', 0):>6.2f}"
                    )
                    matched = repo.get("matched_skills", [])
                    if matched:
                        lines.append(f"    Skills: {', '.join(matched)}")
                lines.append("")

                evidence = gh_details.get("evidence", [])
                if evidence:
                    lines.append("  Score Evidence:")
                    for e in evidence:
                        lines.append(f"    {e}")
                    lines.append("")

            # LeetCode details
            lc_d = r.get("leetcode_details", {})
            lc_a = lc_d.get("leetcode_analysis", {})
            if lc_a:
                lines.append("  LeetCode Signal:")
                diff = lc_a.get("difficulty_metrics", {})
                if diff:
                    lines.append(
                        f"    Easy: {diff.get('easy_count', 0)} | "
                        f"Medium: {diff.get('medium_count', 0)} | "
                        f"Hard: {diff.get('hard_count', 0)} | "
                        f"Total: {diff.get('total_solved', 0)}"
                    )
                lines.append(f"    Capability: {lc_a.get('capability_classification', 'N/A')}")
                lines.append(f"    Confidence: {lc_a.get('confidence_level', 'N/A')}")
                lines.append(f"    Segment: {lc_a.get('candidate_segment', 'N/A')}")
                topic = lc_a.get("topic_alignment", {})
                matched_topics = topic.get("matched_topics", [])
                if matched_topics:
                    lines.append(f"    Matched Topics: {', '.join(matched_topics)}")
                lines.append("")

            final_dec = lc_d.get("final_decision", {})
            if final_dec:
                lines.append("  Final Assessment:")
                lines.append(f"    Rating: {final_dec.get('suitability_rating', 'N/A')}")
                lines.append(f"    Recommendation: {final_dec.get('recommendation', 'N/A')}")
                strengths = final_dec.get("strengths", [])
                if strengths:
                    lines.append(f"    Strengths: {', '.join(strengths)}")
                weaknesses = final_dec.get("weaknesses", [])
                if weaknesses:
                    lines.append(f"    Weaknesses: {', '.join(weaknesses)}")
                lines.append("")

        lines.append("=" * 80)
        lines.append("END OF PACKAGE")
        lines.append("=" * 80)
        return "\n".join(lines)

    report_text = generate_text_report()
    st.download_button(
        label="Download Text Report",
        data=report_text,
        file_name="candidate_signal_report.txt",
        mime="text/plain",
    )

# PDF
with col4:
    def generate_pdf() -> bytes:
        try:
            from fpdf import FPDF
        except ImportError:
            return b""

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)

        # Title page
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 20)
        pdf.cell(0, 20, "Candidate Signal Package", new_x="LMARGIN", new_y="NEXT", align="C")
        pdf.set_font("Helvetica", "", 12)
        pdf.cell(0, 10, f"Total Candidates: {len(results)}", new_x="LMARGIN", new_y="NEXT", align="C")
        avg = sum(r["final_score"] for r in results) / len(results)
        pdf.cell(0, 10, f"Average Final Score: {avg:.1f}", new_x="LMARGIN", new_y="NEXT", align="C")
        pdf.ln(10)

        # Summary table
        pdf.set_font("Helvetica", "B", 10)
        col_widths = [12, 45, 55, 20, 22, 20, 20]
        headers = ["#", "Name", "Email", "GH", "LC", "Res", "Final"]
        for w, h in zip(col_widths, headers):
            pdf.cell(w, 8, h, border=1, align="C")
        pdf.ln()

        pdf.set_font("Helvetica", "", 9)
        for r in results:
            vals = [
                str(r["rank"]),
                r["candidate_name"][:20],
                (r["email"] or "")[:25],
                f"{r['github_score']:.0f}",
                f"{r['leetcode_score']:.0f}",
                f"{r['resume_score']:.0f}",
                f"{r['final_score']:.1f}",
            ]
            for w, v in zip(col_widths, vals):
                pdf.cell(w, 7, v, border=1, align="C")
            pdf.ln()

        # Per-candidate detail pages
        for r in results:
            pdf.add_page()
            pdf.set_font("Helvetica", "B", 14)
            pdf.cell(0, 10, f"#{r['rank']} - {r['candidate_name']}", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 10)
            pdf.cell(0, 7, f"Email: {r['email']}", new_x="LMARGIN", new_y="NEXT")
            pdf.cell(0, 7, f"GitHub: {r['github_url'] or 'Not Found'}", new_x="LMARGIN", new_y="NEXT")
            pdf.cell(0, 7, f"LeetCode: {r['leetcode_url'] or 'Not Found'}", new_x="LMARGIN", new_y="NEXT")
            pdf.cell(0, 7, f"Band: {r.get('score_band', 'Review')}", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(3)

            # Scores
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(0, 8, "Scores:", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 10)
            pdf.cell(0, 7, f"  GitHub: {r['github_score']:.1f}  |  LeetCode: {r['leetcode_score']:.1f}  |  Resume: {r['resume_score']:.1f}  |  Final: {r['final_score']:.1f}", new_x="LMARGIN", new_y="NEXT")

            # Flags
            if r["flags"]:
                pdf.ln(2)
                pdf.set_font("Helvetica", "B", 10)
                pdf.cell(0, 7, "Flags:", new_x="LMARGIN", new_y="NEXT")
                pdf.set_font("Helvetica", "", 9)
                for flag in r["flags"]:
                    pdf.cell(0, 6, f"  - {flag}", new_x="LMARGIN", new_y="NEXT")

            # Skills
            if r["skills_matched"]:
                pdf.ln(2)
                pdf.set_font("Helvetica", "B", 10)
                pdf.cell(0, 7, "Matched Skills:", new_x="LMARGIN", new_y="NEXT")
                pdf.set_font("Helvetica", "", 9)
                skills_text = ", ".join(r["skills_matched"])
                pdf.multi_cell(0, 6, f"  {skills_text}")

            if r["skills_missing"]:
                pdf.set_font("Helvetica", "B", 10)
                pdf.cell(0, 7, "Missing Skills:", new_x="LMARGIN", new_y="NEXT")
                pdf.set_font("Helvetica", "", 9)
                skills_text = ", ".join(r["skills_missing"])
                pdf.multi_cell(0, 6, f"  {skills_text}")

            # GitHub repos
            gh_details = r.get("github_details", {})
            repo_details = gh_details.get("repo_details", [])
            if repo_details:
                pdf.ln(3)
                pdf.set_font("Helvetica", "B", 11)
                pdf.cell(0, 8, "GitHub Evidence Reviewed:", new_x="LMARGIN", new_y="NEXT")

                # Repo table header
                pdf.set_font("Helvetica", "B", 8)
                rw = [55, 18, 18, 18, 18, 18, 18]
                rh = ["Repo", "JD", "Rel", "Qual", "Scale", "Auth", "Rec"]
                for w, h in zip(rw, rh):
                    pdf.cell(w, 7, h, border=1, align="C")
                pdf.ln()

                pdf.set_font("Helvetica", "", 8)
                for repo in repo_details:
                    name = repo.get("repo_name", "?")
                    if len(name) > 28:
                        name = name[:25] + "..."
                    vals = [
                        name,
                        f"{repo.get('repo_jd_score', 0):.1f}",
                        f"{repo.get('relevance_score', 0):.1f}",
                        f"{repo.get('quality_score', 0):.1f}",
                        f"{repo.get('scale_score', 0):.1f}",
                        f"{repo.get('authorship', 0):.2f}",
                        f"{repo.get('recency_weight', 0):.2f}",
                    ]
                    for w, v in zip(rw, vals):
                        pdf.cell(w, 6, v, border=1, align="C")
                    pdf.ln()

            # LeetCode details
            lc_d = r.get("leetcode_details", {})
            lc_a = lc_d.get("leetcode_analysis", {})
            if lc_a:
                pdf.ln(3)
                pdf.set_font("Helvetica", "B", 11)
                pdf.cell(0, 8, "LeetCode Signal:", new_x="LMARGIN", new_y="NEXT")
                pdf.set_font("Helvetica", "", 9)
                diff = lc_a.get("difficulty_metrics", {})
                if diff:
                    pdf.cell(0, 6, f"  Easy: {diff.get('easy_count', 0)}  |  Medium: {diff.get('medium_count', 0)}  |  Hard: {diff.get('hard_count', 0)}  |  Total: {diff.get('total_solved', 0)}", new_x="LMARGIN", new_y="NEXT")
                pdf.cell(0, 6, f"  Capability: {lc_a.get('capability_classification', 'N/A')}  |  Confidence: {lc_a.get('confidence_level', 'N/A')}", new_x="LMARGIN", new_y="NEXT")

            # Final decision
            final_dec = lc_d.get("final_decision", {})
            if final_dec:
                pdf.ln(3)
                pdf.set_font("Helvetica", "B", 11)
                pdf.cell(0, 8, "Final Assessment:", new_x="LMARGIN", new_y="NEXT")
                pdf.set_font("Helvetica", "", 9)
                pdf.cell(0, 6, f"  Rating: {final_dec.get('suitability_rating', 'N/A')}", new_x="LMARGIN", new_y="NEXT")
                rec = final_dec.get("recommendation", "N/A")
                if len(rec) > 90:
                    pdf.multi_cell(0, 6, f"  Recommendation: {rec}")
                else:
                    pdf.cell(0, 6, f"  Recommendation: {rec}", new_x="LMARGIN", new_y="NEXT")

        return bytes(pdf.output())

    pdf_bytes = generate_pdf()
    if pdf_bytes:
        st.download_button(
            label="Download PDF Report",
            data=pdf_bytes,
            file_name="candidate_signal_report.pdf",
            mime="application/pdf",
        )
    else:
        st.button("Download PDF Report (install fpdf2)", disabled=True)
