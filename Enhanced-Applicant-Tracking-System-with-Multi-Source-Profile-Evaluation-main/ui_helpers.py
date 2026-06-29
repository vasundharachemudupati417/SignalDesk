"""Small presentation helpers shared by the Streamlit pages."""


def score_band(score: float) -> str:
    if score >= 75:
        return "Priority"
    if score >= 50:
        return "Review"
    return "Needs Evidence"


def score_marker(score: float) -> str:
    if score >= 75:
        return "[HIGH]"
    if score >= 50:
        return "[MID]"
    return "[LOW]"


def band_color(score: float) -> str:
    if score >= 75:
        return "green"
    if score >= 50:
        return "orange"
    return "red"


def result_rows(results: list) -> list:
    rows = []
    for item in results:
        rows.append({
            "Rank": item["rank"],
            "Candidate": item["candidate_name"],
            "Email": item["email"],
            "GitHub": item["github_score"],
            "LeetCode": item["leetcode_score"],
            "Resume": item["resume_score"],
            "Final": item["final_score"],
            "Band": item.get("score_band", score_band(item["final_score"])),
            "Notes": ", ".join(item["flags"]) if item["flags"] else "-",
        })
    return rows
