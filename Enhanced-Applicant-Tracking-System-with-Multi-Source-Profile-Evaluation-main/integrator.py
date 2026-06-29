"""
Candidate evaluation coordinator.

This module keeps the public Streamlit contract stable while routing each
resume through the GitHub, LeetCode, and resume-matching analyzers.
"""

import sys
import os
import logging
import importlib.util

# app/ package lives alongside this file
APP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app")
if APP_PATH not in sys.path:
    sys.path.insert(0, APP_PATH)

logger = logging.getLogger("ats_app.integrator")

SCORE_WEIGHTS = {
    "github": 0.45,
    "leetcode": 0.30,
    "resume": 0.25,
}

EMPTY_SCORE = {"score": 0, "details": {}, "error": None}


def _load_module(name, filepath):
    """Load a Python module from an explicit file path to avoid name collisions."""
    spec = importlib.util.spec_from_file_location(name, filepath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# --- GitHub module (app/main.py loaded as 'github_main') ---
GITHUB_MODULE_AVAILABLE = False
analyze_github_profile = None
build_jd_profile = None
_compute_resume_score = None
extract_experience = None
extract_education = None
normalize_skills = None
extract_skills = None
ScoreResult = None

try:
    _gh_main = _load_module("github_main", os.path.join(APP_PATH, "main.py"))
    analyze_github_profile = _gh_main.analyze_github_profile
    build_jd_profile = _gh_main.build_jd_profile
    _compute_resume_score = _gh_main.compute_resume_score
    extract_experience = _gh_main.extract_experience
    extract_education = _gh_main.extract_education

    from analyzers import normalize_skills, extract_skills, ScoreResult
    GITHUB_MODULE_AVAILABLE = True
except Exception as e:
    logger.warning(f"GitHub module not available: {e}")

# --- LeetCode module (app/) ---
LEETCODE_MODULE_AVAILABLE = False
try:
    from evaluation_engine import CandidateEvaluationPipeline
    from data_engine import CandidateDataCollector
    LEETCODE_MODULE_AVAILABLE = True
except Exception as e:
    logger.warning(f"LeetCode module not available: {e}")


def parse_jd(jd_text: str) -> dict:
    """Parse job description into structured profile."""
    if not GITHUB_MODULE_AVAILABLE:
        return {"core_skills": [], "primary_domain": "Unknown", "role_level": "Unknown", "error": "Module not available"}
    try:
        return build_jd_profile(jd_text)
    except Exception as e:
        logger.error(f"JD parsing failed: {e}")
        return {"core_skills": [], "primary_domain": "Unknown", "role_level": "Unknown", "error": str(e)}


def _blank_score(error: str = None) -> dict:
    """Return a fresh score payload so callers can safely mutate details."""
    payload = dict(EMPTY_SCORE)
    payload["details"] = {}
    payload["error"] = error
    return payload


def _short_error(prefix: str, error: str) -> str:
    return f"{prefix}: {str(error)[:50]}"


def _weighted_total(github_score: float, leetcode_score: float, resume_score: float) -> float:
    score = (
        SCORE_WEIGHTS["github"] * github_score
        + SCORE_WEIGHTS["leetcode"] * leetcode_score
        + SCORE_WEIGHTS["resume"] * resume_score
    )
    return round(score, 2)


def _score_band(score: float) -> str:
    if score >= 75:
        return "Priority"
    if score >= 50:
        return "Review"
    return "Needs Evidence"


def _skill_gap(resume_skills: list, jd_profile: dict) -> tuple:
    jd_skills = {s.lower() for s in jd_profile.get("core_skills", [])}
    candidate_skills = {s.lower() for s in resume_skills}
    return sorted(jd_skills & candidate_skills), sorted(jd_skills - candidate_skills)


def get_github_score(username: str, jd_text: str, repo_urls: list = None) -> dict:
    """Run GitHub profile analysis. Returns dict with score, details, error.
    If repo_urls is provided, only those specific repos are analyzed."""
    if not GITHUB_MODULE_AVAILABLE:
        return {"score": 0, "details": {}, "error": "GitHub module not available"}
    if not username:
        return {"score": 0, "details": {}, "error": "No username provided"}
    try:
        result = analyze_github_profile(
            username, jd_text, top_k=5, repo_urls=repo_urls or None
        )
        gh_score_data = result.get("github_score", {})
        score = gh_score_data.get("score", 0) if isinstance(gh_score_data, dict) else float(gh_score_data)
        return {"score": round(score, 1), "details": result, "error": None}
    except Exception as e:
        logger.error(f"GitHub analysis failed for {username}: {e}")
        return {"score": 0, "details": {}, "error": str(e)}


def get_leetcode_score(username: str, jd_text: str) -> dict:
    """Run LeetCode profile analysis. Returns dict with score, details, error."""
    if not LEETCODE_MODULE_AVAILABLE:
        return {"score": 0, "details": {}, "error": "LeetCode module not available"}
    if not username:
        return {"score": 0, "details": {}, "error": "No username provided"}

    try:
        pipeline = CandidateEvaluationPipeline(use_ml_models=False)
        collector = CandidateDataCollector(username)
        logger.info(f"Fetching LeetCode profile for: {username}")
        profile = collector.collect_profile_data()

        if not profile:
            logger.warning(f"LeetCode API returned no data for {username}")
            return {"score": 0, "details": {}, "error": f"Could not fetch LeetCode profile for {username}. Check if username is correct."}

        # Log what we got
        submit_stats = profile.get("submitStatsGlobal", {}).get("acSubmissionNum", [])
        total_solved = sum(s.get("count", 0) for s in submit_stats if s.get("difficulty") != "All")
        logger.info(f"LeetCode {username}: {total_solved} problems solved")

        report = pipeline.evaluate_candidate(
            leetcode_profile=profile,
            job_description=jd_text,
            candidate_name=username,
        )

        lc_analysis = report.get("leetcode_analysis", {})
        skill_score = lc_analysis.get("skill_score", 0)
        logger.info(f"LeetCode {username}: skill_score={skill_score}, mode={report.get('evaluation_mode', 'unknown')}")

        return {"score": round(skill_score, 1), "details": report, "error": None}
    except Exception as e:
        logger.error(f"LeetCode analysis failed for {username}: {e}", exc_info=True)
        return {"score": 0, "details": {}, "error": str(e)}


def get_resume_score(resume_data: dict, jd_profile: dict) -> dict:
    """Calculate resume-JD match score."""
    if not GITHUB_MODULE_AVAILABLE:
        return {"score": 0, "details": {}, "error": "Module not available"}
    try:
        skills = resume_data.get("skills", [])
        experience = resume_data.get("experience", {"estimated_years": 0, "companies": []})
        education = resume_data.get("education", [])
        result = _compute_resume_score(skills, experience, education, jd_profile)
        return {"score": round(result.score, 1), "details": result.to_dict(), "error": None}
    except Exception as e:
        logger.error(f"Resume scoring failed: {e}")
        return {"score": 0, "details": {}, "error": str(e)}


def process_candidate(resume_data: dict, jd_text: str, jd_profile: dict) -> dict:
    """Process a single candidate through the full pipeline."""
    name = resume_data.get("candidate_name", "Unknown")
    email = resume_data.get("email", "")
    gh_user = resume_data.get("github_username", "")
    lc_user = resume_data.get("leetcode_username", "")

    gh_repos = resume_data.get("github_repos", [])
    if gh_user:
        gh_result = get_github_score(gh_user, jd_text, repo_urls=gh_repos)
    else:
        gh_result = _blank_score()

    if lc_user:
        lc_result = get_leetcode_score(lc_user, jd_text)
    else:
        lc_result = _blank_score()

    resume_result = get_resume_score(resume_data, jd_profile)

    gh_score = gh_result["score"]
    lc_score = lc_result["score"]
    res_score = resume_result["score"]
    final = _weighted_total(gh_score, lc_score, res_score)

    flags = []
    if not gh_user:
        flags.append("GitHub Not Found")
    elif gh_result.get("error"):
        flags.append(_short_error("GitHub Error", gh_result["error"]))
    if not lc_user:
        flags.append("LeetCode Not Found")
    elif lc_result.get("error"):
        flags.append(_short_error("LeetCode Error", lc_result["error"]))

    matched, missing = _skill_gap(resume_data.get("skills", []), jd_profile)

    return {
        "candidate_name": name,
        "email": email,
        "github_url": resume_data.get("github_url", ""),
        "github_username": gh_user,
        "leetcode_url": resume_data.get("leetcode_url", ""),
        "leetcode_username": lc_user,
        "github_score": gh_score,
        "leetcode_score": lc_score,
        "resume_score": res_score,
        "final_score": final,
        "score_band": _score_band(final),
        "rank": 0,
        "flags": flags,
        "skills_matched": matched,
        "skills_missing": missing,
        "github_details": gh_result.get("details", {}),
        "leetcode_details": lc_result.get("details", {}),
        "resume_data": resume_data,
}


def _failed_candidate_result(resume_data: dict, error: Exception) -> dict:
    name = resume_data.get("candidate_name", "Unknown")
    return {
        "candidate_name": name,
        "email": resume_data.get("email", ""),
        "github_url": "",
        "github_username": "",
        "leetcode_url": "",
        "leetcode_username": "",
        "github_score": 0,
        "leetcode_score": 0,
        "resume_score": 0,
        "final_score": 0,
        "score_band": _score_band(0),
        "rank": 0,
        "flags": [f"Processing Error: {str(error)[:60]}"],
        "skills_matched": [],
        "skills_missing": [],
        "github_details": {},
        "leetcode_details": {},
        "resume_data": resume_data,
    }


def process_all_candidates(resumes: list, jd_text: str, progress_callback=None) -> list:
    """
    Process all candidates, rank by final_score.
    progress_callback(index, total, status_message) for Streamlit UI updates.
    """
    jd_profile = parse_jd(jd_text)
    results = []
    total = len(resumes)

    for i, resume_data in enumerate(resumes):
        name = resume_data.get("candidate_name", f"Candidate {i+1}")
        if progress_callback:
            progress_callback(i, total, f"Processing {name}...")

        try:
            result = process_candidate(resume_data, jd_text, jd_profile)
            results.append(result)
        except Exception as e:
            logger.error(f"Failed to process {name}: {e}")
            results.append(_failed_candidate_result(resume_data, e))

    # Sort and rank
    results.sort(key=lambda x: x["final_score"], reverse=True)
    for i, r in enumerate(results):
        r["rank"] = i + 1

    if progress_callback:
        progress_callback(total, total, "All candidates processed!")

    return results
