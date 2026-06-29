"""
main.py
───────
Combined orchestration module — merges 11 pipeline modules into a single file.

Modules combined (in order):
  1. report_builder    — Report assembly
  2. repo_profiler     — Repo profiling
  3. jd_profiler       — JD profiling
  4. matcher           — Relevance matching
  5. explainer         — Explanation generation
  6. leetcode_analyzer — LeetCode analysis
  7. resume_parser     — Resume PDF parsing
  8. ats_scorer        — ATS scoring
  9. profile_analyzer  — Multi-repo profile analysis
 10. intelligence_engine — Intelligence orchestrator
 11. analyzer          — Main CLI entry point
"""

# ═══════════════════════════════════════════════════════════════════════
# STDLIB IMPORTS (deduplicated)
# ═══════════════════════════════════════════════════════════════════════

import sys
import json
import re
import time
import logging
import argparse
from typing import Any, Optional
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# ═══════════════════════════════════════════════════════════════════════
# EXTERNAL IMPORTS (remapped)
# ═══════════════════════════════════════════════════════════════════════

from github_client import (
    get_repo_metadata,
    get_languages,
    get_contributors,
    get_commits,
    get_issues,
    get_pulls,
    get_tree,
    parse_repo,
    paginate,
    API,
    fetch_all_files,
)

from analyzers import (
    normalize_skills,
    detect_domains,
    extract_skills,
    detect_role_level,
    extract_responsibilities,
    create_embeddings,
    ScoreResult,
    normalize_score,
    compute_relevance_score,
    compute_quality_score,
    compute_scale_impact_score,
    compute_repo_jd_score,
    compute_github_score,
    compute_final_ats_score,
    analyze_authorship,
    create_code_embeddings,
    detect_project_scale,
)

from analyzers import calculate_metrics
from config import config, logger

# ═══════════════════════════════════════════════════════════════════════
# OPTIONAL EXTERNAL DEPENDENCIES
# ═══════════════════════════════════════════════════════════════════════

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

PDFPLUMBER_AVAILABLE = False
PYPDF2_AVAILABLE = False

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    pass

try:
    from PyPDF2 import PdfReader
    PYPDF2_AVAILABLE = True
except ImportError:
    pass


# ═══════════════════════════════════════════════════════════════════════
# REPORT BUILDER (was report_builder.py)
# ═══════════════════════════════════════════════════════════════════════

_report_builder_logger = logging.getLogger("repo_intelligence.report_builder")


def build_report(
    meta: dict,
    languages: dict,
    contributors: list,
    commits: list,
    issues: list,
    pulls: list,
    tree: list,
    files: dict[str, str],
    metrics: dict
) -> dict[str, Any]:
    """
    Build complete analysis report.

    Returns:
        Complete structured report dict
    """
    _report_builder_logger.info("Building final report...")

    open_issues = [i for i in issues if i.get("state") == "open"]
    closed_issues = [i for i in issues if i.get("state") == "closed"]
    open_prs = [p for p in pulls if p.get("state") == "open"]
    closed_prs = [p for p in pulls if p.get("state") == "closed"]

    dirs = [i for i in tree if i.get("type") == "tree"]
    blobs = [i for i in tree if i.get("type") == "blob"]

    report = {
        # -- 1. Repository Overview --
        "repository": {
            "name": meta.get("name"),
            "full_name": meta.get("full_name"),
            "owner": meta.get("owner", {}).get("login"),
            "description": meta.get("description"),
            "topics": meta.get("topics", []),
            "license": (meta.get("license") or {}).get("name"),
            "visibility": "public" if not meta.get("private") else "private",
            "default_branch": meta.get("default_branch"),
            "created_at": meta.get("created_at"),
            "updated_at": meta.get("updated_at"),
            "homepage": meta.get("homepage"),
        },

        # -- 2. Popularity --
        "popularity": {
            "stars": meta.get("stargazers_count", 0),
            "forks": meta.get("forks_count", 0),
            "watchers": meta.get("watchers_count", 0),
            "open_issues": len(open_issues),
            "closed_issues": len(closed_issues),
            "open_prs": len(open_prs),
            "closed_prs": len(closed_prs),
        },

        # -- 3. Contributors --
        "contributors": {
            "count": len(contributors),
            "list": [
                {
                    "login": c.get("login"),
                    "contributions": c.get("contributions"),
                    "avatar_url": c.get("avatar_url"),
                }
                for c in contributors[:20]
            ],
        },

        "commits": {
            "total_count": len(commits),
        },

        # -- 4. Tech Stack --
        "tech_stack": {
            "languages": _language_percentages(languages),
            "detected_frameworks": {
                "frontend": metrics.get("frontend", {}),
                "backend_routes": len(metrics.get("routes", [])),
            },
            "dependencies": metrics.get("dependencies", []),
        },

        # -- 5. Structure --
        "structure": {
            "total_directories": len(dirs),
            "total_files_in_tree": len(blobs),
            "files_analyzed": len(files),
            "entry_points": metrics.get("entry_points", []),
            "tree": tree,
        },

        # -- 6-15. Analysis Categories --
        "architecture": metrics.get("architecture", {}),
        "api_routes": metrics.get("routes", []),
        "frontend": metrics.get("frontend", {}),
        "dependency_analysis": {
            "total_dependencies": len(metrics.get("dependencies", [])),
            "dependencies": metrics.get("dependencies", []),
        },
        "code_quality": {
            "totals": metrics.get("totals", {}),
            "per_file_metrics": {
                path: {k: v for k, v in info.items()}
                for path, info in metrics.get("per_file", {}).items()
            },
            "code_elements_summary": {
                "total_functions": sum(
                    len(info.get("elements", {}).get("functions", []))
                    for info in metrics.get("per_file", {}).values()
                ) if "per_file" in metrics else 0,
                "total_classes": sum(
                    len(info.get("elements", {}).get("classes", []))
                    for info in metrics.get("per_file", {}).values()
                ) if "per_file" in metrics else 0,
            },
            "duplicates": metrics.get("duplicates", []),
            "ast_quality": metrics.get("ast_quality", {}),
            "static_analysis": metrics.get("static_analysis", {}),
        },
        "bugs_and_risks": metrics.get("all_bugs", []),
        "security": metrics.get("all_security", []),
        "testing": metrics.get("testing", {}),
        "devops": metrics.get("devops", {}),
        "documentation": metrics.get("documentation", {}),
        "git_history": metrics.get("git_history", {}),

        # -- Maintainability --
        "maintainability_score": _maintainability_score(metrics),
    }

    _report_builder_logger.info("Report build complete")
    return report


def _language_percentages(languages: dict[str, int]) -> list[dict]:
    """Convert language bytes to percentages."""
    total = sum(languages.values()) or 1
    return sorted(
        [{"language": lang, "bytes": b, "percentage": round(b / total * 100, 1)}
         for lang, b in languages.items()],
        key=lambda x: -x["bytes"]
    )


def _maintainability_score(metrics: dict) -> str:
    """Calculate overall maintainability rating."""
    score = 100

    # Documentation
    dq = metrics.get("documentation", {}).get("readme_quality", "missing")
    score -= {"missing": 20, "minimal": 10, "good": 3, "comprehensive": 0}.get(dq, 10)

    # Tests
    if not metrics.get("testing", {}).get("has_tests", False):
        score -= 20

    # Security issues
    sec_count = len(metrics.get("all_security", []))
    score -= min(sec_count * 5, 30)

    # Bugs
    bug_count = len(metrics.get("all_bugs", []))
    score -= min(bug_count * 3, 15)

    # Comment ratio
    cr = metrics.get("documentation", {}).get("inline_comment_ratio", 0)
    if cr < 0.05:
        score -= 5

    score = max(score, 0)

    if score >= 75:
        return "high"
    if score >= 50:
        return "medium"
    return "low"


# ═══════════════════════════════════════════════════════════════════════
# REPO PROFILER (was repo_profiler.py)
# ═══════════════════════════════════════════════════════════════════════

_repo_profiler_logger = logging.getLogger("repo_intelligence.repo_profiler")


def build_repo_profile(report: dict) -> dict[str, Any]:
    """
    Build repository profile from analysis report.

    Args:
        report: Complete analysis report

    Returns:
        Repository profile dict
    """
    _repo_profiler_logger.info("Building repository profile...")

    app_info = _detect_application_type(report)
    maturity = _detect_maturity(report)
    domain_info = _detect_domain(report)
    complexity = _detect_complexity(report)

    # Extract primary language
    languages = report.get("tech_stack", {}).get("languages", [])
    primary_lang = languages[0]["language"] if languages else "Unknown"
    primary_lang = normalize_skills([primary_lang])[0] if languages else "Unknown"

    # Extract frameworks
    frameworks = _extract_frameworks(report)

    # Deployment readiness
    deployment_ready = (
        report.get("devops", {}).get("docker", False) and
        bool(report.get("devops", {}).get("ci_tools"))
    )

    # Intent summary for embeddings
    intent_summary = _build_intent_summary(report, app_info["app_type"], domain_info["primary_domain"])

    # Confidence score
    intent_confidence = _calculate_intent_confidence(report)

    profile = {
        "repo_intent": intent_summary,
        "domain": domain_info["primary_domain"],
        "sub_domains": domain_info["sub_domains"],
        "application_type": app_info["app_type"],
        "architecture": report.get("architecture", {}).get("style", "unknown"),
        "design_patterns": report.get("architecture", {}).get("patterns", []),
        "primary_language": primary_lang,
        "frameworks": frameworks,
        "deployment_ready": deployment_ready,
        "complexity_level": complexity,
        "engineering_maturity": maturity["tier"],
        "intent_confidence": intent_confidence,
        "_evidence": {
            "app_type_reason": app_info["evidence"],
            "maturity_signals": maturity["signals"],
            "domain_raw": domain_info["domains_raw"],
        },
    }

    _repo_profiler_logger.info(f"Profile: {app_info['app_type']} - {domain_info['primary_domain']}")
    return profile


def _detect_application_type(report: dict) -> dict:
    """Classify application type from signals."""
    routes = report.get("api_routes", [])
    frontend = report.get("frontend", {})
    structure = report.get("structure", {})
    entry_points = structure.get("entry_points", [])

    has_fe = bool(frontend.get("framework"))
    route_count = len(routes)

    # Check for backend/frontend directory structure (strong full-stack signal)
    tree = structure.get("tree", [])
    tree_paths = [item.get("path", "") for item in tree] if isinstance(tree, list) else []
    has_backend_dir = any(p.startswith("backend/") or p.startswith("server/") for p in tree_paths)
    has_frontend_dir = any(p.startswith("frontend/") or p.startswith("client/") for p in tree_paths)

    # Check for backend deps (express, django, flask, etc.)
    dep_analysis = report.get("dependency_analysis", {})
    if isinstance(dep_analysis, dict):
        deps = dep_analysis.get("dependencies", [])
    elif isinstance(dep_analysis, list):
        deps = dep_analysis
    else:
        deps = []
    if not deps:
        deps = report.get("tech_stack", {}).get("dependencies", [])
    dep_names = set()
    for d in deps:
        if isinstance(d, dict):
            dep_names.add(d.get("name", "").lower())
        elif isinstance(d, str):
            dep_names.add(d.lower())
    has_backend_framework = bool(dep_names & {"express", "fastapi", "django", "flask", "nestjs", "spring-boot", "koa", "hapi"})

    # Decision tree (improved)
    if has_fe and (route_count > 0 or has_backend_dir or has_backend_framework):
        app_type = "Full-Stack Application"
        evidence = f"Frontend ({frontend.get('framework')}) + Backend (routes={route_count}, backend_dir={has_backend_dir})"
    elif has_frontend_dir and has_backend_dir:
        app_type = "Full-Stack Application"
        evidence = f"Has frontend/ + backend/ directories"
    elif route_count > 5:
        app_type = "Backend API"
        evidence = f"{route_count} routes detected"
    elif route_count > 0 and has_backend_framework:
        app_type = "Backend API"
        evidence = f"{route_count} routes + backend framework"
    elif has_fe and route_count == 0:
        app_type = "Frontend Application"
        evidence = f"framework={frontend.get('framework')}, no routes"
    elif entry_points and not route_count:
        app_type = "Script/CLI Tool"
        evidence = f"entry points: {entry_points}"
    elif not entry_points and not route_count:
        app_type = "Library/Package"
        evidence = "no entry points, no routes"
    else:
        app_type = "Utility/Unknown"
        evidence = "mixed signals"

    return {"app_type": app_type, "evidence": evidence}


def _detect_maturity(report: dict) -> dict:
    """Engineering maturity tier from structural signals."""
    signals = []

    if report.get("testing", {}).get("has_tests", False):
        signals.append("tests")
    if report.get("devops", {}).get("ci_tools"):
        signals.append("CI/CD")
    if report.get("devops", {}).get("docker", False):
        signals.append("Docker")

    doc_quality = report.get("documentation", {}).get("readme_quality", "missing")
    if doc_quality in ("good", "comprehensive"):
        signals.append("docs")

    security_issues = len(report.get("security", []))
    if security_issues == 0:
        signals.append("clean-security")

    count = len(signals)
    tier = "High" if count >= 4 else "Medium" if count >= 2 else "Low"

    return {"tier": tier, "signals": signals, "signal_count": count}


def _detect_domain(report: dict) -> dict:
    """Domain from languages + dependencies + frontend/backend."""
    languages = [l.get("language", "") for l in report.get("tech_stack", {}).get("languages", [])]
    deps = [d.get("name", "") for d in report.get("tech_stack", {}).get("dependencies", [])]

    fe_fw = report.get("frontend", {}).get("framework")
    if fe_fw:
        languages.append(fe_fw)

    all_skills = normalize_skills(languages + deps)
    domains = detect_domains(all_skills)

    # Override for Full-Stack
    FE = {"React", "Vue", "Angular", "Svelte", "Next.js", "Nuxt"}
    BE = {"Django", "Flask", "FastAPI", "Express", "NestJS", "Spring", "Rails", "Laravel"}
    skill_set = set(all_skills)

    if (skill_set & FE) and (skill_set & BE):
        primary = "Full-Stack Web"
    else:
        primary = domains[0]["domain"] if domains else "General"

    return {
        "primary_domain": primary,
        "sub_domains": [d["domain"] for d in domains[:3] if d["domain"] != primary],
        "domains_raw": domains,
    }


def _detect_complexity(report: dict) -> str:
    """Complexity based on LOC + routes + functions."""
    loc = report.get("code_quality", {}).get("totals", {}).get("lines_of_code", 0)
    routes = len(report.get("api_routes", []))
    funcs = report.get("code_quality", {}).get("code_elements_summary", {}).get("total_functions", 0)

    score = 0
    if loc > 2000:
        score += 2
    elif loc > 500:
        score += 1

    if routes > 10:
        score += 2
    elif routes > 3:
        score += 1

    if funcs > 40:
        score += 2
    elif funcs > 10:
        score += 1

    if score >= 4:
        return "High"
    if score >= 2:
        return "Medium"
    return "Low"


def _extract_frameworks(report: dict) -> list[str]:
    """Extract framework list."""
    frameworks = []

    fe_fw = report.get("frontend", {}).get("framework")
    if fe_fw:
        frameworks.append(fe_fw)

    # Backend frameworks from dependencies
    backend_names = {
        "django", "flask", "fastapi", "express", "nestjs",
        "spring", "rails", "laravel", "asp.net"
    }

    for dep in report.get("tech_stack", {}).get("dependencies", []):
        name = dep.get("name", "").lower()
        if name in backend_names:
            frameworks.append(dep["name"])

    return normalize_skills(list(dict.fromkeys(frameworks)))


def _build_intent_summary(report: dict, app_type: str, domain: str) -> str:
    """Build natural language intent summary."""
    desc = report.get("repository", {}).get("description") or ""
    langs = ", ".join(l.get("language", "") for l in report.get("tech_stack", {}).get("languages", [])[:3])
    routes = len(report.get("api_routes", []))

    parts = [
        f"A {app_type.lower()} in the {domain.lower()} domain.",
        desc if desc else "",
        f"Written in {langs}." if langs else "",
        f"Exposes {routes} API routes." if routes else "",
    ]

    return " ".join(p for p in parts if p).strip()


def _calculate_intent_confidence(report: dict) -> float:
    """Calculate confidence in profile."""
    evidence_count = sum([
        bool(report.get("repository", {}).get("description")),
        bool(report.get("tech_stack", {}).get("languages")),
        bool(report.get("api_routes")),
        bool(report.get("frontend", {}).get("framework")),
        bool(report.get("tech_stack", {}).get("dependencies")),
        bool(report.get("architecture", {}).get("style")),
    ])

    return round(min(evidence_count / 6.0, 1.0), 2)


# ═══════════════════════════════════════════════════════════════════════
# JD PROFILER (was jd_profiler.py)
# ═══════════════════════════════════════════════════════════════════════

_jd_profiler_logger = logging.getLogger("repo_intelligence.jd_profiler")


def build_jd_profile(jd_text: str) -> dict[str, Any]:
    """
    Parse JD text into structured profile.

    Args:
        jd_text: Raw job description text

    Returns:
        JD profile dict
    """
    if not jd_text or not jd_text.strip():
        raise ValueError("Job description text is empty.")

    _jd_profiler_logger.info("Building JD profile...")

    # Expand short/vague JD text using role title mapping
    expanded_text = _expand_short_jd(jd_text)

    # Split sections
    sections = _split_required_preferred(expanded_text)

    # Extract skills
    req_result = extract_skills(sections["required"])
    pref_result = extract_skills(sections["preferred"])

    required_skills = normalize_skills(req_result["found"])
    preferred_skills = normalize_skills(pref_result["found"])

    all_skills = normalize_skills(req_result["found"] + pref_result["found"])
    core_skills = required_skills if required_skills else all_skills

    # Domain detection
    domains = detect_domains(all_skills)
    primary_domain = domains[0]["domain"] if domains else "General Engineering"

    # Full-Stack override
    FE = {"React", "Vue", "Angular", "Svelte", "Next.js", "Nuxt"}
    BE = {"Django", "Flask", "FastAPI", "Express", "NestJS", "Spring", "Rails", "Laravel"}
    has_fe = bool(set(all_skills) & FE)
    has_be = bool(set(all_skills) & BE)

    if has_fe and has_be:
        primary_domain = "Full-Stack Web"

    # Detect full-stack from JD text directly
    jd_lower = jd_text.lower()
    if "full stack" in jd_lower or "fullstack" in jd_lower or "full-stack" in jd_lower:
        primary_domain = "Full-Stack Web"

    # Role detection
    role_info = detect_role_level(expanded_text)

    # Responsibilities
    responsibilities = extract_responsibilities(expanded_text)

    # Maturity expectation
    maturity = _detect_maturity_expectation(expanded_text, role_info["level"])

    # Intent summary
    intent_summary = _build_jd_intent(primary_domain, core_skills, responsibilities)

    profile = {
        "jd_intent": intent_summary,
        "primary_domain": primary_domain,
        "sub_domains": [d["domain"] for d in domains[1:3]],
        "core_skills": core_skills,
        "preferred_tools": preferred_skills,
        "role_level": role_info["level"],
        "engineering_expectation": maturity,
        "maturity_level": maturity,
        "responsibilities": responsibilities,
        "_evidence": {
            "required_section_skills": req_result,
            "preferred_section_skills": pref_result,
            "role_evidence": role_info["evidence"],
            "domains_raw": domains,
        },
    }

    _jd_profiler_logger.info(f"JD Profile: {primary_domain} - {role_info['level']}")
    return profile


ROLE_SKILL_EXPANSION = {
    "full stack": "JavaScript, TypeScript, React, Vue, Angular, Node.js, Express, Django, Flask, FastAPI, "
                  "PostgreSQL, MongoDB, MySQL, REST, GraphQL, Docker, Git, CI/CD, HTML, CSS, AWS",
    "fullstack": "JavaScript, TypeScript, React, Vue, Angular, Node.js, Express, Django, Flask, FastAPI, "
                 "PostgreSQL, MongoDB, MySQL, REST, GraphQL, Docker, Git, CI/CD, HTML, CSS, AWS",
    "frontend": "JavaScript, TypeScript, React, Vue, Angular, HTML, CSS, Redux, Next.js, Git, REST",
    "backend": "Python, Java, Node.js, Express, Django, Flask, FastAPI, PostgreSQL, MongoDB, REST, Docker, Git",
    "data engineer": "Python, SQL, PostgreSQL, MongoDB, Pandas, NumPy, AWS, GCP, Docker, Kafka, Redis",
    "data scientist": "Python, Pandas, NumPy, Scikit-learn, TensorFlow, PyTorch, SQL, R, Docker",
    "devops": "Docker, Kubernetes, AWS, GCP, Azure, CI/CD, Terraform, Linux, Git, Python",
    "machine learning": "Python, TensorFlow, PyTorch, Scikit-learn, Pandas, NumPy, Docker, Git, SQL",
    "mobile": "Swift, Kotlin, React, JavaScript, TypeScript, Git, REST",
    "cloud": "AWS, GCP, Azure, Docker, Kubernetes, Terraform, CI/CD, Python, Linux, Git",
    "software engineer": "Python, Java, JavaScript, Git, Docker, REST, SQL, PostgreSQL, CI/CD",
    "python developer": "Python, Django, Flask, FastAPI, PostgreSQL, REST, Docker, Git, CI/CD",
    "java developer": "Java, Spring, PostgreSQL, MySQL, REST, Docker, Git, CI/CD, Kubernetes",
    "react developer": "React, JavaScript, TypeScript, Redux, HTML, CSS, REST, Git, Node.js",
}


def _expand_short_jd(jd_text: str) -> str:
    """Expand short/vague JD text into skill-enriched text for better matching."""
    stripped = jd_text.strip()
    # Only expand if JD is very short (< 100 chars, likely just a role title)
    if len(stripped) > 100:
        return jd_text

    jd_lower = stripped.lower()
    for role_key, skills in ROLE_SKILL_EXPANSION.items():
        if role_key in jd_lower:
            expanded = f"{stripped}\n\nExpected skills: {skills}"
            _jd_profiler_logger.info(f"Expanded short JD '{stripped}' with {role_key} skills")
            return expanded

    return jd_text


def _split_required_preferred(text: str) -> dict[str, str]:
    """Split JD into required vs preferred sections."""
    lower = text.lower()

    markers = ["nice to have", "preferred", "bonus", "plus", "advantageous"]
    pref_idx = len(text)

    for marker in markers:
        idx = lower.find(marker)
        if idx != -1 and idx < pref_idx:
            pref_idx = idx

    if pref_idx < len(text):
        return {
            "required": text[:pref_idx],
            "preferred": text[pref_idx:],
        }

    return {"required": text, "preferred": ""}


def _detect_maturity_expectation(text: str, role_level: str) -> str:
    """Infer expected maturity level."""
    lower = text.lower()

    if any(kw in lower for kw in ["production", "enterprise", "at scale"]):
        return "High"
    if any(kw in lower for kw in ["team project", "collaborative"]):
        return "Medium"
    if any(kw in lower for kw in ["learning", "school", "personal"]):
        return "Low"

    # Map role to maturity
    role_map = {
        "Staff/Principal": "High",
        "Lead": "High",
        "Senior": "High",
        "Mid": "Medium",
        "Junior": "Low",
    }

    return role_map.get(role_level, "Medium")


def _build_jd_intent(domain: str, skills: list[str], responsibilities: list[str]) -> str:
    """Build natural language JD intent."""
    skills_text = ", ".join(skills[:6])
    resp_text = responsibilities[0][:120] if responsibilities else ""

    parts = [
        f"Looking for a {domain.lower()} developer.",
        f"Key technologies: {skills_text}." if skills_text else "",
        resp_text if resp_text else "",
    ]

    return " ".join(p for p in parts if p).strip()


# ═══════════════════════════════════════════════════════════════════════
# MATCHER (was matcher.py)
# ═══════════════════════════════════════════════════════════════════════

_matcher_logger = logging.getLogger("repo_intelligence.matcher")

# Skill equivalence groups for partial matching
EQUIVALENCE_GROUPS = [
    {"Django", "Flask", "FastAPI"},
    {"Express", "NestJS"},
    {"React", "Vue", "Angular", "Svelte"},
    {"PostgreSQL", "MySQL", "SQL"},
    {"MongoDB", "DynamoDB"},
    {"AWS", "GCP", "Azure"},
    {"Docker", "Kubernetes"},
    {"pytest", "unittest", "Jest", "JUnit"},
]


def compute_relevance(
    repo_profile: dict,
    jd_profile: dict,
    report: dict,
    weights: Optional[dict[str, float]] = None
) -> dict[str, Any]:
    """
    Compute relevance score between repo and JD.

    Args:
        repo_profile: Repository profile
        jd_profile: Job description profile
        report: Full analysis report
        weights: Optional custom weights

    Returns:
        Relevance analysis dict
    """
    _matcher_logger.info("Computing relevance score...")

    if weights is None:
        weights = config.get_weights()

    # Four dimensions of matching
    domain_score = _score_domain_alignment(repo_profile, jd_profile)
    stack_score = _score_stack_alignment(repo_profile, jd_profile)
    maturity_score = _score_maturity_alignment(repo_profile, jd_profile)
    recency_score = _score_recency(report)

    # Weighted total
    total_score = (
        domain_score["score"] * weights["domain"] +
        stack_score["score"] * weights["stack"] +
        maturity_score["score"] * weights["maturity"] +
        recency_score["score"] * weights["recency"]
    )

    # Determine level
    level = "High" if total_score >= 70 else "Medium" if total_score >= 50 else "Low"

    # Extract matches and gaps
    matched_skills, partial_matches, gaps = _analyze_skill_alignment(repo_profile, jd_profile)

    relevance = {
        "relevance_score": round(total_score, 2),
        "relevance_level": level,
        "matched_skills": matched_skills,
        "partial_matches": partial_matches,
        "gaps": gaps,
        "positive_alignment": matched_skills + partial_matches,
        "_dimensions": {
            "domain": domain_score,
            "stack": stack_score,
            "maturity": maturity_score,
            "recency": recency_score,
        },
        "_weights": weights,
        "_preset": "default",
    }

    _matcher_logger.info(f"Relevance: {level} ({total_score:.1f}/100)")
    return relevance


def _score_domain_alignment(repo_profile: dict, jd_profile: dict) -> dict:
    """Score domain alignment dimension."""
    repo_domain = repo_profile.get("domain", "")
    jd_domain = jd_profile.get("primary_domain", "")

    # Semantic similarity
    embeddings = create_embeddings()
    repo_intent = repo_profile.get("repo_intent", "")
    jd_intent = jd_profile.get("jd_intent", "")

    intent_sim = embeddings.similarity(repo_intent, jd_intent) if repo_intent and jd_intent else 0.0

    # Exact domain match bonus
    exact_match = repo_domain.lower() == jd_domain.lower()

    # Calculate score
    score = intent_sim * 100
    if exact_match:
        score = min(100, score * 1.2)

    evidence = [
        f"Intent similarity: {intent_sim:.2f}",
        f"Domain match: {repo_domain} vs {jd_domain}",
    ]

    return {
        "score": round(score, 2),
        "evidence": evidence,
    }


def _score_stack_alignment(repo_profile: dict, jd_profile: dict) -> dict:
    """Score tech stack alignment."""
    repo_lang = repo_profile.get("primary_language", "")
    repo_frameworks = set(repo_profile.get("frameworks", []))

    jd_skills = set(jd_profile.get("core_skills", []))

    # Check matches
    matches = repo_frameworks & jd_skills
    if repo_lang in jd_skills:
        matches.add(repo_lang)

    # Score calculation
    overlap_ratio = len(matches) / len(jd_skills) if jd_skills else 0.0
    score = overlap_ratio * 100

    evidence = [
        f"Matched {len(matches)}/{len(jd_skills)} core skills",
        f"Primary language: {repo_lang}",
        f"Frameworks: {', '.join(repo_frameworks) if repo_frameworks else 'None'}",
    ]

    return {
        "score": round(score, 2),
        "evidence": evidence,
    }


def _score_maturity_alignment(repo_profile: dict, jd_profile: dict) -> dict:
    """Score engineering maturity alignment."""
    repo_maturity = repo_profile.get("engineering_maturity", "Low")
    jd_expectation = jd_profile.get("maturity_level", "Medium")

    # Maturity mapping
    maturity_map = {"Low": 1, "Medium": 2, "High": 3}

    repo_level = maturity_map.get(repo_maturity, 1)
    jd_level = maturity_map.get(jd_expectation, 2)

    # Score: perfect match = 100, one level off = 70, two levels = 40
    diff = abs(repo_level - jd_level)
    score = 100 if diff == 0 else 70 if diff == 1 else 40

    evidence = [
        f"Repo maturity: {repo_maturity}",
        f"JD expectation: {jd_expectation}",
    ]

    return {
        "score": score,
        "evidence": evidence,
    }


def _score_recency(report: dict) -> dict:
    """Score based on repository recency."""
    git_history = report.get("git_history", {})
    last_commit = git_history.get("last_commit", "")

    if not last_commit:
        return {"score": 50, "evidence": ["No commit history"]}

    try:
        last_date = datetime.fromisoformat(last_commit.replace('Z', '+00:00'))
        now = datetime.now(last_date.tzinfo)
        days_ago = (now - last_date).days

        # Score: <30 days = 100, <90 days = 80, <180 days = 60, <365 days = 40, else 20
        if days_ago < 30:
            score = 100
        elif days_ago < 90:
            score = 80
        elif days_ago < 180:
            score = 60
        elif days_ago < 365:
            score = 40
        else:
            score = 20

        evidence = [f"Last commit: {days_ago} days ago"]
    except:
        score = 50
        evidence = ["Could not parse commit date"]

    return {
        "score": score,
        "evidence": evidence,
    }


def compute_enhanced_relevance(
    repo_profile: dict,
    jd_profile: dict,
    report: dict,
    code_similarity: Optional[float] = None,
    quality_result: Optional[dict] = None,
    scale_result: Optional[dict] = None,
    authorship_result: Optional[dict] = None,
    error_result: Optional[dict] = None,
    copy_result: Optional[dict] = None,
    weights: Optional[dict[str, float]] = None,
) -> dict[str, Any]:
    """
    Enhanced relevance computation using all new scoring modules.

    Uses scoring_framework formulas:
      Relevance = 40% README + 40% Code + 20% Tech-stack
      Quality = 35% Static + 20% Complexity + 25% Tests + 20% ML
      RepoJDScore = 50% Relevance + 35% Quality + 15% Scale
    """
    # Base relevance from existing matcher
    base = compute_relevance(repo_profile, jd_profile, report, weights)

    # Enhanced relevance score
    readme_sim = base.get("_dimensions", {}).get("domain", {}).get("score", 50) / 100
    code_sim = code_similarity if code_similarity is not None else 0.0
    techstack = base.get("_dimensions", {}).get("stack", {}).get("score", 50) / 100

    relevance = compute_relevance_score(readme_sim, code_sim, techstack)

    # Quality score
    static_score = quality_result.get("static_score", 50) if quality_result else 50
    complexity_score = quality_result.get("complexity_score", 50) if quality_result else 50
    test_score = quality_result.get("test_score", 50) if quality_result else 50
    ml_quality = quality_result.get("ml_quality", 50) if quality_result else 50
    quality = compute_quality_score(static_score, complexity_score, test_score, ml_quality)

    # Scale score
    if scale_result and isinstance(scale_result, dict):
        scale = ScoreResult(score=scale_result.get("score", 0))
    elif scale_result and hasattr(scale_result, "score"):
        scale = scale_result
    else:
        scale = ScoreResult(score=0)

    # Repo-JD score
    repo_jd = compute_repo_jd_score(relevance, quality, scale)

    # Merge with base result
    enhanced = dict(base)
    enhanced["enhanced_scores"] = {
        "relevance": relevance.to_dict(),
        "quality": quality.to_dict(),
        "scale": scale.to_dict(),
        "repo_jd_score": repo_jd.to_dict(),
    }
    enhanced["repo_jd_score"] = repo_jd.score

    # Apply authorship adjustment
    if authorship_result:
        auth_score = authorship_result.get("authorship_score", 1.0)
        enhanced["authorship_adjusted_score"] = round(repo_jd.score * auth_score, 2)
        enhanced["authorship"] = authorship_result

    # Apply copy detection penalty
    if copy_result:
        originality = copy_result.get("originality_score", 100) / 100
        enhanced["originality_factor"] = originality

    # Error analysis
    if error_result:
        enhanced["error_analysis"] = {
            "error_frequency": error_result.get("error_frequency", 0),
            "recovery_rate": error_result.get("recovery_rate", 0),
            "learning_curve": error_result.get("learning_curve", {}),
            "score": error_result.get("score", 50),
        }

    return enhanced


def _analyze_skill_alignment(repo_profile: dict, jd_profile: dict) -> tuple[list, list, list]:
    """Analyze skill alignment in detail."""
    repo_skills = set(repo_profile.get("frameworks", []))
    repo_skills.add(repo_profile.get("primary_language", ""))
    repo_skills = {s.lower() for s in repo_skills if s}

    jd_skills = set(jd_profile.get("core_skills", []))
    jd_skills_lower = {s.lower() for s in jd_skills}

    # Exact matches
    matched = []
    for jd_skill in jd_skills:
        if jd_skill.lower() in repo_skills:
            matched.append(jd_skill)

    # Partial matches (via equivalence groups)
    partial = []
    for jd_skill in jd_skills:
        if jd_skill not in matched:
            for group in EQUIVALENCE_GROUPS:
                group_lower = {s.lower() for s in group}
                if jd_skill.lower() in group_lower:
                    # Check if repo has another skill from same group
                    repo_in_group = repo_skills & group_lower
                    if repo_in_group:
                        partial.append(f"{jd_skill} <- {list(repo_in_group)[0].title()}")
                        break

    # Gaps
    matched_lower = {m.lower() for m in matched}
    partial_jd = {p.split()[0].lower() for p in partial}
    gaps = [s for s in jd_skills if s.lower() not in matched_lower and s.lower() not in partial_jd]

    return matched, partial, gaps[:10]


# ═══════════════════════════════════════════════════════════════════════
# EXPLAINER (was explainer.py)
# ═══════════════════════════════════════════════════════════════════════

_explainer_logger = logging.getLogger("repo_intelligence.explainer")


def build_explanation(
    repo_profile: dict,
    jd_profile: dict,
    relevance_analysis: dict,
) -> str:
    """
    Build human-readable explanation of relevance score.

    Args:
        repo_profile: Repository profile
        jd_profile: JD profile
        relevance_analysis: Relevance analysis result

    Returns:
        Formatted explanation text
    """
    _explainer_logger.info("Building explanation...")

    lines = []

    # Header
    lines.extend(_build_header(repo_profile, jd_profile, relevance_analysis))

    # Why section
    lines.extend(_build_why_section(repo_profile, jd_profile, relevance_analysis))

    # Dimension breakdown
    lines.extend(_build_dimension_breakdown(relevance_analysis))

    # Skill alignment
    lines.extend(_build_skill_alignment(relevance_analysis))

    # Recommendation
    lines.extend(_build_recommendation(relevance_analysis, jd_profile))

    lines.append("=" * 70)

    explanation = "\n".join(lines)
    _explainer_logger.info("Explanation generated")

    return explanation


def _build_header(repo_profile: dict, jd_profile: dict, relevance: dict) -> list[str]:
    """Build header section."""
    score = relevance.get("relevance_score", 0)
    level = relevance.get("relevance_level", "Unknown")
    emoji = {"High": "G", "Medium": "Y", "Low": "R"}.get(level, "?")

    return [
        "=" * 70,
        "  REPOSITORY <-> JOB DESCRIPTION  --  RELEVANCE EXPLANATION",
        "=" * 70,
        "",
        f"  Overall Relevance   : [{emoji}]  {level}  ({score:.1f} / 100)",
        f"  Repo                : {repo_profile.get('application_type', '?')}  "
        f"-- {repo_profile.get('domain', '?')}",
        f"  JD Domain           : {jd_profile.get('primary_domain', '?')}  "
        f"-- {jd_profile.get('role_level', '?')}",
        "",
    ]


def _build_why_section(repo_profile: dict, jd_profile: dict, relevance: dict) -> list[str]:
    """Build why section."""
    level = relevance.get("relevance_level", "")
    repo_type = repo_profile.get("application_type", "repository")
    repo_dom = repo_profile.get("domain", "")
    jd_dom = jd_profile.get("primary_domain", "")
    maturity = repo_profile.get("engineering_maturity", "")

    lines = ["-" * 70, "  WHY THIS MATCH?", "-" * 70, ""]

    if level == "High":
        lines.append(
            f"  This {repo_type.lower()} is a strong match for the JD. "
            f"The repository operates in the '{repo_dom}' domain which aligns "
            f"well with the JD's '{jd_dom}' target. The technical stack and "
            f"engineering maturity ({maturity}) support the expectations of this role."
        )
    elif level == "Medium":
        lines.append(
            f"  This {repo_type.lower()} is a partial match for the JD. "
            f"The repository's '{repo_dom}' domain has meaningful overlap with "
            f"'{jd_dom}', and several key technologies align. However, some "
            f"skills or depth expected by the JD are not fully represented."
        )
    else:
        lines.append(
            f"  This {repo_type.lower()} has limited relevance to the JD. "
            f"The repository's '{repo_dom}' domain differs from the JD's "
            f"'{jd_dom}' target, and the technical stack overlap is minimal."
        )

    lines.append("")
    return lines


def _build_dimension_breakdown(relevance: dict) -> list[str]:
    """Build dimension breakdown section."""
    dims = relevance.get("_dimensions", {})
    weights = relevance.get("_weights", {})

    lines = ["-" * 70, "  DIMENSION BREAKDOWN", "-" * 70, ""]

    dim_labels = {
        "domain": ("Domain Alignment", "domain"),
        "stack": ("Stack Alignment", "stack"),
        "maturity": ("Maturity Alignment", "maturity"),
        "recency": ("Recency Signal", "recency"),
    }

    for key, (label, wkey) in dim_labels.items():
        dim = dims.get(key, {})
        score = dim.get("score", 0)
        w = weights.get(wkey, 0)
        contrib = round(score * w, 1)

        # Visual bar
        filled = int(score / 5)
        bar = "#" * filled + "-" * (20 - filled)

        lines.append(f"  {label:25s}  {bar}  {score:>5.1f}/100  "
                    f"(weight {w:.2f}, contributes {contrib:.1f})")

        # Evidence
        for ev in dim.get("evidence", [])[:2]:
            lines.append(f"      -> {ev}")
        lines.append("")

    return lines


def _build_skill_alignment(relevance: dict) -> list[str]:
    """Build skill alignment section."""
    matched = relevance.get("matched_skills", [])
    partial = relevance.get("partial_matches", [])
    gaps = relevance.get("gaps", [])

    lines = ["-" * 70, "  SKILL ALIGNMENT", "-" * 70, ""]

    if matched:
        lines.append("  [+] Exact Matches:")
        for m in matched:
            lines.append(f"      * {m}")
        lines.append("")

    if partial:
        lines.append("  [~] Partial Matches:")
        for p in partial:
            lines.append(f"      * {p}")
        lines.append("")

    if gaps:
        lines.append("  [-] Skill Gaps:")
        for g in gaps[:10]:
            lines.append(f"      * {g}")
        lines.append("")
    else:
        lines.append("  [-] No critical skill gaps detected.")
        lines.append("")

    return lines


def _build_recommendation(relevance: dict, jd_profile: dict) -> list[str]:
    """Build recommendation section."""
    level = relevance.get("relevance_level", "")
    gaps = relevance.get("gaps", [])

    lines = ["-" * 70, "  RECOMMENDATION", "-" * 70, ""]

    if level == "High":
        lines.append("  This repository demonstrates strong alignment with the role.")
        lines.append("  Consider it a positive signal in the candidate's portfolio.")
    elif level == "Medium":
        if gaps:
            lines.append("  Moderate alignment. The candidate may benefit from demonstrating")
            lines.append(f"  experience with: {', '.join(gaps[:3])}.")
        else:
            lines.append("  Moderate alignment. Deeper review of the codebase structure")
            lines.append("  may reveal additional relevant experience.")
    else:
        lines.append("  Limited alignment with this specific role. The repository may still")
        lines.append("  demonstrate valuable general engineering skills worth discussing.")

    lines.append("")
    return lines


# ── ENHANCED EXPLANATION (for new scoring dimensions) ─────────────────

def build_enhanced_explanation(
    repo_profile: dict,
    jd_profile: dict,
    relevance_analysis: dict,
) -> str:
    """
    Build explanation including new scoring dimensions.

    Includes: code quality, scale/impact, authorship, error patterns.
    """
    lines = []

    # Standard explanation
    lines.extend(_build_header(repo_profile, jd_profile, relevance_analysis))
    lines.extend(_build_why_section(repo_profile, jd_profile, relevance_analysis))
    lines.extend(_build_dimension_breakdown(relevance_analysis))

    # Enhanced scores section
    enhanced = relevance_analysis.get("enhanced_scores", {})
    if enhanced:
        lines.extend(_build_enhanced_scores(enhanced))

    # Authorship section
    authorship = relevance_analysis.get("authorship", {})
    if authorship:
        lines.extend(_build_authorship_section(authorship))

    # Error analysis section
    error_analysis = relevance_analysis.get("error_analysis", {})
    if error_analysis:
        lines.extend(_build_error_section(error_analysis))

    # Skill alignment
    lines.extend(_build_skill_alignment(relevance_analysis))

    # Recommendation
    lines.extend(_build_recommendation(relevance_analysis, jd_profile))
    lines.append("=" * 70)

    return "\n".join(lines)


def _build_enhanced_scores(enhanced: dict) -> list[str]:
    """Build enhanced scoring section."""
    lines = ["-" * 70, "  ENHANCED SCORING", "-" * 70, ""]

    for key, label in [
        ("relevance", "Relevance (README+Code+Tech)"),
        ("quality", "Quality (Static+Complexity+Tests)"),
        ("scale", "Scale/Impact"),
        ("repo_jd_score", "Repo->JD Score"),
    ]:
        data = enhanced.get(key, {})
        score = data.get("score", 0)
        filled = int(score / 5)
        bar = "#" * filled + "-" * (20 - filled)
        lines.append(f"  {label:35s}  {bar}  {score:>5.1f}/100")

        # Evidence
        for ev in data.get("evidence", [])[:2]:
            lines.append(f"      -> {ev}")

    lines.append("")
    return lines


def _build_authorship_section(authorship: dict) -> list[str]:
    """Build authorship section."""
    lines = ["-" * 70, "  AUTHORSHIP ANALYSIS", "-" * 70, ""]

    score = authorship.get("authorship_score", 0)
    pct = authorship.get("commit_percentage", 0)
    lines.append(f"  Authorship Score  : {score:.2f}")
    lines.append(f"  Commit Percentage : {pct:.0%}")

    for ev in authorship.get("evidence", [])[:3]:
        lines.append(f"    -> {ev}")

    lines.append("")
    return lines


def _build_error_section(error_analysis: dict) -> list[str]:
    """Build error analysis section."""
    lines = ["-" * 70, "  ERROR PATTERN ANALYSIS", "-" * 70, ""]

    freq = error_analysis.get("error_frequency", 0)
    recovery = error_analysis.get("recovery_rate", 0)
    curve = error_analysis.get("learning_curve", {})
    trend = curve.get("trend", "unknown")
    score = error_analysis.get("score", 50)

    lines.append(f"  Error Frequency  : {freq:.1%}")
    lines.append(f"  Recovery Rate    : {recovery:.1%}")
    lines.append(f"  Learning Curve   : {trend}")
    lines.append(f"  Error Score      : {score:.0f}/100")
    lines.append("")
    return lines


def build_profile_explanation(
    profile_result: dict,
    ats_result: dict,
) -> str:
    """Build explanation for multi-repo profile analysis."""
    lines = [
        "=" * 70,
        "  GITHUB PROFILE ANALYSIS -- CANDIDATE ASSESSMENT",
        "=" * 70,
        "",
    ]

    username = profile_result.get("username", "?")
    repos_analyzed = profile_result.get("repos_analyzed", 0)
    summary = profile_result.get("profile_summary", {})

    lines.append(f"  Candidate       : {username}")
    lines.append(f"  Repos Analyzed  : {repos_analyzed}")
    lines.append(f"  High Relevance  : {summary.get('high_relevance_repos', 0)} repos")
    lines.append(f"  Best Repo       : {summary.get('best_repo', 'N/A')}")
    lines.append("")

    # GitHub score
    gh_score = profile_result.get("github_score", {})
    gh_val = gh_score.get("score", 0) if isinstance(gh_score, dict) else 0

    filled = int(gh_val / 5)
    bar = "#" * filled + "-" * (20 - filled)
    lines.append(f"  GitHub Score     : {bar}  {gh_val:.1f}/100")
    lines.append("")

    # Top repos
    lines.append("-" * 70)
    lines.append("  TOP REPOSITORIES")
    lines.append("-" * 70)
    lines.append("")

    for r in profile_result.get("repo_details", [])[:5]:
        name = r.get("repo_name", "?")
        jd_score = r.get("repo_jd_score", 0)
        level = r.get("relevance_level", "?")
        mark = {"High": "[+]", "Medium": "[~]", "Low": "[-]"}.get(level, "[?]")
        lines.append(f"  {mark} {name}")
        lines.append(f"      JD Score: {jd_score:.1f}  |  Level: {level}")
        skills = r.get("matched_skills", [])
        if skills:
            lines.append(f"      Skills: {', '.join(skills[:5])}")
        lines.append("")

    # ATS score
    if ats_result:
        lines.append("-" * 70)
        lines.append("  FINAL ATS ASSESSMENT")
        lines.append("-" * 70)
        lines.append("")
        lines.append(f"  ATS Score       : {ats_result.get('ats_score', 0):.1f}/100")
        lines.append(f"  Candidate Tier  : {ats_result.get('candidate_tier', '?')}")
        lines.append(f"  Formula         : {ats_result.get('formula_used', 'standard')}")
        lines.append("")

        for rec in ats_result.get("recommendations", []):
            lines.append(f"    -> {rec}")
        lines.append("")

    lines.append("=" * 70)
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════
# LEETCODE ANALYZER (was leetcode_analyzer.py)
# ═══════════════════════════════════════════════════════════════════════

_leetcode_logger = logging.getLogger("repo_intelligence.leetcode")

LEETCODE_GRAPHQL_URL = "https://leetcode.com/graphql"


def analyze_leetcode(
    username: Optional[str] = None,
    manual_data: Optional[dict] = None,
) -> dict[str, Any]:
    """
    Analyze LeetCode profile.

    Args:
        username: LeetCode username (fetches via API)
        manual_data: Manual input dict with keys:
            total_solved, easy, medium, hard, contest_rating, acceptance_rate

    Returns:
        {profile, leetcode_score, score_result, evidence}
    """
    profile = None

    if manual_data:
        profile = _validate_manual_input(manual_data)
    elif username and REQUESTS_AVAILABLE:
        profile = fetch_leetcode_profile(username)

    if not profile:
        return {
            "profile": None,
            "leetcode_score": 0.0,
            "score_result": ScoreResult(score=0, evidence=["No LeetCode data available"]).to_dict(),
            "evidence": ["No LeetCode data available"],
        }

    score_result = compute_leetcode_score(profile)

    return {
        "profile": profile,
        "leetcode_score": score_result.score,
        "score_result": score_result.to_dict(),
        "evidence": score_result.evidence,
    }


def fetch_leetcode_profile(username: str) -> Optional[dict]:
    """Fetch LeetCode profile via public GraphQL API."""
    if not REQUESTS_AVAILABLE:
        _leetcode_logger.warning("requests not available for LeetCode API")
        return None

    query = """
    query getUserProfile($username: String!) {
        matchedUser(username: $username) {
            username
            submitStatsGlobal {
                acSubmissionNum {
                    difficulty
                    count
                }
            }
            profile {
                ranking
                reputation
            }
            userContestRanking {
                rating
                attendedContestsCount
                topPercentage
            }
        }
    }
    """

    try:
        response = requests.post(
            LEETCODE_GRAPHQL_URL,
            json={"query": query, "variables": {"username": username}},
            headers={"Content-Type": "application/json"},
            timeout=15,
        )

        if response.status_code != 200:
            _leetcode_logger.warning(f"LeetCode API returned {response.status_code}")
            return None

        data = response.json()
        user = data.get("data", {}).get("matchedUser")

        if not user:
            _leetcode_logger.warning(f"LeetCode user '{username}' not found")
            return None

        # Parse submission stats
        stats = {}
        for item in user.get("submitStatsGlobal", {}).get("acSubmissionNum", []):
            diff = item.get("difficulty", "").lower()
            count = item.get("count", 0)
            if diff == "all":
                stats["total_solved"] = count
            elif diff == "easy":
                stats["easy"] = count
            elif diff == "medium":
                stats["medium"] = count
            elif diff == "hard":
                stats["hard"] = count

        # Contest info
        contest = user.get("userContestRanking") or {}
        stats["contest_rating"] = contest.get("rating", 0)
        stats["contests_attended"] = contest.get("attendedContestsCount", 0)
        stats["top_percentage"] = contest.get("topPercentage", 0)

        # Profile info
        profile = user.get("profile", {})
        stats["ranking"] = profile.get("ranking", 0)

        stats["username"] = username
        return stats

    except Exception as e:
        _leetcode_logger.warning(f"LeetCode API fetch failed: {e}")
        return None


def compute_leetcode_score(profile: dict) -> ScoreResult:
    """
    Score formula:
      30% total problems solved (scaled)
      40% difficulty-weighted score
      30% contest rating (scaled)
    """
    total = profile.get("total_solved", 0)
    easy = profile.get("easy", 0)
    medium = profile.get("medium", 0)
    hard = profile.get("hard", 0)
    contest_rating = profile.get("contest_rating", 0)

    # Total solved component (30%)
    # 500+ solved = max score
    total_component = min(100, (total / 500) * 100) * 0.30

    # Difficulty-weighted component (40%)
    # Weights: easy=1, medium=3, hard=6
    # Max reference: 200 easy + 200 medium + 100 hard = 200 + 600 + 600 = 1400
    weighted_sum = easy * 1 + medium * 3 + hard * 6
    difficulty_component = min(100, (weighted_sum / 1400) * 100) * 0.40

    # Contest rating component (30%)
    # Rating ~1500 = average, ~2000 = good, ~2500 = excellent
    if contest_rating > 0:
        rating_score = min(100, ((contest_rating - 1200) / 1300) * 100)
        rating_score = max(0, rating_score)
    else:
        rating_score = 0
    contest_component = rating_score * 0.30

    score = normalize_score(total_component + difficulty_component + contest_component)

    return ScoreResult(
        score=score,
        evidence=[
            f"Total solved: {total} (Easy: {easy}, Medium: {medium}, Hard: {hard})",
            f"Difficulty-weighted score: {weighted_sum}",
            f"Contest rating: {contest_rating or 'N/A'}",
            f"Components: total={total_component:.1f}, difficulty={difficulty_component:.1f}, "
            f"contest={contest_component:.1f}",
        ],
        breakdown={
            "total_component": round(total_component, 2),
            "difficulty_component": round(difficulty_component, 2),
            "contest_component": round(contest_component, 2),
        },
    )


def _validate_manual_input(data: dict) -> dict:
    """Validate and normalize manually provided LeetCode data."""
    return {
        "total_solved": int(data.get("total_solved", 0)),
        "easy": int(data.get("easy", 0)),
        "medium": int(data.get("medium", 0)),
        "hard": int(data.get("hard", 0)),
        "contest_rating": float(data.get("contest_rating", 0)),
        "contests_attended": int(data.get("contests_attended", 0)),
        "acceptance_rate": float(data.get("acceptance_rate", 0)),
        "username": data.get("username", "manual_input"),
    }


# ═══════════════════════════════════════════════════════════════════════
# RESUME PARSER (was resume_parser.py)
# ═══════════════════════════════════════════════════════════════════════

_resume_logger = logging.getLogger("repo_intelligence.resume_parser")


def parse_resume(
    file_path: str,
    jd_profile: Optional[dict] = None,
) -> dict[str, Any]:
    """
    Parse PDF resume and extract structured information.

    Args:
        file_path: Path to PDF file
        jd_profile: Optional JD profile for matching

    Returns:
        {text, skills, experience_years, education, projects,
         resume_score, score_result, evidence}
    """
    path = Path(file_path)
    if not path.exists():
        return _empty_result(f"File not found: {file_path}")

    if not path.suffix.lower() == ".pdf":
        return _empty_result(f"Not a PDF file: {file_path}")

    # Extract text
    text = extract_text_from_pdf(str(path))
    if not text or len(text.strip()) < 50:
        return _empty_result("Could not extract text from PDF")

    # Extract components
    skills = extract_skills_from_resume(text)
    experience = extract_experience(text)
    education = extract_education(text)
    projects = extract_projects(text)

    # Compute resume score
    if jd_profile:
        score_result = compute_resume_score(
            skills, experience, education, jd_profile
        )
    else:
        score_result = ScoreResult(
            score=50.0,
            evidence=["No JD profile for matching -- base score applied"],
        )

    return {
        "text_length": len(text),
        "skills": skills,
        "experience": experience,
        "education": education,
        "projects": projects,
        "resume_score": score_result.score,
        "score_result": score_result.to_dict(),
        "evidence": score_result.evidence,
    }


def extract_text_from_pdf(file_path: str) -> str:
    """Extract text from PDF using best available library."""
    if PDFPLUMBER_AVAILABLE:
        return _extract_pdfplumber(file_path)
    elif PYPDF2_AVAILABLE:
        return _extract_pypdf2(file_path)
    else:
        _resume_logger.error("No PDF library available")
        return ""


def _extract_pdfplumber(file_path: str) -> str:
    """Extract text using pdfplumber."""
    try:
        text_parts = []
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
        return "\n\n".join(text_parts)
    except Exception as e:
        _resume_logger.error(f"pdfplumber extraction failed: {e}")
        if PYPDF2_AVAILABLE:
            return _extract_pypdf2(file_path)
        return ""


def _extract_pypdf2(file_path: str) -> str:
    """Extract text using PyPDF2."""
    try:
        reader = PdfReader(file_path)
        text_parts = []
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
        return "\n\n".join(text_parts)
    except Exception as e:
        _resume_logger.error(f"PyPDF2 extraction failed: {e}")
        return ""


def extract_skills_from_resume(text: str) -> list[str]:
    """Extract skills from resume text using NLP tools."""
    try:
        result = extract_skills(text)
        raw_skills = result.get("skills", [])
        return normalize_skills(raw_skills)
    except Exception as e:
        _resume_logger.warning(f"NLP skill extraction failed: {e}")
        return _fallback_skill_extraction(text)


def _fallback_skill_extraction(text: str) -> list[str]:
    """Basic regex skill extraction fallback."""
    known_skills = [
        "python", "javascript", "typescript", "java", "go", "rust", "c++",
        "react", "vue", "angular", "django", "flask", "fastapi", "express",
        "node.js", "docker", "kubernetes", "aws", "gcp", "azure",
        "postgresql", "mysql", "mongodb", "redis", "git", "linux",
        "tensorflow", "pytorch", "pandas", "numpy", "scikit-learn",
        "html", "css", "graphql", "rest", "sql",
    ]
    text_lower = text.lower()
    found = [s for s in known_skills if s in text_lower]
    return sorted(set(found))


def extract_experience(text: str) -> dict[str, Any]:
    """Extract years of experience and company information."""
    # Years of experience patterns
    year_patterns = [
        r'(\d+)\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp)',
        r'experience\s*:?\s*(\d+)\+?\s*(?:years?|yrs?)',
        r'(\d{4})\s*[-\u2013]\s*(?:present|current|now)',
        r'(\d{4})\s*[-\u2013]\s*(\d{4})',
    ]

    years_found = []
    for pattern in year_patterns[:2]:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for m in matches:
            try:
                years_found.append(int(m))
            except (ValueError, TypeError):
                pass

    # Date range extraction
    date_ranges = re.findall(r'(\d{4})\s*[-\u2013]\s*(?:present|current|now|\d{4})', text, re.IGNORECASE)
    if date_ranges:
        try:
            earliest = min(int(y) for y in date_ranges)
            total_years = datetime.now().year - earliest
            years_found.append(total_years)
        except (ValueError, TypeError):
            pass

    # Company names (heuristic -- lines with "at" or company-like patterns)
    companies = re.findall(
        r'(?:at|@)\s+([A-Z][A-Za-z\s&.]+?)(?:\s*[-\u2013,|]|\s*$)',
        text,
    )

    estimated_years = max(years_found) if years_found else 0

    return {
        "estimated_years": estimated_years,
        "companies": list(set(companies))[:10],
        "date_ranges": date_ranges[:10],
    }


DEGREE_PATTERNS = [
    (r'\b(Ph\.?D\.?|Doctor(?:ate)?)\b', "PhD"),
    (r'\b(M\.?S\.?|Master(?:\'?s)?|M\.?Tech|M\.?Sc)\b', "Masters"),
    (r'\b(B\.?S\.?|Bachelor(?:\'?s)?|B\.?Tech|B\.?E\.?|B\.?Sc)\b', "Bachelors"),
    (r'\b(Associate(?:\'?s)?)\b', "Associates"),
]


def extract_education(text: str) -> list[dict]:
    """Extract education information."""
    education = []

    for pattern, degree_type in DEGREE_PATTERNS:
        matches = re.finditer(pattern, text, re.IGNORECASE)
        for match in matches:
            # Try to find field of study nearby
            context = text[max(0, match.start() - 50):match.end() + 100]
            field_match = re.search(
                r'(?:in|of)\s+([A-Za-z\s]+?)(?:\s*[-\u2013,.|]|\s*$)',
                context,
            )
            field = field_match.group(1).strip() if field_match else ""

            # Try to find year
            year_match = re.search(r'20\d{2}|19\d{2}', context)
            year = int(year_match.group()) if year_match else None

            education.append({
                "degree": degree_type,
                "field": field[:50],
                "year": year,
            })

    # Deduplicate by degree type
    seen = set()
    unique_edu = []
    for edu in education:
        if edu["degree"] not in seen:
            seen.add(edu["degree"])
            unique_edu.append(edu)

    return unique_edu[:5]


def extract_projects(text: str) -> list[str]:
    """Extract project names/descriptions from resume."""
    # Look for "Projects" section
    project_section = re.search(
        r'(?:projects?|portfolio)\s*:?\s*\n([\s\S]*?)(?:\n(?:education|experience|skills|certif)|$)',
        text, re.IGNORECASE,
    )

    if project_section:
        section = project_section.group(1)
        # Extract bullet points or lines
        projects = re.findall(r'[*\-*]\s*(.+?)(?:\n|$)', section)
        if not projects:
            projects = [l.strip() for l in section.split("\n") if l.strip() and len(l.strip()) > 10]
        return projects[:10]

    return []


def compute_resume_score(
    skills: list[str],
    experience: dict,
    education: list[dict],
    jd_profile: dict,
) -> ScoreResult:
    """Match resume to JD -> ResumeScore 0-100."""
    jd_skills = set(s.lower() for s in jd_profile.get("core_skills", []))
    resume_skills = set(s.lower() for s in skills)

    # Skill match (50%)
    if jd_skills:
        matched = jd_skills & resume_skills
        skill_score = (len(matched) / len(jd_skills)) * 100
    else:
        skill_score = 50.0
    skill_component = skill_score * 0.50

    # Experience match (30%)
    years = experience.get("estimated_years", 0)
    role_level = jd_profile.get("role_level", "Mid")

    expected_years = {
        "Junior": 1, "Mid": 3, "Senior": 5, "Lead": 8, "Staff/Principal": 10
    }.get(role_level, 3)

    if years >= expected_years:
        exp_score = 100
    elif years > 0:
        exp_score = (years / expected_years) * 100
    else:
        exp_score = 30  # No experience data
    exp_component = exp_score * 0.30

    # Education (20%)
    edu_score = 40  # Base
    for edu in education:
        degree = edu.get("degree", "")
        if degree == "PhD":
            edu_score = max(edu_score, 100)
        elif degree == "Masters":
            edu_score = max(edu_score, 85)
        elif degree == "Bachelors":
            edu_score = max(edu_score, 70)
    edu_component = edu_score * 0.20

    score = normalize_score(skill_component + exp_component + edu_component)

    evidence = [
        f"Skill match: {len(jd_skills & resume_skills)}/{len(jd_skills)} JD skills found",
        f"Experience: {years} years (expected {expected_years} for {role_level})",
        f"Education: {education[0]['degree'] if education else 'Not detected'}",
    ]

    return ScoreResult(
        score=score,
        evidence=evidence,
        breakdown={
            "skill_match": round(skill_component, 2),
            "experience_match": round(exp_component, 2),
            "education_match": round(edu_component, 2),
        },
    )


def _empty_result(reason: str) -> dict[str, Any]:
    """Return empty result with reason."""
    return {
        "text_length": 0,
        "skills": [],
        "experience": {"estimated_years": 0, "companies": []},
        "education": [],
        "projects": [],
        "resume_score": 0.0,
        "score_result": ScoreResult(score=0, evidence=[reason]).to_dict(),
        "evidence": [reason],
    }


# ═══════════════════════════════════════════════════════════════════════
# ATS SCORER (was ats_scorer.py)
# ═══════════════════════════════════════════════════════════════════════

_ats_logger = logging.getLogger("repo_intelligence.ats_scorer")


def compute_ats_score(
    github_result: dict,
    leetcode_result: Optional[dict] = None,
    resume_result: Optional[dict] = None,
    formula: str = "standard",
) -> dict[str, Any]:
    """
    Final ATS score combining all components.

    Args:
        github_result: Output from profile_analyzer or intelligence_engine
        leetcode_result: Output from leetcode_analyzer (optional)
        resume_result: Output from resume_parser (optional)
        formula: "standard" or "role_based"

    Returns:
        {ats_score, formula_used, component_scores, evidence, explanation,
         candidate_tier, recommendations}
    """
    # Extract GitHub score
    github_score_data = github_result.get("github_score", {})
    if isinstance(github_score_data, dict):
        github_score = github_score_data.get("score", 0)
    else:
        github_score = float(github_score_data)

    # Extract LeetCode score
    leetcode_score = 0.0
    if leetcode_result:
        leetcode_score = leetcode_result.get("leetcode_score", 0)

    # Extract Resume score
    resume_score = None
    if resume_result:
        resume_score = resume_result.get("resume_score", 0)

    # Compute consistency score from GitHub data
    consistency_score = compute_consistency_score(github_result)

    # Choose formula
    if formula == "role_based" and resume_score is not None:
        final = compute_final_ats_score(
            github_score=github_score,
            leetcode_score=leetcode_score,
            resume_score=resume_score,
            formula="role_based",
        )
    else:
        final = compute_final_ats_score(
            github_score=github_score,
            leetcode_score=leetcode_score,
            consistency_score=consistency_score,
            formula="standard",
        )

    # Determine candidate tier
    tier = _determine_tier(final.score)

    # Generate recommendations
    recommendations = _generate_recommendations(
        final.score, github_score, leetcode_score,
        resume_score, consistency_score,
    )

    # Build explanation
    explanation = _build_ats_explanation(
        final, github_score, leetcode_score,
        resume_score, consistency_score, formula, tier,
    )

    return {
        "ats_score": final.score,
        "formula_used": formula,
        "candidate_tier": tier,
        "component_scores": {
            "github": round(github_score, 1),
            "leetcode": round(leetcode_score, 1),
            "consistency": round(consistency_score, 1),
            "resume": round(resume_score, 1) if resume_score is not None else None,
        },
        "score_result": final.to_dict(),
        "evidence": final.evidence,
        "explanation": explanation,
        "recommendations": recommendations,
    }


def compute_consistency_score(github_result: dict) -> float:
    """
    Consistency score from commit regularity and project diversity.

    Evaluates:
      - Commit regularity across repos
      - Project diversity (different domains/technologies)
      - Growth over time
    """
    repo_details = github_result.get("repo_details", [])
    if not repo_details:
        return 30.0

    # Commit regularity: check if repos have recent activity
    active_repos = sum(1 for r in repo_details if r.get("recency_weight", 0) > 0.5)
    activity_ratio = active_repos / len(repo_details)

    # Project diversity: unique technologies
    all_skills = set()
    for r in repo_details:
        all_skills.update(r.get("matched_skills", []))
    diversity = min(1.0, len(all_skills) / 10)  # 10 unique skills = max diversity

    # Score range quality
    scores = [r.get("repo_jd_score", 0) for r in repo_details]
    avg_score = sum(scores) / len(scores) if scores else 0
    score_quality = min(1.0, avg_score / 70)

    # Combine
    consistency = (
        activity_ratio * 40 +
        diversity * 30 +
        score_quality * 30
    )

    return round(normalize_score(consistency), 1)


def _determine_tier(score: float) -> str:
    """Determine candidate tier from ATS score."""
    if score >= 80:
        return "Strong Hire"
    elif score >= 65:
        return "Hire"
    elif score >= 50:
        return "Lean Hire"
    elif score >= 35:
        return "Lean No Hire"
    else:
        return "No Hire"


def _generate_recommendations(
    ats_score: float,
    github: float,
    leetcode: float,
    resume: Optional[float],
    consistency: float,
) -> list[str]:
    """Generate actionable recommendations."""
    recs = []

    if ats_score >= 70:
        recs.append("Strong candidate -- proceed to technical interview")
    elif ats_score >= 50:
        recs.append("Moderate candidate -- consider supplementary assessment")
    else:
        recs.append("Below threshold -- review may not be warranted for this role")

    if github < 40:
        recs.append("GitHub portfolio lacks JD-relevant projects -- ask about private repos or work experience")
    if leetcode < 30 and leetcode > 0:
        recs.append("LeetCode activity is limited -- may need algorithm assessment")
    elif leetcode == 0:
        recs.append("No LeetCode data -- consider coding challenge in interview")
    if consistency < 30:
        recs.append("Low activity consistency -- verify current engagement and availability")
    if resume is not None and resume < 40:
        recs.append("Resume-JD skill gap -- clarify transferable experience in screening")

    return recs


def _build_ats_explanation(
    final: ScoreResult,
    github: float,
    leetcode: float,
    resume: Optional[float],
    consistency: float,
    formula: str,
    tier: str,
) -> str:
    """Build human-readable ATS explanation."""
    lines = [
        "=" * 60,
        "  ATS CANDIDATE ASSESSMENT",
        "=" * 60,
        "",
        f"  Final ATS Score : {final.score:.1f} / 100",
        f"  Candidate Tier  : {tier}",
        f"  Formula         : {formula}",
        "",
        "-" * 60,
        "  COMPONENT BREAKDOWN",
        "-" * 60,
        "",
    ]

    # Component bars
    components = [
        ("GitHub Portfolio", github),
        ("LeetCode", leetcode),
    ]
    if formula == "role_based" and resume is not None:
        components.append(("Resume Match", resume))
    else:
        components.append(("Consistency", consistency))

    for name, score in components:
        filled = int(score / 5)
        bar = "#" * filled + "-" * (20 - filled)
        lines.append(f"  {name:20s}  {bar}  {score:>5.1f}/100")

    lines.append("")
    lines.extend(["  " + e for e in final.evidence])
    lines.append("")
    lines.append("=" * 60)

    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════
# PROFILE ANALYZER (was profile_analyzer.py)
# ═══════════════════════════════════════════════════════════════════════

_profile_analyzer_logger = logging.getLogger("repo_intelligence.profile_analyzer")


def analyze_github_profile(
    username: str,
    jd_text: str,
    top_k: int = 5,
    max_repos: int = None,
    weights: Optional[dict] = None,
    repo_urls: list[dict] = None,
) -> dict[str, Any]:
    """
    Full GitHub profile analysis pipeline.

    Args:
        username: GitHub username
        jd_text: Job description text
        top_k: Number of top repos to deep-analyze (default 5)
        max_repos: Max repos to fetch (default from config, ignored when repo_urls provided)
        repo_urls: Specific repos from resume [{"owner": ..., "repo": ...}, ...]
                   When provided, ONLY these repos are analyzed (no full profile fetch).

    Returns:
        {username, repos_analyzed, top_repos, github_score, evidence,
         repo_details, profile_summary}
    """
    if max_repos is None:
        max_repos = getattr(config, 'max_repos_per_user', 50)

    t0 = time.time()
    _profile_analyzer_logger.info(f"Analyzing GitHub profile: {username}")

    # Step 1: Fetch repos — specific ones from resume, or fallback to all user repos
    if repo_urls:
        repos = fetch_specific_repos(repo_urls)
        _profile_analyzer_logger.info(f"Fetched {len(repos)} specific repos from resume")
    else:
        repos = fetch_user_repos(username, max_repos)

    if not repos:
        return {
            "username": username,
            "repos_analyzed": 0,
            "top_repos": [],
            "github_score": ScoreResult(score=0, evidence=["No public repos found"]).to_dict(),
            "evidence": ["No public repos found"],
        }

    _profile_analyzer_logger.info(f"Found {len(repos)} repos for {username}")

    # Step 2: Quick-score to pre-filter (limit to top 5)
    quick_scores = _quick_score_repos(repos, jd_text)
    top_candidates = sorted(quick_scores, key=lambda x: x["quick_score"], reverse=True)[:top_k]

    _profile_analyzer_logger.info(f"Selected top {len(top_candidates)} repos for deep analysis")

    # Step 3: Deep-analyze each repo
    repo_results = _deep_analyze_repos(top_candidates, jd_text, username, weights)

    # Step 4: Aggregate scores
    score_inputs = []
    for result in repo_results:
        score_inputs.append({
            "repo_name": result.get("repo_name", ""),
            "repo_jd_score": result.get("repo_jd_score", 0),
            "authorship": result.get("authorship", 1.0),
            "recency": result.get("recency_weight", 1.0),
        })

    github_score = compute_github_score(score_inputs, top_k)

    elapsed = round(time.time() - t0, 2)

    # Build profile summary
    summary = _build_profile_summary(repo_results, username)

    return {
        "username": username,
        "repos_fetched": len(repos),
        "repos_analyzed": len(repo_results),
        "top_repos": [r.get("repo_name") for r in repo_results],
        "github_score": github_score.to_dict(),
        "repo_details": repo_results,
        "profile_summary": summary,
        "evidence": github_score.evidence,
        "_meta": {
            "elapsed_seconds": elapsed,
            "top_k": top_k,
        },
    }


def fetch_user_repos(username: str, max_repos: int = 50) -> list[dict]:
    """Fetch all public repos for a username via GitHub API."""
    url = f"{API}/users/{username}/repos"
    params = {"type": "owner", "sort": "updated", "direction": "desc"}
    max_pages = (max_repos // 100) + 1

    repos = paginate(url, params, max_pages=max_pages)
    return repos[:max_repos]


def fetch_specific_repos(repo_list: list[dict]) -> list[dict]:
    """Fetch metadata for specific repos given as [{"owner": ..., "repo": ...}, ...].
    Returns list of repo metadata dicts (same format as fetch_user_repos)."""
    repos = []
    for entry in repo_list:
        owner = entry.get("owner", "")
        repo = entry.get("repo", "")
        if not owner or not repo:
            continue
        try:
            url = f"https://github.com/{owner}/{repo}"
            data = get_repo_metadata(url)
            if data:
                repos.append(data)
        except Exception as e:
            _profile_analyzer_logger.warning(f"Could not fetch {owner}/{repo}: {e}")
    return repos


def _quick_score_repos(repos: list[dict], jd_text: str) -> list[dict]:
    """Quick-score repos by metadata for pre-filtering."""
    scored = []

    # Extract JD keywords for quick matching
    jd_lower = jd_text.lower()

    for repo in repos:
        if repo.get("fork", False):
            fork_penalty = 0.5
        else:
            fork_penalty = 1.0

        name = (repo.get("name") or "").lower()
        desc = (repo.get("description") or "").lower()
        language = (repo.get("language") or "").lower()
        topics = [t.lower() for t in (repo.get("topics") or [])]

        # Quick relevance
        text_match = sum(1 for word in jd_lower.split()
                        if len(word) > 3 and (word in name or word in desc or word in " ".join(topics)))
        lang_match = 1 if language and language in jd_lower else 0

        stars = repo.get("stargazers_count", 0)
        size = repo.get("size", 0)

        # Quick score
        quick_score = (
            text_match * 5 +
            lang_match * 10 +
            min(10, stars * 0.1) +
            (5 if size > 100 else 1)
        ) * fork_penalty

        scored.append({
            "repo": repo,
            "quick_score": quick_score,
            "repo_url": repo.get("html_url", ""),
            "repo_name": repo.get("full_name", ""),
        })

    return scored


def _deep_analyze_repos(
    candidates: list[dict],
    jd_text: str,
    username: str,
    weights: Optional[dict] = None,
) -> list[dict]:
    """Deep-analyze selected repos using full pipeline."""
    results = []

    def analyze_one(candidate: dict) -> Optional[dict]:
        repo = candidate["repo"]
        repo_url = repo.get("html_url", "")
        repo_name = repo.get("full_name", "")

        try:
            _profile_analyzer_logger.info(f"  Deep-analyzing: {repo_name}")

            # Use existing analyzer
            report = analyze_repository(repo_url)

            # Run intelligence engine
            intel = analyze_with_jd(report, jd_text, weights)

            # Additional analyses
            relevance = intel.get("relevance_analysis", {})
            repo_profile = intel.get("repo_profile", {})

            # Authorship
            commits = report.get("_raw_commits", []) or []
            tree = report.get("structure", {}).get("tree", [])
            contributors = report.get("_raw_contributors", []) or []
            authorship = analyze_authorship(username, commits, tree, contributors)

            # Extract dimension scores first (needed for fallbacks)
            readme_sim = relevance.get("_dimensions", {}).get("domain", {}).get("score", 50) / 100
            techstack = relevance.get("_dimensions", {}).get("stack", {}).get("score", 50) / 100

            # Code analysis
            code_sim = 0.0
            files = report.get("_raw_files", {}) or {}
            try:
                code_emb = create_code_embeddings()
                code_result = code_emb.code_semantic_score(files, jd_text)
                code_sim = code_result.get("raw_similarity", 0.0)
            except Exception:
                # Fallback: use techstack match as proxy for code similarity
                code_sim = techstack * 0.5 if techstack > 0 else 0.0

            # Scale detection
            scale_score = 40.0  # reasonable baseline for any public repo
            try:
                meta = report.get("_raw_meta", {}) or {}
                scale_result = detect_project_scale(
                    files or {}, tree, meta,
                    contributors, commits,
                    report.get("_raw_issues", []) or [],
                    report.get("_raw_pulls", []) or [],
                )
                scale_score = max(scale_result.score, 40.0)
            except Exception:
                _profile_analyzer_logger.debug(f"Scale detection failed for {repo_name}, using baseline")

            rel_score = compute_relevance_score(readme_sim, code_sim, techstack)
            maturity = relevance.get("_dimensions", {}).get("maturity", {}).get("score", 60)
            qual_score = compute_quality_score(
                maturity,
                65,  # complexity estimate
                65,  # tests/CI estimate
                60,  # ML quality estimate
            )
            scale_result_obj = ScoreResult(score=scale_score)
            repo_jd = compute_repo_jd_score(rel_score, qual_score, scale_result_obj)

            # Recency weight
            recency_weight = _compute_recency_weight(repo.get("pushed_at", ""))

            return {
                "repo_name": repo_name,
                "repo_url": repo_url,
                "repo_jd_score": repo_jd.score,
                "relevance_score": rel_score.score,
                "quality_score": qual_score.score,
                "scale_score": scale_score,
                "authorship": authorship.get("authorship_score", 0.5),
                "recency_weight": recency_weight,
                "relevance_level": relevance.get("relevance_level", "Low"),
                "matched_skills": relevance.get("matched_skills", []),
                "gaps": relevance.get("gaps", []),
                "code_similarity": round(code_sim, 3),
                "is_fork": repo.get("fork", False),
            }

        except Exception as e:
            _profile_analyzer_logger.warning(f"Failed to analyze {repo_name}: {e}")
            return None

    # Parallel execution
    max_workers = min(getattr(config, 'max_workers', 5), len(candidates))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(analyze_one, c): c for c in candidates}
        for future in as_completed(futures):
            try:
                result = future.result()
                if result:
                    results.append(result)
            except Exception as e:
                _profile_analyzer_logger.warning(f"Repo analysis thread failed: {e}")

    # Sort by repo_jd_score
    results.sort(key=lambda x: x["repo_jd_score"], reverse=True)
    return results


def _compute_recency_weight(pushed_at: str) -> float:
    """Compute recency weight from push date (exponential decay)."""
    if not pushed_at:
        return 0.5

    try:
        push_date = datetime.fromisoformat(pushed_at.replace("Z", "+00:00"))
        days_ago = (datetime.now(push_date.tzinfo) - push_date).days

        if days_ago < 30:
            return 1.0
        elif days_ago < 90:
            return 0.85
        elif days_ago < 180:
            return 0.7
        elif days_ago < 365:
            return 0.5
        else:
            return 0.3
    except (ValueError, TypeError):
        return 0.5


def _build_profile_summary(results: list[dict], username: str) -> dict[str, Any]:
    """Build a summary of the profile analysis."""
    if not results:
        return {}

    all_skills = set()
    all_gaps = set()
    languages = set()
    high_relevance = 0
    medium_relevance = 0

    for r in results:
        all_skills.update(r.get("matched_skills", []))
        all_gaps.update(r.get("gaps", []))
        level = r.get("relevance_level", "Low")
        if level == "High":
            high_relevance += 1
        elif level == "Medium":
            medium_relevance += 1

    return {
        "username": username,
        "repos_analyzed": len(results),
        "high_relevance_repos": high_relevance,
        "medium_relevance_repos": medium_relevance,
        "all_matched_skills": sorted(all_skills),
        "remaining_gaps": sorted(all_gaps - all_skills),
        "avg_repo_jd_score": round(
            sum(r["repo_jd_score"] for r in results) / len(results), 1
        ),
        "best_repo": results[0]["repo_name"] if results else None,
        "best_score": results[0]["repo_jd_score"] if results else 0,
    }


# ═══════════════════════════════════════════════════════════════════════
# INTELLIGENCE ENGINE (was intelligence_engine.py)
# ═══════════════════════════════════════════════════════════════════════

_intel_logger = logging.getLogger("repo_intelligence.intelligence_engine")


def analyze_with_jd(
    report: dict,
    jd_text: str,
    weights: Optional[dict[str, float]] = None
) -> dict[str, Any]:
    """
    Run complete intelligence analysis.

    Args:
        report: Complete repository analysis report
        jd_text: Job description text
        weights: Optional custom scoring weights

    Returns:
        Intelligence analysis output
    """
    _intel_logger.info("Starting intelligence analysis...")
    t0 = time.time()

    # Task 1: Build repo profile
    _intel_logger.info("  [1/4] Building repository profile...")
    repo_profile = build_repo_profile(report)

    # Task 2: Build JD profile
    _intel_logger.info("  [2/4] Building JD profile...")
    jd_profile = build_jd_profile(jd_text)

    # Task 3: Compute relevance
    _intel_logger.info("  [3/4] Computing relevance...")
    relevance = compute_relevance(repo_profile, jd_profile, report, weights)

    # Task 4: Build explanation
    _intel_logger.info("  [4/4] Generating explanation...")
    explanation = build_explanation(repo_profile, jd_profile, relevance)

    elapsed = round(time.time() - t0, 3)

    # Keep dimension data for human-readable summary; strip other internal fields
    public_repo = {k: v for k, v in repo_profile.items() if not k.startswith("_")}
    public_jd = {k: v for k, v in jd_profile.items() if not k.startswith("_")}
    public_rel = {k: v for k, v in relevance.items()
                  if not k.startswith("_") or k in ("_dimensions", "_weights")}

    output = {
        "repo_profile": public_repo,
        "jd_profile": public_jd,
        "relevance_analysis": public_rel,
        "final_explanation": explanation,
        "_meta": {
            "engine_version": "2.0.0",
            "elapsed_seconds": elapsed,
        },
    }

    _intel_logger.info(f"Intelligence analysis complete ({elapsed}s)")
    return output


def analyze_profile_with_jd(
    username: str,
    jd_text: str,
    leetcode_username: Optional[str] = None,
    leetcode_data: Optional[dict] = None,
    resume_path: Optional[str] = None,
    formula: str = "standard",
) -> dict[str, Any]:
    """
    Full profile intelligence analysis.

    Orchestrates: profile_analyzer + leetcode + resume + ats_scorer
    """
    _intel_logger.info("Starting full profile intelligence analysis...")
    t0 = time.time()

    # GitHub profile analysis
    profile_result = analyze_github_profile(username, jd_text)

    # LeetCode (optional)
    leetcode_result = None
    if leetcode_username or leetcode_data:
        try:
            leetcode_result = analyze_leetcode(
                username=leetcode_username,
                manual_data=leetcode_data,
            )
        except Exception as e:
            _intel_logger.warning(f"LeetCode analysis failed: {e}")

    # Resume (optional)
    resume_result = None
    if resume_path:
        try:
            jd_profile = build_jd_profile(jd_text)
            resume_result = parse_resume(resume_path, jd_profile)
        except Exception as e:
            _intel_logger.warning(f"Resume analysis failed: {e}")

    # Final ATS score
    ats_result = compute_ats_score(
        github_result=profile_result,
        leetcode_result=leetcode_result,
        resume_result=resume_result,
        formula=formula,
    )

    elapsed = round(time.time() - t0, 3)

    output = {
        "profile_analysis": profile_result,
        "leetcode_analysis": leetcode_result,
        "resume_analysis": resume_result,
        "ats_score": ats_result,
        "_meta": {
            "engine_version": "3.0.0",
            "elapsed_seconds": elapsed,
            "formula": formula,
        },
    }

    _intel_logger.info(f"Profile intelligence complete ({elapsed}s)")
    _intel_logger.info(f"  ATS Score: {ats_result.get('ats_score', 0):.1f} -- {ats_result.get('candidate_tier', '?')}")
    return output


def write_intelligence_outputs(output: dict, output_dir: str = None):
    if output_dir is None:
        output_dir = config.output_dir
    """Write intelligence outputs to files."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # JSON report
    json_path = output_path / "intelligence_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    # Text explanation
    txt_path = output_path / "intelligence_report.txt"
    with open(txt_path, "w", encoding="utf-8", errors="replace") as f:
        f.write(output.get("final_explanation", ""))

    _intel_logger.info(f"Written: {json_path}")
    _intel_logger.info(f"Written: {txt_path}")


# ═══════════════════════════════════════════════════════════════════════
# ANALYZER (was analyzer.py)
# ═══════════════════════════════════════════════════════════════════════

# -- URL validation --

_GH_URL_RE = re.compile(
    r"^https?://github\.com/[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+(\.git)?/?$"
)


def _validate_url(raw: str) -> str:
    """Validate and normalize GitHub URL."""
    url = raw.strip()

    if not _GH_URL_RE.match(url):
        if re.match(r"^[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+$", url):
            url = f"https://github.com/{url}"
        else:
            raise ValueError("Invalid URL. Expected: https://github.com/owner/repo or owner/repo")

    return url


# -- Progress helpers --

class _Spinner:
    """Simple progress indicator."""
    def __init__(self, msg: str):
        self.msg = msg

    def __enter__(self):
        logger.info(f"  {self.msg}...")
        self.t0 = time.time()
        return self

    def __exit__(self, *_):
        elapsed = time.time() - self.t0
        logger.info(f"  {self.msg} complete ({elapsed:.1f}s)")


# -- Main analysis pipeline --

def analyze_repository(url: str) -> dict:
    """
    Run complete repository analysis.

    Args:
        url: GitHub repository URL

    Returns:
        Complete analysis report dict
    """
    # Validate URL
    url = _validate_url(url)
    owner, repo = parse_repo(url)

    logger.info(f"Analyzing: {owner}/{repo}")
    logger.info("=" * 70)

    # Stage 1: Metadata & activity
    with _Spinner("Fetching repository metadata"):
        meta = get_repo_metadata(url)
        if meta is None:
            raise RuntimeError("Repository not found or is private")
        branch = meta["default_branch"]

    with _Spinner("Fetching language breakdown"):
        languages = get_languages(url)

    with _Spinner("Fetching contributors"):
        contributors = get_contributors(url)

    with _Spinner("Fetching commit history"):
        commits = get_commits(url, sha=branch, max_pages=5)

    with _Spinner("Fetching issues"):
        issues = get_issues(url)

    with _Spinner("Fetching pull requests"):
        pulls = get_pulls(url)

    # Stage 2: Repository tree & files
    with _Spinner("Fetching repository tree"):
        tree = get_tree(url, branch)

    with _Spinner("Downloading source files"):
        files = fetch_all_files(url, tree, branch)

    # Stage 3: Analysis
    with _Spinner("Running metrics analysis"):
        metrics_result = calculate_metrics(files, tree, commits)

    # Stage 4: Build report
    with _Spinner("Assembling report"):
        report = build_report(
            meta, languages, contributors, commits,
            issues, pulls, tree, files, metrics_result
        )

    logger.info("=" * 70)
    logger.info("Analysis complete!")

    return report


def write_outputs(report: dict, output_dir: str = None):
    """Write report to JSON and text files."""
    if output_dir is None:
        output_dir = config.output_dir

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    json_path = output_path / "report.json"

    # Write JSON
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info(f"Written: {json_path}")

    # Summary
    files_analyzed = report.get("structure", {}).get("files_analyzed", 0)
    loc = report.get("code_quality", {}).get("totals", {}).get("lines_of_code", 0)
    security = len(report.get("security", []))
    bugs = len(report.get("bugs_and_risks", []))
    maintainability = report.get("maintainability_score", "unknown")

    logger.info("")
    logger.info("Summary:")
    logger.info(f"   Files analyzed      : {files_analyzed}")
    logger.info(f"   Lines of code       : {loc:,}")
    logger.info(f"   Security issues     : {security}")
    logger.info(f"   Bug risks           : {bugs}")
    logger.info(f"   Maintainability     : {maintainability.upper()}")
    logger.info("")


def _print_human_summary(report: dict, intel_output: dict):
    """Print a comprehensive human-readable analysis summary."""
    repo_profile = intel_output.get("repo_profile", {})
    jd_profile = intel_output.get("jd_profile", {})
    rel = intel_output.get("relevance_analysis", {})
    dims = rel.get("_dimensions", {})

    repo_name = report.get("repository", {}).get("full_name", "Unknown")
    repo_desc = report.get("repository", {}).get("description", "") or "No description"
    stars = report.get("popularity", {}).get("stars", 0)
    forks = report.get("popularity", {}).get("forks", 0)
    contribs = report.get("contributors", {}).get("count", 0)
    commits_count = report.get("commits", {}).get("total_count", 0)
    loc = report.get("code_quality", {}).get("totals", {}).get("lines_of_code", 0)
    files_count = report.get("structure", {}).get("files_analyzed", 0)
    maintainability = report.get("maintainability_score", "unknown")

    app_type = repo_profile.get("application_type", "Unknown")
    domain = repo_profile.get("domain", "Unknown")
    primary_lang = repo_profile.get("primary_language", "Unknown")
    frameworks = repo_profile.get("frameworks", [])
    maturity = repo_profile.get("engineering_maturity", "Unknown")
    complexity = repo_profile.get("complexity_level", "Unknown")

    jd_domain = jd_profile.get("primary_domain", "Unknown")
    jd_role = jd_profile.get("role_level", "Unknown")
    jd_skills = jd_profile.get("core_skills", [])

    matched = rel.get("matched_skills", [])
    partial = rel.get("partial_matches", [])
    gaps = rel.get("gaps", [])
    score = rel.get("relevance_score", 0)
    level = rel.get("relevance_level", "Unknown")

    # Testing info
    testing = report.get("testing", {})
    has_tests = testing.get("has_tests", False)
    test_frameworks = testing.get("frameworks", [])
    test_count = testing.get("test_file_count", 0)

    # DevOps info
    devops = report.get("devops", {})
    has_docker = devops.get("docker", False)
    ci_tools = devops.get("ci_tools", [])

    # Security & bugs
    security_count = len(report.get("security", []))
    bug_count = len(report.get("bugs_and_risks", []))

    # AST quality (new)
    ast_quality = report.get("code_quality", {}).get("ast_quality", {})
    ast_score = ast_quality.get("overall_score", "N/A") if ast_quality else "N/A"

    # Static analysis (new)
    static = report.get("code_quality", {}).get("static_analysis", {})
    static_score = static.get("overall_score", "N/A") if static else "N/A"

    level_mark = {"High": "[STRONG]", "Medium": "[MODERATE]", "Low": "[LOW]"}.get(level, "[?]")

    print()
    print("=" * 70)
    print("  HUMAN-READABLE ANALYSIS SUMMARY")
    print("=" * 70)
    print()
    print(f"  Repository    : {repo_name}")
    print(f"  Description   : {repo_desc[:60]}")
    print(f"  Type          : {app_type} ({domain})")
    print(f"  Language      : {primary_lang}")
    print(f"  Frameworks    : {', '.join(frameworks) if frameworks else 'None detected'}")
    print()

    print("  --- Repository Metrics ---")
    print(f"  Stars/Forks   : {stars} / {forks}")
    print(f"  Contributors  : {contribs}")
    print(f"  Commits       : {commits_count}")
    print(f"  Files         : {files_count}")
    print(f"  Lines of Code : {loc:,}")
    print(f"  Complexity    : {complexity}")
    print(f"  Maturity      : {maturity}")
    print(f"  Maintainability: {maintainability}")
    print()

    print("  --- Code Quality ---")
    print(f"  AST Quality Score     : {ast_score}")
    print(f"  Static Analysis Score : {static_score}")
    print(f"  Security Issues       : {security_count}")
    print(f"  Bug Risks             : {bug_count}")
    print(f"  Has Tests             : {'Yes' if has_tests else 'No'}" +
          (f" ({test_count} files, {', '.join(test_frameworks)})" if has_tests else ""))
    print(f"  Docker                : {'Yes' if has_docker else 'No'}")
    print(f"  CI/CD                 : {', '.join(ci_tools) if ci_tools else 'None'}")
    print()

    print("  --- JD Matching ---")
    print(f"  JD Domain     : {jd_domain}")
    print(f"  JD Role Level : {jd_role}")
    print(f"  JD Skills     : {', '.join(jd_skills[:8]) if jd_skills else 'None extracted'}")
    print()

    # Dimension scores
    print("  --- Scoring Breakdown ---")
    for key, label in [("domain", "Domain Alignment"),
                       ("stack", "Stack Alignment"),
                       ("maturity", "Maturity Match"),
                       ("recency", "Recency Signal")]:
        dim = dims.get(key, {})
        dim_score = dim.get("score", 0)
        filled = int(dim_score / 5)
        bar = "#" * filled + "-" * (20 - filled)
        print(f"  {label:20s}  [{bar}]  {dim_score:>5.1f}/100")
    print()

    # Final score
    print(f"  OVERALL RELEVANCE: {level_mark} {level} -- {score:.1f}/100")
    print()

    # Skill matching
    if matched:
        print(f"  [+] Matched Skills  : {', '.join(matched)}")
    if partial:
        print(f"  [~] Partial Matches : {', '.join(partial)}")
    if gaps:
        print(f"  [-] Skill Gaps      : {', '.join(gaps[:8])}")
    if not matched and not partial and not gaps:
        print("  No skill alignment data (JD may need more detail)")
    print()

    # Verdict
    print("  --- Verdict ---")
    if level == "High":
        print("  This repository is a STRONG match for the job description.")
        print("  The candidate demonstrates relevant technical skills and experience.")
    elif level == "Medium":
        print("  This repository shows MODERATE alignment with the job description.")
        print("  Some relevant skills are present, but gaps exist in key areas.")
    else:
        print("  This repository has LIMITED alignment with the job description.")
        print("  The tech stack or domain may not match the role requirements.")
        if gaps:
            print(f"  Key gaps: {', '.join(gaps[:4])}")
    print()
    print("=" * 70)
    print()


def analyze_profile(username: str, jd_text: str, **kwargs) -> dict:
    """Run full GitHub profile analysis across all repos."""
    return analyze_github_profile(username, jd_text, **kwargs)


# -- Argument parsing --

def _parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="GitHub Repository / Profile Deep Analyzer + ATS Scoring",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "url",
        nargs="?",
        default=None,
        help="GitHub URL or owner/repo (prompted if omitted)"
    )
    parser.add_argument(
        "--username",
        help="GitHub username for full profile analysis (analyzes all repos)"
    )
    parser.add_argument(
        "--jd",
        help="Path to job description .txt file"
    )
    parser.add_argument(
        "--jd-text",
        help="Job description text (alternative to --jd)"
    )
    parser.add_argument(
        "--leetcode",
        help="LeetCode username for problem-solving scoring"
    )
    parser.add_argument(
        "--leetcode-data",
        help="LeetCode manual data JSON (e.g. '{\"total_solved\":150,\"easy\":80,\"medium\":50,\"hard\":20}')"
    )
    parser.add_argument(
        "--resume",
        help="Path to resume PDF file"
    )
    parser.add_argument(
        "--formula",
        choices=["standard", "role_based"],
        default="standard",
        help="ATS scoring formula (standard: 50/30/20 GitHub/LC/Consistency, role_based: 45/30/25 GitHub/LC/Resume)"
    )
    parser.add_argument(
        "--output-dir",
        default=config.output_dir,
        help="Output directory for reports"
    )

    return parser.parse_args()


# -- Main entry point --

def main():
    """Main CLI entry point."""
    args = _parse_args()

    # Resolve JD text
    jd_text = None
    if args.jd:
        jd_path = Path(args.jd)
        if jd_path.exists():
            jd_text = jd_path.read_text(encoding="utf-8")
    elif args.jd_text:
        jd_text = args.jd_text

    try:
        # -- Profile-level analysis (--username) --
        if args.username:
            if not jd_text:
                logger.error("Profile analysis requires --jd or --jd-text")
                sys.exit(1)

            logger.info("=" * 70)
            logger.info(f"Profile Analysis: {args.username}")
            logger.info("=" * 70)

            # Run profile analysis
            profile_result = analyze_github_profile(args.username, jd_text)

            # Optional: LeetCode
            leetcode_result = None
            if args.leetcode or args.leetcode_data:
                manual_data = None
                if args.leetcode_data:
                    import json as _json
                    manual_data = _json.loads(args.leetcode_data)
                leetcode_result = analyze_leetcode(
                    username=args.leetcode,
                    manual_data=manual_data,
                )

            # Optional: Resume
            resume_result = None
            if args.resume:
                jd_profile = build_jd_profile(jd_text)
                resume_result = parse_resume(args.resume, jd_profile)

            # Compute final ATS score
            ats_result = compute_ats_score(
                github_result=profile_result,
                leetcode_result=leetcode_result,
                resume_result=resume_result,
                formula=args.formula,
            )

            # Write outputs
            output_path = Path(args.output_dir)
            output_path.mkdir(parents=True, exist_ok=True)

            full_output = {
                "profile_analysis": profile_result,
                "leetcode_analysis": leetcode_result,
                "resume_analysis": resume_result,
                "ats_score": ats_result,
            }

            with open(output_path / "ats_report.json", "w", encoding="utf-8") as f:
                json.dump(full_output, f, indent=2, ensure_ascii=False, default=str)

            if ats_result.get("explanation"):
                with open(output_path / "ats_report.txt", "w", encoding="utf-8") as f:
                    f.write(ats_result["explanation"])

            # Print summary
            gh_score = ats_result.get("component_scores", {}).get("github", 0)
            ats_score_val = ats_result.get("ats_score", 0)
            tier = ats_result.get("candidate_tier", "?")

            logger.info("")
            logger.info("=" * 70)
            logger.info(f"  GitHub Score  : {gh_score:.1f}/100")
            logger.info(f"  ATS Score     : {ats_score_val:.1f}/100")
            logger.info(f"  Candidate Tier: {tier}")
            logger.info("=" * 70)
            logger.info(f"Written: {output_path / 'ats_report.json'}")
            return

        # -- Single repo analysis (default) --
        if args.url:
            raw_url = args.url
        else:
            print()
            print("+" + "=" * 50 + "+")
            print("|  GitHub Repository / Profile Deep Analyzer      |")
            print("|  Use --username for full profile ATS scoring     |")
            print("+" + "=" * 50 + "+")
            print()
            raw_url = input("Enter GitHub URL (or owner/repo): ").strip()

        # Run analysis
        report = analyze_repository(raw_url)

        # Write outputs
        write_outputs(report, args.output_dir)

        # JD matching
        if jd_text:
            logger.info("-" * 70)
            logger.info("Running intelligence matching...")

            try:
                intel_output = analyze_with_jd(report, jd_text)
                write_intelligence_outputs(intel_output, args.output_dir)

                rel = intel_output.get("relevance_analysis", {})
                level = rel.get("relevance_level", "?")
                score = rel.get("relevance_score", 0)

                logger.info("")
                logger.info(f"Relevance: {level} ({score:.1f}/100)")
                logger.info("")

                # Print human-readable summary
                _print_human_summary(report, intel_output)

            except Exception as e:
                logger.error(f"Intelligence matching failed: {e}")
        else:
            logger.info("Tip: Use --jd <file> for JD relevance matching")
            logger.info("Tip: Use --username <user> --jd <file> for full ATS scoring")

    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        if config.debug:
            raise
        sys.exit(1)


if __name__ == "__main__":
    main()
