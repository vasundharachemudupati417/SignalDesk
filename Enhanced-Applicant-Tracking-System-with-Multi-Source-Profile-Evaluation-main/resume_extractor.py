"""
resume_extractor.py
Extract candidate info from uploaded resumes (PDF/DOCX).
"""

import sys
import os
import re
import tempfile
import logging

import importlib.util

# app/ package lives alongside this file
APP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app")
if APP_PATH not in sys.path:
    sys.path.insert(0, APP_PATH)


def _load_module(name, filepath):
    spec = importlib.util.spec_from_file_location(name, filepath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

logger = logging.getLogger("ats_app.resume_extractor")

# Optional imports
try:
    import pdfplumber
    PDFPLUMBER = True
except ImportError:
    PDFPLUMBER = False

try:
    from PyPDF2 import PdfReader
    PYPDF2 = True
except ImportError:
    PYPDF2 = False

try:
    import docx
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False


def extract_from_resume(file_bytes: bytes, filename: str) -> dict:
    """Extract all candidate info from a resume file."""
    result = {
        "candidate_name": "Unknown",
        "email": "",
        "phone": "",
        "github_url": "",
        "github_username": "",
        "github_repos": [],
        "leetcode_url": "",
        "leetcode_username": "",
        "skills": [],
        "experience": {"estimated_years": 0, "companies": [], "date_ranges": []},
        "education": [],
        "raw_text": "",
        "filename": filename,
    }

    try:
        suffix = os.path.splitext(filename)[1].lower()
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(file_bytes)
        tmp.close()

        if suffix == ".pdf":
            text = _extract_text_pdf(tmp.name)
        elif suffix in (".docx", ".doc"):
            text = _extract_text_docx(tmp.name)
        else:
            text = ""

        os.unlink(tmp.name)

        if not text or len(text.strip()) < 20:
            return result

        result["raw_text"] = text
        result["candidate_name"] = _extract_name(text)
        result["email"] = _extract_email(text)
        result["phone"] = _extract_phone(text)

        gh_url, gh_user = _extract_github_info(text)
        result["github_url"] = gh_url
        result["github_username"] = gh_user
        result["github_repos"] = _extract_github_repos(text)

        lc_url, lc_user = _extract_leetcode_info(text)
        result["leetcode_url"] = lc_url
        result["leetcode_username"] = lc_user

        # Skills extraction
        try:
            from analyzers import extract_skills, normalize_skills
            raw = extract_skills(text)
            result["skills"] = normalize_skills(raw.get("found", raw.get("skills", [])))
        except Exception:
            result["skills"] = _fallback_skills(text)

        # Experience
        try:
            if "github_main" not in sys.modules:
                _load_module("github_main", os.path.join(APP_PATH, "main.py"))
            gh_main = sys.modules["github_main"]
            result["experience"] = gh_main.extract_experience(text)
        except Exception:
            result["experience"] = _fallback_experience(text)

        # Education
        try:
            if "github_main" not in sys.modules:
                _load_module("github_main", os.path.join(APP_PATH, "main.py"))
            gh_main = sys.modules["github_main"]
            result["education"] = gh_main.extract_education(text)
        except Exception:
            result["education"] = []

    except Exception as e:
        logger.error(f"Resume extraction failed for {filename}: {e}")

    return result


def _extract_text_pdf(path: str) -> str:
    text = ""
    hyperlinks = []

    if PDFPLUMBER:
        try:
            parts = []
            with pdfplumber.open(path) as pdf:
                for page in pdf.pages:
                    t = page.extract_text()
                    if t:
                        parts.append(t)
                    # Extract hyperlink URLs from PDF annotations
                    if page.annots:
                        for annot in page.annots:
                            uri = annot.get("uri") or annot.get("URI")
                            if uri:
                                hyperlinks.append(str(uri))
            text = "\n\n".join(parts)
        except Exception:
            pass

    if not text and PYPDF2:
        try:
            reader = PdfReader(path)
            parts = []
            for page in reader.pages:
                t = page.extract_text()
                if t:
                    parts.append(t)
                # Extract hyperlink URLs from PDF annotations
                if "/Annots" in (page.get_object() if hasattr(page, "get_object") else page):
                    for annot in page["/Annots"]:
                        obj = annot.get_object()
                        if obj.get("/Subtype") == "/Link" and "/A" in obj:
                            uri = obj["/A"].get("/URI")
                            if uri:
                                hyperlinks.append(str(uri))
            text = "\n\n".join(parts)
        except Exception:
            pass

    # Append extracted hyperlinks so regex patterns can find them
    if hyperlinks:
        text += "\n\n" + "\n".join(hyperlinks)

    return text


def _extract_text_docx(path: str) -> str:
    if not DOCX_AVAILABLE:
        return ""
    try:
        doc = docx.Document(path)
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())

        # Extract hyperlink URLs from document relationships
        hyperlinks = []
        for rel in doc.part.rels.values():
            if "hyperlink" in rel.reltype:
                hyperlinks.append(str(rel.target_ref))

        if hyperlinks:
            text += "\n\n" + "\n".join(hyperlinks)

        return text
    except Exception:
        return ""


def _extract_github_info(text: str) -> tuple:
    patterns = [
        r'(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38})(?:[/\s\)\]\,]|$)',
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            username = m.group(1)
            if username.lower() not in ("", "login", "signup", "settings", "orgs", "marketplace"):
                return f"https://github.com/{username}", username
    return "", ""


def _extract_github_repos(text: str) -> list:
    """Extract specific GitHub repo URLs (owner/repo) from resume text."""
    pattern = r'(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)'
    repos = []
    seen = set()
    skip_paths = {"login", "signup", "settings", "orgs", "marketplace", "explore",
                  "notifications", "issues", "pulls", "sponsors", "stars"}
    for m in re.finditer(pattern, text, re.IGNORECASE):
        owner, repo = m.group(1), m.group(2)
        # Skip non-repo paths
        if owner.lower() in skip_paths or repo.lower() in skip_paths:
            continue
        key = f"{owner}/{repo}".lower()
        if key not in seen:
            seen.add(key)
            repos.append({"owner": owner, "repo": repo, "url": f"https://github.com/{owner}/{repo}"})
    return repos


def _extract_leetcode_info(text: str) -> tuple:
    patterns = [
        r'(?:https?://)?(?:www\.)?leetcode\.com/(?:u/)?([A-Za-z0-9_-]{1,39})(?:[/\s\)\]\,]|$)',
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            username = m.group(1)
            if username.lower() not in ("", "problems", "discuss", "contest", "explore", "store"):
                return f"https://leetcode.com/{username}", username
    return "", ""


def _extract_email(text: str) -> str:
    m = re.search(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', text)
    return m.group(0) if m else ""


def _extract_name(text: str) -> str:
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if not lines:
        return "Unknown"
    first = lines[0]
    # If first line looks like a name (2-4 words, mostly alpha)
    words = first.split()
    if 1 <= len(words) <= 5 and all(re.match(r'^[A-Za-z.\'-]+$', w) for w in words):
        return first
    # Try second line
    if len(lines) > 1:
        words = lines[1].split()
        if 1 <= len(words) <= 5 and all(re.match(r'^[A-Za-z.\'-]+$', w) for w in words):
            return lines[1]
    return first[:50] if first else "Unknown"


def _extract_phone(text: str) -> str:
    m = re.search(r'[\+]?[\d\s\-\(\)]{10,15}', text)
    return m.group(0).strip() if m else ""


def _fallback_skills(text: str) -> list:
    known = [
        "python", "javascript", "typescript", "java", "go", "rust", "c++",
        "react", "vue", "angular", "django", "flask", "fastapi", "express",
        "node.js", "docker", "kubernetes", "aws", "gcp", "azure",
        "postgresql", "mysql", "mongodb", "redis", "git", "linux",
        "tensorflow", "pytorch", "pandas", "numpy", "html", "css", "sql",
    ]
    lower = text.lower()
    return sorted(set(s for s in known if s in lower))


def _fallback_experience(text: str) -> dict:
    years = []
    for m in re.findall(r'(\d+)\+?\s*(?:years?|yrs?)', text, re.IGNORECASE):
        try:
            years.append(int(m))
        except ValueError:
            pass
    return {"estimated_years": max(years) if years else 0, "companies": [], "date_ranges": []}
