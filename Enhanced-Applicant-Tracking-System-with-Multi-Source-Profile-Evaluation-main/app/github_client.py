"""
github_client.py
────────────────
Unified GitHub client combining API communication and file fetching.
Handles auth, pagination, rate-limit back-off, all endpoints,
and parallel source file downloads from repositories.
"""

import os
import time
import re
import logging
import concurrent.futures as cf
from typing import Any, Optional
from functools import lru_cache
from pathlib import Path

try:
    import requests
    from requests.adapters import HTTPAdapter
    from requests.packages.urllib3.util.retry import Retry
except ImportError:
    raise ImportError("requests library required: pip install requests")

from config import config

logger = logging.getLogger("repo_intelligence.github_client")

API = "https://api.github.com"
RAW = "https://raw.githubusercontent.com"

# ── Token resolution ───────────────────────────────────────────────────
TOKEN = config.github_token or os.getenv("GITHUB_TOKEN", "")

HEADERS: dict[str, str] = {"Accept": "application/vnd.github+json"}
if TOKEN:
    HEADERS["Authorization"] = f"Bearer {TOKEN}"
    logger.info("✓ GitHub token configured")
else:
    logger.warning("⚠️  No GitHub token - rate limited to 60 requests/hour")


# ── Session with retry logic ───────────────────────────────────────────

def _create_session() -> requests.Session:
    """Create requests session with retry strategy."""
    session = requests.Session()

    retry_strategy = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST"]
    )

    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    return session


_session = _create_session()


# ── Helpers ────────────────────────────────────────────────────────────

def parse_repo(url: str) -> tuple[str, str]:
    """Extract (owner, repo) from a GitHub URL or 'owner/repo' string."""
    url = url.rstrip("/")
    if url.endswith(".git"):
        url = url[:-4]

    # Handle different URL formats
    if "github.com/" in url:
        parts = url.split("github.com/")[1].split("/")
        return parts[0], parts[1]
    elif "/" in url and not url.startswith("http"):
        parts = url.split("/")
        return parts[0], parts[1]
    else:
        raise ValueError(f"Invalid GitHub URL format: {url}")


def _wait_for_rate_limit(headers: dict) -> None:
    """If rate-limited, sleep until reset."""
    reset = int(headers.get("X-RateLimit-Reset", 0))
    remaining = int(headers.get("X-RateLimit-Remaining", 1))

    if remaining == 0 and reset > 0:
        wait = max(reset - int(time.time()), 0) + 2
        logger.warning(f"⏳ Rate-limited – sleeping {wait}s...")
        time.sleep(wait)
    elif remaining < 10:
        logger.warning(f"⚠️  Low rate limit: {remaining} requests remaining")


def request(url: str, params: Optional[dict] = None, timeout: int = None) -> Any:
    """Single GET with rate-limit handling and error recovery."""
    if timeout is None:
        timeout = config.github_timeout

    max_retries = 3
    retry_count = 0

    while retry_count < max_retries:
        try:
            r = _session.get(url, headers=HEADERS, params=params, timeout=timeout)

            _wait_for_rate_limit(r.headers)

            # Handle rate limiting
            if r.status_code == 403:
                if int(r.headers.get("X-RateLimit-Remaining", 1)) == 0:
                    retry_count += 1
                    continue
                else:
                    logger.error(f"Access forbidden: {url}")
                    return None

            # Handle not found
            if r.status_code == 404:
                logger.warning(f"Resource not found: {url}")
                return None

            # Handle server errors
            if r.status_code >= 500:
                retry_count += 1
                logger.warning(f"Server error {r.status_code}, retry {retry_count}/{max_retries}")
                time.sleep(2 ** retry_count)
                continue

            r.raise_for_status()
            time.sleep(0.05)  # Be polite
            return r.json()

        except requests.exceptions.Timeout:
            retry_count += 1
            logger.warning(f"Request timeout, retry {retry_count}/{max_retries}")
            if retry_count >= max_retries:
                logger.error(f"Failed after {max_retries} retries: {url}")
                return None

        except requests.exceptions.RequestException as e:
            logger.error(f"Request failed: {e}")
            return None

    return None


def paginate(url: str, params: Optional[dict] = None, max_pages: int = 10) -> list:
    """Auto-paginate a GitHub list endpoint with safety limit."""
    results = []
    page = 1
    base = params or {}

    while page <= max_pages:
        base["per_page"] = 100
        base["page"] = page

        data = request(url, base)
        if not data or (isinstance(data, list) and len(data) == 0):
            break

        if isinstance(data, list):
            results.extend(data)
            if len(data) < 100:  # Last page
                break
        else:
            logger.warning(f"Unexpected response type: {type(data)}")
            break

        page += 1

    if page >= max_pages:
        logger.warning(f"⚠️  Hit pagination limit ({max_pages} pages)")

    return results


# ── Endpoint helpers ───────────────────────────────────────────────────

@lru_cache(maxsize=100)
def get_repo_metadata(url: str) -> Optional[dict]:
    """Fetch repository metadata with caching."""
    try:
        owner, repo = parse_repo(url)
        logger.info(f"Fetching metadata for {owner}/{repo}")
        return request(f"{API}/repos/{owner}/{repo}")
    except Exception as e:
        logger.error(f"Failed to get repo metadata: {e}")
        return None


def get_languages(url: str) -> dict:
    """Fetch language breakdown."""
    try:
        owner, repo = parse_repo(url)
        result = request(f"{API}/repos/{owner}/{repo}/languages")
        return result or {}
    except Exception as e:
        logger.error(f"Failed to get languages: {e}")
        return {}


def get_contributors(url: str) -> list:
    """Fetch contributors list."""
    try:
        owner, repo = parse_repo(url)
        return paginate(f"{API}/repos/{owner}/{repo}/contributors")
    except Exception as e:
        logger.error(f"Failed to get contributors: {e}")
        return []


def get_commits(url: str, sha: Optional[str] = None, max_pages: int = 5) -> list:
    """Fetch commit history (limited for performance)."""
    try:
        owner, repo = parse_repo(url)
        params = {"sha": sha} if sha else {}
        return paginate(f"{API}/repos/{owner}/{repo}/commits", params, max_pages=max_pages)
    except Exception as e:
        logger.error(f"Failed to get commits: {e}")
        return []


def get_issues(url: str, state: str = "all") -> list:
    """Fetch issues."""
    try:
        owner, repo = parse_repo(url)
        return paginate(f"{API}/repos/{owner}/{repo}/issues", {"state": state})
    except Exception as e:
        logger.error(f"Failed to get issues: {e}")
        return []


def get_pulls(url: str, state: str = "all") -> list:
    """Fetch pull requests."""
    try:
        owner, repo = parse_repo(url)
        return paginate(f"{API}/repos/{owner}/{repo}/pulls", {"state": state})
    except Exception as e:
        logger.error(f"Failed to get pull requests: {e}")
        return []


def get_tree(url: str, branch: str) -> list:
    """Fetch repository tree."""
    try:
        owner, repo = parse_repo(url)
        data = request(
            f"{API}/repos/{owner}/{repo}/git/trees/{branch}",
            {"recursive": "1"}
        )
        return data.get("tree", []) if data else []
    except Exception as e:
        logger.error(f"Failed to get repo tree: {e}")
        return []


def get_raw_file(owner: str, repo: str, branch: str, path: str) -> Optional[str]:
    """Fetch raw file content."""
    url = f"{RAW}/{owner}/{repo}/{branch}/{path}"
    try:
        r = _session.get(url, headers=HEADERS, timeout=15)
        if r.status_code == 200:
            # Try to decode as text
            try:
                return r.text
            except UnicodeDecodeError:
                logger.warning(f"Binary file skipped: {path}")
                return None
        else:
            logger.debug(f"Failed to fetch {path}: {r.status_code}")
            return None
    except Exception as e:
        logger.debug(f"Error fetching {path}: {e}")
        return None


def get_workflows(url: str) -> list:
    """Fetch GitHub Actions workflow files."""
    try:
        owner, repo = parse_repo(url)
        items = []
        for folder in [".github/workflows"]:
            data = request(f"{API}/repos/{owner}/{repo}/contents/{folder}")
            if isinstance(data, list):
                items.extend(data)
        return items
    except Exception as e:
        logger.debug(f"No workflows found: {e}")
        return []


# ── New endpoints for profile analysis ─────────────────────────────────

def get_user_repos(username: str, max_repos: int = 100) -> list:
    """Fetch all public repos for a user."""
    try:
        max_pages = (max_repos // 100) + 1
        repos = paginate(
            f"{API}/users/{username}/repos",
            {"type": "owner", "sort": "updated", "direction": "desc"},
            max_pages=max_pages,
        )
        return repos[:max_repos]
    except Exception as e:
        logger.error(f"Failed to get user repos: {e}")
        return []


def get_commit_stats(owner: str, repo: str, sha: str) -> Optional[dict]:
    """Fetch detailed commit info including per-file stats."""
    try:
        return request(f"{API}/repos/{owner}/{repo}/commits/{sha}")
    except Exception as e:
        logger.debug(f"Failed to get commit stats: {e}")
        return None


def get_repo_releases(url: str) -> list:
    """Fetch release history."""
    try:
        owner, repo = parse_repo(url)
        return paginate(f"{API}/repos/{owner}/{repo}/releases", max_pages=3)
    except Exception as e:
        logger.debug(f"Failed to get releases: {e}")
        return []


# ── Rate limit check ───────────────────────────────────────────────────

def get_rate_limit() -> dict:
    """Check current rate limit status."""
    try:
        data = request(f"{API}/rate_limit")
        if data:
            core = data.get("resources", {}).get("core", {})
            return {
                "limit": core.get("limit", 0),
                "remaining": core.get("remaining", 0),
                "reset": core.get("reset", 0),
            }
    except Exception as e:
        logger.error(f"Failed to check rate limit: {e}")

    return {"limit": 0, "remaining": 0, "reset": 0}


# ── File fetching ─────────────────────────────────────────────────────

TEXT_EXTENSIONS = (
    ".py", ".js", ".jsx", ".ts", ".tsx",
    ".java", ".cpp", ".c", ".h", ".hpp",
    ".go", ".rb", ".php", ".rs", ".swift",
    ".kt", ".scala", ".cs",
    ".html", ".css", ".scss", ".sass", ".less",
    ".json", ".yml", ".yaml", ".toml", ".cfg", ".ini",
    ".md", ".txt", ".rst", ".xml", ".svg",
    ".env", ".gitignore", ".dockerignore",
    ".sh", ".bash", ".bat", ".ps1",
)

EXACT_NAMES = {
    "dockerfile", "makefile", "vagrantfile",
    "gemfile", "rakefile", "procfile",
    "requirements.txt", "setup.py", "setup.cfg",
    "pyproject.toml", "package.json", "package-lock.json",
    "yarn.lock", "pom.xml", "build.gradle", "go.mod", "go.sum",
    "cargo.toml", "cargo.lock", "composer.json",
    "tsconfig.json", ".eslintrc", ".babelrc",
    "readme.md", "license", "contributing.md",
}


def _should_fetch(item: dict) -> bool:
    """Determine if file should be fetched."""
    if item.get("type") != "blob":
        return False

    size = item.get("size", 0)
    if size > config.max_file_size:
        return False

    path = item.get("path", "")
    name = path.split("/")[-1].lower()

    # Check exact name match
    if name in EXACT_NAMES:
        return True

    # Check extension
    return path.lower().endswith(TEXT_EXTENSIONS)


def fetch_all_files(url: str, tree: list, branch: str) -> dict[str, str]:
    """
    Fetch all relevant files from repository.

    Args:
        url: GitHub repository URL
        tree: Repository tree from GitHub API
        branch: Branch name

    Returns:
        dict: {filepath: content}
    """
    try:
        owner, repo = parse_repo(url)
    except Exception as e:
        logger.error(f"Failed to parse repo URL: {e}")
        return {}

    # Filter files to fetch
    targets = [item for item in tree if _should_fetch(item)]
    logger.info(f"📥 Fetching {len(targets)} files...")

    files: dict[str, str] = {}

    def _download(item):
        """Download single file."""
        path = item["path"]
        try:
            content = get_raw_file(owner, repo, branch, path)
            return path, content
        except Exception as e:
            logger.debug(f"Failed to fetch {path}: {e}")
            return path, None

    # Parallel download with progress
    with cf.ThreadPoolExecutor(max_workers=config.max_workers) as pool:
        futures = {pool.submit(_download, t): t for t in targets}

        completed = 0
        for fut in cf.as_completed(futures):
            completed += 1
            if completed % 50 == 0:
                logger.info(f"  Progress: {completed}/{len(targets)}")

            try:
                path, content = fut.result()
                if content is not None:
                    files[path] = content
            except Exception as e:
                logger.debug(f"Download error: {e}")

    logger.info(f"✓ Successfully fetched {len(files)}/{len(targets)} files")
    return files


def fetch_single_file(url: str, filepath: str, branch: str) -> Optional[str]:
    """Fetch a single file (utility function)."""
    try:
        owner, repo = parse_repo(url)
        return get_raw_file(owner, repo, branch, filepath)
    except Exception as e:
        logger.error(f"Failed to fetch {filepath}: {e}")
        return None
