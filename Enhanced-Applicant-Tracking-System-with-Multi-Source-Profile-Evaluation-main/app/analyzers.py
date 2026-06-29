"""
analyzers.py
────────────
Combined analysis/utility module merging 15 individual modules into one file.

Modules (in dependency order):
  1. nlp_tools         - NLP class, skill extraction, domain detection
  2. semantic_embeddings - Embedding engines
  3. scoring_framework  - ScoreResult dataclass, scoring formulas
  4. ast_analyzer       - AST code analysis
  5. static_analyzer    - Pylint/ESLint integration
  6. code_analyzer      - CodeBERT embeddings
  7. metrics            - Repository metrics
  8. scale_detector     - Scale detection
  9. authorship_analyzer - Authorship analysis
  10. error_analyzer    - Error patterns
  11. copy_detector     - Copy detection
  12. contribution_analyzer - Contribution graphs
  13. fork_handler      - Fork/monorepo handling
  14. ml_scorer         - ML scoring model
  15. shap_explainer    - SHAP explainability
"""

# ═══════════════════════════════════════════════════════════════════════
# STDLIB IMPORTS (deduplicated)
# ═══════════════════════════════════════════════════════════════════════

import ast
import hashlib
import json
import logging
import math
import os
import pickle
import re
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import numpy as np

# ═══════════════════════════════════════════════════════════════════════
# EXTERNAL CONFIG IMPORT (single occurrence)
# ═══════════════════════════════════════════════════════════════════════

from config import config

# ═══════════════════════════════════════════════════════════════════════
# OPTIONAL DEPENDENCY IMPORTS
# ═══════════════════════════════════════════════════════════════════════

# ── spaCy (optional) ─────────────────────────────────────────────────
try:
    import spacy
    from spacy.matcher import PhraseMatcher
    SPACY_AVAILABLE = True
except (ImportError, Exception) as e:
    SPACY_AVAILABLE = False

# ── Gemini API (optional) ────────────────────────────────────────────
GEMINI_AVAILABLE = False
try:
    import google.generativeai as genai
    if config.gemini_api_key:
        genai.configure(api_key=config.gemini_api_key)
        GEMINI_AVAILABLE = True
except ImportError:
    pass

# ── Sentence-BERT (optional) ─────────────────────────────────────────
SBERT_AVAILABLE = False
SBERT_MODEL = None
try:
    from sentence_transformers import SentenceTransformer
    SBERT_AVAILABLE = True
except ImportError:
    pass

# ── scikit-learn (optional) ──────────────────────────────────────────
SKLEARN_AVAILABLE = False
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine
    SKLEARN_AVAILABLE = True
except ImportError:
    pass

# ── transformers / torch (optional, for CodeBERT) ────────────────────
CODEBERT_AVAILABLE = False
_CODEBERT_MODEL = None
_CODEBERT_TOKENIZER = None
try:
    from transformers import AutoTokenizer, AutoModel
    import torch
    CODEBERT_AVAILABLE = True
except ImportError:
    pass

# ── networkx (optional) ──────────────────────────────────────────────
NETWORKX_AVAILABLE = False
try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    pass

# ── XGBoost (optional) ───────────────────────────────────────────────
XGBOOST_AVAILABLE = False
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    pass

# ── LightGBM (optional) ──────────────────────────────────────────────
LIGHTGBM_AVAILABLE = False
try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    pass

# ── SHAP (optional) ──────────────────────────────────────────────────
SHAP_AVAILABLE = False
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    pass


# ═══════════════════════════════════════════════════════════════════════
# NLP TOOLS (was nlp_tools.py)
# ═══════════════════════════════════════════════════════════════════════

"""
Production NLP layer with spaCy and rule-based fallback.

Responsibilities:
  - Skill extraction from text
  - Domain classification
  - Role/seniority detection
  - Responsibility extraction
  - Skill normalization
"""

logger_nlp = logging.getLogger("repo_intelligence.nlp")

if SPACY_AVAILABLE:
    logger_nlp.info("spaCy available")
else:
    logger_nlp.info("spaCy unavailable, using rule-based fallback")
    logger_nlp.warning("spaCy not available - using rule-based fallback")


# ── SKILL GAZETTEER (canonical names + aliases) ──────────────────────

SKILL_GAZETTEER: dict[str, list[str]] = {
    # Languages
    "Python": ["python", "python3", "py"],
    "JavaScript": ["javascript", "js", "ecmascript", "es6"],
    "TypeScript": ["typescript", "ts"],
    "Java": ["java", "java8", "java11", "java17", "java21"],
    "Go": ["golang", "go"],
    "Rust": ["rust", "rustlang"],
    "C++": ["c++", "cpp", "cplusplus"],
    "C#": ["c#", "csharp", "dotnet"],
    "Ruby": ["ruby"],
    "PHP": ["php"],
    "Swift": ["swift"],
    "Kotlin": ["kotlin"],
    "Scala": ["scala"],
    "R": ["r-lang"],

    # Frontend Frameworks
    "React": ["react", "reactjs", "react.js"],
    "Vue": ["vue", "vuejs", "vue.js"],
    "Angular": ["angular", "angularjs"],
    "Svelte": ["svelte", "sveltekit"],
    "Next.js": ["next.js", "nextjs", "next"],
    "Nuxt": ["nuxt", "nuxtjs"],

    # Backend Frameworks
    "Django": ["django"],
    "Flask": ["flask"],
    "FastAPI": ["fastapi", "fast api"],
    "Express": ["express", "expressjs"],
    "NestJS": ["nestjs", "nest.js"],
    "Spring": ["spring", "spring boot", "springboot"],
    "Laravel": ["laravel"],
    "Rails": ["rails", "ruby on rails"],
    "ASP.NET": ["asp.net", "aspnet"],

    # Databases
    "PostgreSQL": ["postgresql", "postgres", "psql"],
    "MySQL": ["mysql"],
    "MongoDB": ["mongodb", "mongo"],
    "Redis": ["redis"],
    "Elasticsearch": ["elasticsearch", "elastic"],
    "SQL": ["sql"],

    # Cloud
    "AWS": ["aws", "amazon web services"],
    "GCP": ["gcp", "google cloud"],
    "Azure": ["azure", "microsoft azure"],
    "Docker": ["docker", "dockerfile"],
    "Kubernetes": ["kubernetes", "k8s"],

    # ML/Data
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch", "torch"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Scikit-learn": ["scikit-learn", "sklearn"],

    # Testing
    "pytest": ["pytest"],
    "Jest": ["jest"],
    "JUnit": ["junit"],
    "Selenium": ["selenium"],

    # General
    "REST": ["rest", "rest api", "restful"],
    "GraphQL": ["graphql"],
    "Git": ["git"],
    "CI/CD": ["ci/cd", "cicd"],
}

# Build reverse lookup
_SURFACE_TO_CANONICAL: dict[str, str] = {}
for canonical, aliases in SKILL_GAZETTEER.items():
    _SURFACE_TO_CANONICAL[canonical.lower()] = canonical
    for alias in aliases:
        _SURFACE_TO_CANONICAL[alias.strip().lower()] = canonical


# ── DOMAIN TAXONOMY ──────────────────────────────────────────────────

DOMAIN_RULES: list[tuple[str, set[str], int]] = [
    ("Full-Stack Web", {
        "React", "Vue", "Angular", "Next.js",
        "Django", "Flask", "FastAPI", "Express", "Spring"
    }, 2),
    ("Frontend UI", {
        "React", "Vue", "Angular", "Svelte", "Next.js",
        "JavaScript", "TypeScript"
    }, 2),
    ("Backend API", {
        "Django", "Flask", "FastAPI", "Express", "NestJS",
        "Spring", "Rails", "Laravel", "REST", "GraphQL"
    }, 1),
    ("Data Engineering", {
        "Pandas", "NumPy", "SQL", "PostgreSQL", "MongoDB", "Elasticsearch"
    }, 2),
    ("ML/AI", {
        "TensorFlow", "PyTorch", "Scikit-learn", "Pandas", "NumPy"
    }, 2),
    ("DevOps/Cloud", {
        "Docker", "Kubernetes", "AWS", "GCP", "Azure", "CI/CD"
    }, 2),
    ("Mobile", {"Swift", "Kotlin"}, 1),
]


# ── ROLE DETECTION ───────────────────────────────────────────────────

ROLE_LEVELS: list[tuple[str, list[str]]] = [
    ("Staff/Principal", ["staff engineer", "principal engineer", "principal developer"]),
    ("Lead", ["lead engineer", "lead developer", "tech lead"]),
    ("Senior", ["senior", "sr.", "sr "]),
    ("Mid", ["mid-level", "midlevel", "associate"]),
    ("Junior", ["junior", "jr.", "entry"]),
]


# ── NLP CLASS ────────────────────────────────────────────────────────

class NLPTools:
    """Production NLP with spaCy or rule-based fallback."""

    def __init__(self, use_spacy: bool = True):
        """Initialize NLP tools."""
        self.use_spacy = use_spacy and SPACY_AVAILABLE
        self.nlp = None
        self.matcher = None

        if self.use_spacy:
            try:
                self._init_spacy()
            except Exception as e:
                logger_nlp.warning(f"Failed to load spaCy: {e}")
                self.use_spacy = False

        if not self.use_spacy:
            logger_nlp.info("Using rule-based NLP (no spaCy)")

    def _init_spacy(self):
        """Initialize spaCy model."""
        model_name = config.spacy_model

        try:
            self.nlp = spacy.load(model_name)
            logger_nlp.info(f"spaCy model loaded: {model_name}")
        except OSError:
            logger_nlp.warning(f"Model {model_name} not found, downloading...")
            subprocess.run(["python", "-m", "spacy", "download", model_name], check=True)
            self.nlp = spacy.load(model_name)

        # Build PhraseMatcher for skills
        self.matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        patterns = []
        for _canonical, _aliases in SKILL_GAZETTEER.items():
            for _alias in [_canonical] + _aliases:
                patterns.append(self.nlp.make_doc(_alias))
        self.matcher.add("SKILLS", patterns)

    def extract_skills(self, text: str) -> dict[str, Any]:
        """
        Extract technical skills from text.

        Returns:
            {
                "skills": [canonical names],
                "skill_frequencies": {skill: count},
                "evidence": {skill: [surface_forms]}
            }
        """
        if self.use_spacy and self.nlp:
            return self._extract_skills_spacy(text)
        else:
            return self._extract_skills_rules(text)

    def _extract_skills_spacy(self, text: str) -> dict:
        """Extract skills using spaCy PhraseMatcher."""
        doc = self.nlp(text.lower())
        matches = self.matcher(doc)

        found = defaultdict(list)
        for match_id, start, end in matches:
            span = doc[start:end]
            surface = span.text
            _canonical = _SURFACE_TO_CANONICAL.get(surface)
            if _canonical:
                found[_canonical].append(surface)

        skills = list(found.keys())
        frequencies = {k: len(v) for k, v in found.items()}

        return {
            "skills": skills,
            "skill_frequencies": frequencies,
            "evidence": dict(found),
        }

    def _extract_skills_rules(self, text: str) -> dict:
        """Rule-based skill extraction (fallback)."""
        lower = f" {text.lower()} "
        found = defaultdict(list)

        for surface, _canonical in sorted(_SURFACE_TO_CANONICAL.items(), key=lambda x: -len(x[0])):
            if len(surface) <= 3:
                pattern = r'(?<![a-z0-9])' + re.escape(surface) + r'(?![a-z0-9])'
                if re.search(pattern, lower):
                    found[_canonical].append(surface)
            else:
                if surface in lower:
                    found[_canonical].append(surface)

        skills = list(found.keys())
        frequencies = {k: len(v) for k, v in found.items()}

        return {
            "skills": skills,
            "skill_frequencies": frequencies,
            "evidence": dict(found),
        }

    def detect_domains(self, skills: list[str]) -> list[dict]:
        """Map skills to engineering domains."""
        skill_set = set(skills)
        domains = []

        for label, required, min_count in DOMAIN_RULES:
            overlap = skill_set & required
            if len(overlap) >= min_count:
                domains.append({
                    "domain": label,
                    "matched_skills": list(overlap),
                    "confidence": round(len(overlap) / len(required), 2),
                })

        domains.sort(key=lambda d: (-len(d["matched_skills"]), -d["confidence"]))
        return domains

    def detect_role_level(self, text: str) -> dict[str, Any]:
        """Detect seniority level."""
        lower = text.lower()

        for level, keywords in ROLE_LEVELS:
            for kw in keywords:
                if kw in lower:
                    return {"level": level, "evidence": kw}

        return {"level": "Unknown", "evidence": ""}

    def extract_responsibilities(self, text: str) -> list[str]:
        """Extract responsibility phrases."""
        verbs = [
            "design", "architect", "build", "develop", "implement",
            "maintain", "deploy", "scale", "lead", "mentor"
        ]

        sentences = re.split(r"[•\-\n;]+", text)
        responsibilities = []

        for sent in sentences:
            stripped = sent.strip()
            if not stripped:
                continue

            first_word = stripped.split()[0].lower().rstrip(".,:") if stripped.split() else ""
            if first_word in verbs:
                responsibilities.append(stripped[:150])

        return responsibilities[:10]  # Limit to top 10

    def normalize_skills(self, raw_skills: list[str]) -> list[str]:
        """Normalize skill names to canonical forms."""
        _canonical_list = []
        for s in raw_skills:
            key = s.strip().lower()
            if key in _SURFACE_TO_CANONICAL:
                _canonical_list.append(_SURFACE_TO_CANONICAL[key])
            else:
                _canonical_list.append(s.strip().title())

        # Deduplicate while preserving order
        return list(dict.fromkeys(_canonical_list))


# ── NLP FACTORY FUNCTION ─────────────────────────────────────────────

@lru_cache(maxsize=1)
def create_nlp(use_spacy: bool = True) -> NLPTools:
    """Create NLP tools instance (cached)."""
    return NLPTools(use_spacy=use_spacy)


# ── NLP CONVENIENCE FUNCTIONS (backward compatible) ──────────────────

def extract_skills(text: str) -> dict[str, Any]:
    """Extract skills (backward compatible)."""
    nlp = create_nlp()
    result = nlp.extract_skills(text)
    # Legacy format compatibility
    return {
        "found": result["skills"],
        "evidence": result["evidence"],
    }


def detect_domains(skills: list[str]) -> list[dict]:
    """Detect domains (backward compatible)."""
    nlp = create_nlp()
    return nlp.detect_domains(skills)


def detect_role_level(text: str) -> dict:
    """Detect role level (backward compatible)."""
    nlp = create_nlp()
    return nlp.detect_role_level(text)


def extract_responsibilities(text: str) -> list[str]:
    """Extract responsibilities (backward compatible)."""
    nlp = create_nlp()
    return nlp.extract_responsibilities(text)


def normalize_skills(raw_skills: list[str]) -> list[str]:
    """Normalize skills (backward compatible)."""
    nlp = create_nlp()
    return nlp.normalize_skills(raw_skills)


# ═══════════════════════════════════════════════════════════════════════
# SEMANTIC EMBEDDINGS (was semantic_embeddings.py)
# ═══════════════════════════════════════════════════════════════════════

"""
Production semantic similarity using Gemini API or Sentence-BERT fallback.

Features:
  - Gemini text-embedding-004 (primary)
  - Sentence-BERT (fallback)
  - LRU caching
  - Batch processing
  - Error handling
"""

logger_embeddings = logging.getLogger("repo_intelligence.embeddings")

if GEMINI_AVAILABLE:
    logger_embeddings.info("Gemini API configured")
if SBERT_AVAILABLE:
    logger_embeddings.info("Sentence-Transformers available")
if SKLEARN_AVAILABLE:
    logger_embeddings.info("scikit-learn available (fallback)")


class SemanticEmbeddings:
    """Production semantic embeddings with multiple backends."""

    def __init__(self, backend: str = "auto"):
        """
        Initialize embeddings engine.

        Args:
            backend: "gemini", "sbert", "tfidf", or "auto"
        """
        self.backend = backend
        self.active_backend = None
        self._initialize_backend()

    def _initialize_backend(self):
        """Select and initialize best available backend."""
        if self.backend == "auto":
            if GEMINI_AVAILABLE:
                self.active_backend = "gemini"
            elif SBERT_AVAILABLE:
                self.active_backend = "sbert"
            elif SKLEARN_AVAILABLE:
                self.active_backend = "tfidf"
            else:
                self.active_backend = "jaccard"
        else:
            self.active_backend = self.backend

        # Initialize SBERT model if needed
        if self.active_backend == "sbert" and SBERT_AVAILABLE:
            global SBERT_MODEL
            if SBERT_MODEL is None:
                try:
                    SBERT_MODEL = SentenceTransformer('all-MiniLM-L6-v2')
                    logger_embeddings.info("SBERT model loaded")
                except Exception as e:
                    logger_embeddings.warning(f"Failed to load SBERT: {e}")
                    self.active_backend = "tfidf"

        logger_embeddings.info(f"Using {self.active_backend} backend for embeddings")

    @lru_cache(maxsize=500)
    def get_embedding(self, text: str) -> np.ndarray:
        """Get embedding for text (cached)."""
        if not text or not text.strip():
            return np.zeros(384)  # Default dimension

        # Use cache key for deterministic caching
        cache_key = hashlib.md5(text.encode()).hexdigest()

        if self.active_backend == "gemini":
            return self._embed_gemini(text)
        elif self.active_backend == "sbert":
            return self._embed_sbert(text)
        elif self.active_backend == "tfidf":
            # TF-IDF doesn't cache well, use on-demand
            return np.array([])
        else:
            return np.array([])

    def _embed_gemini(self, text: str) -> np.ndarray:
        """Get embedding from Gemini API."""
        try:
            result = genai.embed_content(
                model="models/text-embedding-004",
                content=text,
                task_type="semantic_similarity"
            )
            embedding = result['embedding']
            return np.array(embedding, dtype=np.float32)
        except Exception as e:
            logger_embeddings.error(f"Gemini embedding failed: {e}")
            # Fallback to SBERT
            if SBERT_AVAILABLE:
                return self._embed_sbert(text)
            return np.zeros(768)

    def _embed_sbert(self, text: str) -> np.ndarray:
        """Get embedding from Sentence-BERT."""
        try:
            embedding = SBERT_MODEL.encode(text, show_progress_bar=False)
            return embedding.astype(np.float32)
        except Exception as e:
            logger_embeddings.error(f"SBERT embedding failed: {e}")
            return np.zeros(384)

    def similarity(self, text_a: str, text_b: str) -> float:
        """
        Calculate semantic similarity between two texts.

        Returns:
            float: similarity score 0.0 to 1.0
        """
        if not text_a or not text_b:
            return 0.0

        if self.active_backend in ["gemini", "sbert"]:
            emb_a = self.get_embedding(text_a)
            emb_b = self.get_embedding(text_b)

            if emb_a.size == 0 or emb_b.size == 0:
                return 0.0

            # Cosine similarity
            dot_product = np.dot(emb_a, emb_b)
            norm_a = np.linalg.norm(emb_a)
            norm_b = np.linalg.norm(emb_b)

            if norm_a == 0 or norm_b == 0:
                return 0.0

            similarity = dot_product / (norm_a * norm_b)
            # Clip to [0, 1] and handle numerical issues
            return float(max(0.0, min(1.0, (similarity + 1) / 2)))

        elif self.active_backend == "tfidf" and SKLEARN_AVAILABLE:
            return self._similarity_tfidf(text_a, text_b)

        else:
            return self._similarity_jaccard(text_a, text_b)

    def _similarity_tfidf(self, text_a: str, text_b: str) -> float:
        """TF-IDF based similarity."""
        try:
            vectorizer = TfidfVectorizer(
                stop_words="english",
                max_features=1000,
                ngram_range=(1, 2)
            )
            matrix = vectorizer.fit_transform([text_a, text_b])
            sim = sklearn_cosine(matrix[0], matrix[1])[0][0]
            return float(max(0.0, min(1.0, sim)))
        except Exception as e:
            logger_embeddings.error(f"TF-IDF similarity failed: {e}")
            return self._similarity_jaccard(text_a, text_b)

    def _similarity_jaccard(self, text_a: str, text_b: str) -> float:
        """Jaccard similarity (last resort)."""
        def tokenize(text):
            return set(re.findall(r'\w+', text.lower()))

        tokens_a = tokenize(text_a)
        tokens_b = tokenize(text_b)

        if not tokens_a or not tokens_b:
            return 0.0

        intersection = len(tokens_a & tokens_b)
        union = len(tokens_a | tokens_b)

        return intersection / union if union > 0 else 0.0

    def batch_similarity(self, anchor: str, candidates: list[str]) -> list[float]:
        """Calculate similarity of anchor to multiple candidates."""
        if self.active_backend in ["gemini", "sbert"]:
            anchor_emb = self.get_embedding(anchor)

            if anchor_emb.size == 0:
                return [0.0] * len(candidates)

            scores = []
            for candidate in candidates:
                cand_emb = self.get_embedding(candidate)
                if cand_emb.size > 0:
                    score = np.dot(anchor_emb, cand_emb) / (
                        np.linalg.norm(anchor_emb) * np.linalg.norm(cand_emb) + 1e-9
                    )
                    scores.append(float(max(0.0, min(1.0, (score + 1) / 2))))
                else:
                    scores.append(0.0)

            return scores
        else:
            return [self.similarity(anchor, c) for c in candidates]


class RepoJDMatcher:
    """Match repositories to job descriptions."""

    def __init__(self, embeddings: SemanticEmbeddings):
        """Initialize matcher with embeddings engine."""
        self.embeddings = embeddings

    def match_repo_to_jd(
        self,
        repo_intent: str,
        jd_intent: str,
        repo_skills: list[str],
        jd_skills: list[str]
    ) -> dict[str, Any]:
        """
        Match repository to job description.

        Returns:
            {
                "intent_similarity": float,
                "skill_overlap": float,
                "matched_skills": [str],
                "missing_skills": [str],
                "overall_score": float
            }
        """
        # 1. Intent similarity (semantic)
        intent_sim = self.embeddings.similarity(repo_intent, jd_intent)

        # 2. Skill matching
        repo_skill_set = set(s.lower() for s in repo_skills)
        jd_skill_set = set(s.lower() for s in jd_skills)

        matched = repo_skill_set & jd_skill_set
        missing = jd_skill_set - repo_skill_set

        skill_overlap = len(matched) / len(jd_skill_set) if jd_skill_set else 0.0

        # 3. Overall score (weighted)
        overall = (intent_sim * 0.4) + (skill_overlap * 0.6)

        return {
            "intent_similarity": round(intent_sim, 4),
            "skill_overlap": round(skill_overlap, 4),
            "matched_skills": sorted(matched),
            "missing_skills": sorted(missing),
            "overall_score": round(overall * 100, 2),
        }


# ── EMBEDDINGS FACTORY FUNCTIONS ─────────────────────────────────────

@lru_cache(maxsize=1)
def create_embeddings(backend: str = "auto") -> SemanticEmbeddings:
    """Create embeddings instance (cached singleton)."""
    return SemanticEmbeddings(backend=backend)


def create_matcher() -> RepoJDMatcher:
    """Create matcher instance."""
    embeddings = create_embeddings()
    return RepoJDMatcher(embeddings)


# ── EMBEDDINGS BACKWARD COMPATIBILITY ────────────────────────────────

def similarity(text_a: str, text_b: str) -> float:
    """Calculate similarity (backward compatible)."""
    embeddings = create_embeddings()
    return embeddings.similarity(text_a, text_b)


def batch_similarity(anchor: str, candidates: list[str]) -> list[float]:
    """Batch similarity (backward compatible)."""
    embeddings = create_embeddings()
    return embeddings.batch_similarity(anchor, candidates)


def engine_info() -> dict[str, Any]:
    """Get backend information."""
    embeddings = create_embeddings()
    return {
        "backend": embeddings.active_backend,
        "gemini_available": GEMINI_AVAILABLE,
        "sbert_available": SBERT_AVAILABLE,
        "sklearn_available": SKLEARN_AVAILABLE,
    }


# ═══════════════════════════════════════════════════════════════════════
# SCORING FRAMEWORK (was scoring_framework.py)
# ═══════════════════════════════════════════════════════════════════════

"""
Central scoring constants, formulas, and utilities for the ATS pipeline.

Implements:
  - ScoreResult dataclass for uniform score representation
  - Repo-level component scores (Relevance, Quality, Scale)
  - RepoJDScore aggregation
  - GitHubScore profile-level aggregation
  - Final ATS score computation (two formula variants)
"""

logger_scoring = logging.getLogger("repo_intelligence.scoring")


@dataclass
class ScoreResult:
    """Uniform score representation with evidence."""
    score: float = 0.0           # 0-100
    evidence: list = field(default_factory=list)
    breakdown: dict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": round(self.score, 2),
            "evidence": self.evidence,
            "breakdown": {k: round(v, 2) if isinstance(v, float) else v
                         for k, v in self.breakdown.items()},
        }


def normalize_score(raw: float, min_val: float = 0, max_val: float = 100) -> float:
    """Clamp and normalize any raw score to 0-100."""
    return max(min_val, min(max_val, raw))


def _weighted_sum(components: dict[str, tuple[float, float]]) -> float:
    """Compute weighted sum from {name: (score, weight)} dict."""
    total = 0.0
    weight_sum = 0.0
    for _, (score, weight) in components.items():
        total += score * weight
        weight_sum += weight
    return total / weight_sum if weight_sum > 0 else 0.0


def compute_relevance_score(
    readme_sbert_sim: float,
    code_sim: float,
    techstack_match: float,
) -> ScoreResult:
    """
    Relevance Score (0-100).
    = 40% README/desc SBERT similarity
    + 40% CodeBERT code similarity
    + 20% Tech-stack match
    """
    readme_component = readme_sbert_sim * 100 * 0.40
    code_component = code_sim * 100 * 0.40
    tech_component = techstack_match * 100 * 0.20

    score = normalize_score(readme_component + code_component + tech_component)

    return ScoreResult(
        score=score,
        evidence=[
            f"README similarity: {readme_sbert_sim:.2f} (contributes {readme_component:.1f})",
            f"Code similarity: {code_sim:.2f} (contributes {code_component:.1f})",
            f"Tech-stack match: {techstack_match:.2f} (contributes {tech_component:.1f})",
        ],
        breakdown={
            "readme_sbert": readme_component,
            "code_similarity": code_component,
            "techstack_match": tech_component,
        },
    )


def compute_quality_score(
    static_issues_inverted: float,
    complexity_inverted: float,
    tests_ci: float,
    ml_quality: float,
) -> ScoreResult:
    """
    Quality Score (0-100).
    = 35% Static issues (inverted)
    + 20% Complexity (inverted)
    + 25% Tests / CI presence
    + 20% ML Quality Score
    """
    static_component = normalize_score(static_issues_inverted) * 0.35
    complexity_component = normalize_score(complexity_inverted) * 0.20
    tests_component = normalize_score(tests_ci) * 0.25
    ml_component = normalize_score(ml_quality) * 0.20

    score = normalize_score(static_component + complexity_component + tests_component + ml_component)

    return ScoreResult(
        score=score,
        evidence=[
            f"Static analysis: {static_issues_inverted:.1f}/100 (contributes {static_component:.1f})",
            f"Complexity: {complexity_inverted:.1f}/100 (contributes {complexity_component:.1f})",
            f"Tests/CI: {tests_ci:.1f}/100 (contributes {tests_component:.1f})",
            f"ML quality: {ml_quality:.1f}/100 (contributes {ml_component:.1f})",
        ],
        breakdown={
            "static_analysis": static_component,
            "complexity": complexity_component,
            "tests_ci": tests_component,
            "ml_quality": ml_component,
        },
    )


def compute_scale_impact_score(
    stars: int = 0,
    forks: int = 0,
    contributors: int = 0,
    active_months: int = 0,
    releases: int = 0,
    issues_prs_closed: int = 0,
    has_docker: bool = False,
    has_k8s: bool = False,
    has_cloud: bool = False,
    has_ci: bool = False,
) -> ScoreResult:
    """
    Scale/Impact Score (0-100).
    Uses log-scaled community metrics + infrastructure signals.
    """
    # Community metrics (log-scaled, max ~25 each)
    star_score = min(25, math.log(stars + 1, 10) * 10)
    fork_score = min(15, math.log(forks + 1, 10) * 8)
    contrib_score = min(15, math.log(contributors + 1, 2) * 4)

    # Activity metrics
    activity_score = min(15, active_months * 1.5)
    release_score = min(10, releases * 2)
    issue_score = min(10, math.log(issues_prs_closed + 1, 10) * 5)

    # Infrastructure signals (binary bonuses)
    infra_score = 0.0
    if has_docker:
        infra_score += 3
    if has_k8s:
        infra_score += 3
    if has_cloud:
        infra_score += 2
    if has_ci:
        infra_score += 2

    raw = star_score + fork_score + contrib_score + activity_score + release_score + issue_score + infra_score
    score = normalize_score(raw)

    return ScoreResult(
        score=score,
        evidence=[
            f"Stars: {stars} (score {star_score:.1f})",
            f"Forks: {forks} (score {fork_score:.1f})",
            f"Contributors: {contributors} (score {contrib_score:.1f})",
            f"Infrastructure: Docker={has_docker}, K8s={has_k8s}, Cloud={has_cloud}, CI={has_ci}",
        ],
        breakdown={
            "community": star_score + fork_score,
            "contributors": contrib_score,
            "activity": activity_score + release_score + issue_score,
            "infrastructure": infra_score,
        },
    )


def compute_repo_jd_score(
    relevance: ScoreResult,
    quality: ScoreResult,
    scale: ScoreResult,
    weights: Optional[dict[str, float]] = None,
) -> ScoreResult:
    """
    RepoJDScore = 0.5 x Relevance + 0.35 x Quality + 0.15 x Scale
    """
    if weights is None:
        weights = {"relevance": 0.50, "quality": 0.35, "scale": 0.15}

    # Normalize weights
    total_w = sum(weights.values())
    w = {k: v / total_w for k, v in weights.items()}

    score = (
        relevance.score * w.get("relevance", 0.50) +
        quality.score * w.get("quality", 0.35) +
        scale.score * w.get("scale", 0.15)
    )

    return ScoreResult(
        score=normalize_score(score),
        evidence=[
            f"Relevance: {relevance.score:.1f} x {w.get('relevance', 0.50):.2f}",
            f"Quality: {quality.score:.1f} x {w.get('quality', 0.35):.2f}",
            f"Scale: {scale.score:.1f} x {w.get('scale', 0.15):.2f}",
        ],
        breakdown={
            "relevance_component": relevance.score * w.get("relevance", 0.50),
            "quality_component": quality.score * w.get("quality", 0.35),
            "scale_component": scale.score * w.get("scale", 0.15),
        },
    )


def compute_github_score(
    repo_scores: list[dict],
    top_k: int = 10,
) -> ScoreResult:
    """
    GitHubScore = sum(RepoJDScore_i x Authorship_i x Recency_i) / sum(Weights)
    """
    if not repo_scores:
        return ScoreResult(score=0.0, evidence=["No repositories analyzed"])

    # Sort by weighted score descending, take top-k
    for item in repo_scores:
        item["_weighted"] = (
            item.get("repo_jd_score", 0) *
            item.get("authorship", 1.0) *
            item.get("recency", 1.0)
        )

    sorted_repos = sorted(repo_scores, key=lambda x: x["_weighted"], reverse=True)
    top_repos = sorted_repos[:top_k]

    numerator = sum(r["_weighted"] for r in top_repos)
    denominator = sum(
        r.get("authorship", 1.0) * r.get("recency", 1.0)
        for r in top_repos
    )

    score = normalize_score(numerator / denominator if denominator > 0 else 0.0)

    evidence = []
    for r in top_repos[:5]:
        evidence.append(
            f"{r.get('repo_name', '?')}: "
            f"JD={r.get('repo_jd_score', 0):.1f}, "
            f"Auth={r.get('authorship', 0):.2f}, "
            f"Rec={r.get('recency', 0):.2f}"
        )

    return ScoreResult(
        score=score,
        evidence=evidence,
        breakdown={
            "repos_analyzed": len(repo_scores),
            "top_k_used": len(top_repos),
            "numerator": round(numerator, 2),
            "denominator": round(denominator, 2),
        },
    )


def compute_final_ats_score(
    github_score: float,
    leetcode_score: float = 0.0,
    consistency_score: float = 0.0,
    resume_score: Optional[float] = None,
    formula: str = "standard",
) -> ScoreResult:
    """
    Formula 1 (standard):
        Final = 0.50 x GitHub + 0.30 x LeetCode + 0.20 x Consistency

    Formula 2 (role-based):
        Final = 0.45 x GitHub + 0.30 x LeetCode + 0.25 x Resume
    """
    if formula == "role_based" and resume_score is not None:
        score = (
            github_score * 0.45 +
            leetcode_score * 0.30 +
            resume_score * 0.25
        )
        breakdown = {
            "github": github_score * 0.45,
            "leetcode": leetcode_score * 0.30,
            "resume": resume_score * 0.25,
        }
        evidence = [
            f"GitHub: {github_score:.1f} x 0.45 = {github_score * 0.45:.1f}",
            f"LeetCode: {leetcode_score:.1f} x 0.30 = {leetcode_score * 0.30:.1f}",
            f"Resume: {resume_score:.1f} x 0.25 = {resume_score * 0.25:.1f}",
            f"Formula: role-based (45/30/25)",
        ]
    else:
        score = (
            github_score * 0.50 +
            leetcode_score * 0.30 +
            consistency_score * 0.20
        )
        breakdown = {
            "github": github_score * 0.50,
            "leetcode": leetcode_score * 0.30,
            "consistency": consistency_score * 0.20,
        }
        evidence = [
            f"GitHub: {github_score:.1f} x 0.50 = {github_score * 0.50:.1f}",
            f"LeetCode: {leetcode_score:.1f} x 0.30 = {leetcode_score * 0.30:.1f}",
            f"Consistency: {consistency_score:.1f} x 0.20 = {consistency_score * 0.20:.1f}",
            f"Formula: standard (50/30/20)",
        ]

    return ScoreResult(
        score=normalize_score(score),
        evidence=evidence,
        breakdown=breakdown,
    )


# ═══════════════════════════════════════════════════════════════════════
# AST ANALYZER (was ast_analyzer.py)
# ═══════════════════════════════════════════════════════════════════════

"""
AST-based code analysis for proper cyclomatic complexity, function metrics,
variable naming quality, and comment density.

Uses Python stdlib `ast` for Python files; enhanced regex for other languages.
"""

logger_ast = logging.getLogger("repo_intelligence.ast_analyzer")


def analyze_code_ast(filepath: str, content: str) -> dict[str, Any]:
    """Dispatch to AST or regex analysis based on file extension."""
    ext = filepath.rsplit(".", 1)[-1].lower() if "." in filepath else ""

    if ext == "py":
        return _analyze_python_ast(content, filepath)
    elif ext in ("js", "jsx", "ts", "tsx"):
        return _analyze_js_regex(content, filepath)
    elif ext in ("java", "kt", "scala"):
        return _analyze_java_regex(content, filepath)
    elif ext in ("go",):
        return _analyze_go_regex(content, filepath)
    elif ext in ("rs",):
        return _analyze_rust_regex(content, filepath)
    else:
        return _analyze_generic(content, filepath)


def analyze_all_files(files: dict[str, str]) -> dict[str, Any]:
    """Analyze all files and aggregate results."""
    per_file = {}
    for filepath, content in files.items():
        if not content or len(content) < 10:
            continue
        ext = filepath.rsplit(".", 1)[-1].lower() if "." in filepath else ""
        if ext in ("py", "js", "jsx", "ts", "tsx", "java", "go", "rs", "kt", "scala",
                    "cpp", "c", "h", "hpp", "cs", "rb", "php", "swift"):
            try:
                per_file[filepath] = analyze_code_ast(filepath, content)
            except Exception as e:
                logger_ast.debug(f"AST analysis failed for {filepath}: {e}")

    return {
        "per_file": per_file,
        "aggregate": _aggregate_results(per_file),
    }


def _analyze_python_ast(content: str, filepath: str) -> dict[str, Any]:
    """Proper McCabe cyclomatic complexity using Python AST."""
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return _analyze_generic(content, filepath)

    functions = []
    classes = []
    total_complexity = 1  # Base

    for node in ast.walk(tree):
        # Count decision points for McCabe complexity
        if isinstance(node, (ast.If, ast.For, ast.While, ast.ExceptHandler,
                             ast.With, ast.Assert)):
            total_complexity += 1
        elif isinstance(node, ast.BoolOp):
            total_complexity += len(node.values) - 1
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            total_complexity += 1

        # Extract function info
        if isinstance(node, ast.FunctionDef) or isinstance(node, ast.AsyncFunctionDef):
            func_complexity = _function_complexity(node)
            func_lines = _node_line_count(node)
            func_nesting = _max_nesting_depth(node)
            functions.append({
                "name": node.name,
                "line": node.lineno,
                "complexity": func_complexity,
                "lines": func_lines,
                "nesting_depth": func_nesting,
                "args": len(node.args.args),
                "has_docstring": _has_docstring(node),
            })

        if isinstance(node, ast.ClassDef):
            classes.append({
                "name": node.name,
                "line": node.lineno,
                "methods": len([n for n in ast.walk(node)
                               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]),
            })

    lines = content.split("\n")
    total_lines = len(lines)
    code_lines = len([l for l in lines if l.strip() and not l.strip().startswith("#")])
    comment_lines = len([l for l in lines if l.strip().startswith("#")])
    docstring_lines = _count_docstring_lines(content)

    # Variable name quality
    var_score = _variable_name_quality(tree)

    avg_func_len = (sum(f["lines"] for f in functions) / len(functions)) if functions else 0
    max_nesting = max((f["nesting_depth"] for f in functions), default=0)
    avg_complexity = (sum(f["complexity"] for f in functions) / len(functions)) if functions else total_complexity

    return {
        "language": "python",
        "filepath": filepath,
        "total_lines": total_lines,
        "code_lines": code_lines,
        "comment_lines": comment_lines + docstring_lines,
        "comment_density": (comment_lines + docstring_lines) / max(total_lines, 1),
        "cyclomatic_complexity": total_complexity,
        "avg_function_complexity": round(avg_complexity, 2),
        "functions": functions[:50],
        "function_count": len(functions),
        "class_count": len(classes),
        "avg_function_length": round(avg_func_len, 1),
        "max_nesting_depth": max_nesting,
        "variable_name_score": var_score,
        "has_type_hints": _has_type_hints(tree),
    }


def _function_complexity(node: ast.AST) -> int:
    """McCabe complexity for a single function."""
    complexity = 1
    for child in ast.walk(node):
        if isinstance(child, (ast.If, ast.For, ast.While, ast.ExceptHandler,
                              ast.With, ast.Assert)):
            complexity += 1
        elif isinstance(child, ast.BoolOp):
            complexity += len(child.values) - 1
        elif isinstance(child, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            complexity += 1
    return complexity


def _node_line_count(node: ast.AST) -> int:
    """Count lines in an AST node."""
    if hasattr(node, "end_lineno") and hasattr(node, "lineno"):
        return node.end_lineno - node.lineno + 1
    return 0


def _max_nesting_depth(node: ast.AST, depth: int = 0) -> int:
    """Calculate max nesting depth within a node."""
    max_depth = depth
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.If, ast.For, ast.While, ast.With, ast.Try,
                              ast.ExceptHandler)):
            child_depth = _max_nesting_depth(child, depth + 1)
            max_depth = max(max_depth, child_depth)
        else:
            child_depth = _max_nesting_depth(child, depth)
            max_depth = max(max_depth, child_depth)
    return max_depth


def _has_docstring(node: ast.AST) -> bool:
    """Check if function/class has a docstring."""
    if node.body and isinstance(node.body[0], ast.Expr):
        val = node.body[0].value
        if isinstance(val, ast.Constant) and isinstance(val.value, str):
            return True
    return False


def _count_docstring_lines(content: str) -> int:
    """Count lines inside triple-quoted strings."""
    count = 0
    in_docstring = False
    delimiter = None
    for line in content.split("\n"):
        stripped = line.strip()
        if not in_docstring:
            if '"""' in stripped or "'''" in stripped:
                delim = '"""' if '"""' in stripped else "'''"
                # Check if it opens and closes on same line
                occurrences = stripped.count(delim)
                if occurrences == 1:
                    in_docstring = True
                    delimiter = delim
                    count += 1
                elif occurrences >= 2:
                    count += 1
        else:
            count += 1
            if delimiter and delimiter in stripped:
                in_docstring = False
                delimiter = None
    return count


def _variable_name_quality(tree: ast.AST) -> float:
    """Score variable naming quality (0-100)."""
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.append(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.append(node.name)

    if not names:
        return 50.0

    good_count = 0
    for name in names:
        if name.startswith("_"):
            name = name.lstrip("_")
        if not name:
            continue
        # Good: descriptive (length > 2), uses snake_case or camelCase
        if len(name) > 2 and (name.islower() or "_" in name or name[0].islower()):
            good_count += 1
        elif len(name) == 1 and name in ("i", "j", "k", "x", "y", "n", "e", "f"):
            good_count += 0.5  # Common loop/math variables

    return min(100, (good_count / len(names)) * 100) if names else 50.0


def _has_type_hints(tree: ast.AST) -> bool:
    """Check if any functions use type hints."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.returns is not None:
                return True
            for arg in node.args.args:
                if arg.annotation is not None:
                    return True
    return False


def _analyze_js_regex(content: str, filepath: str) -> dict[str, Any]:
    """Enhanced regex analysis for JS/TS."""
    lines = content.split("\n")
    total_lines = len(lines)
    code_lines = len([l for l in lines if l.strip() and not l.strip().startswith("//")])
    comment_lines = len([l for l in lines if l.strip().startswith("//")])

    # Block comments
    block_comments = len(re.findall(r'/\*[\s\S]*?\*/', content))
    comment_lines += block_comments * 3  # Approximate

    # Functions
    func_pattern = r'(?:function\s+(\w+)|(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?(?:\([^)]*\)|[a-zA-Z_$][\w$]*)\s*=>|(\w+)\s*\([^)]*\)\s*\{)'
    functions = re.findall(func_pattern, content)
    func_count = len(functions)

    # Complexity keywords
    complexity = 1
    for kw in ["if", "else if", "for", "while", "switch", "case", "catch", "&&", "\\|\\|", "\\?"]:
        complexity += len(re.findall(rf'\b{kw}\b' if not kw.startswith("\\") else kw, content))

    # Classes
    class_count = len(re.findall(r'\bclass\s+\w+', content))

    # Nesting
    max_nesting = _estimate_brace_nesting(content)

    return {
        "language": "javascript" if filepath.endswith((".js", ".jsx")) else "typescript",
        "filepath": filepath,
        "total_lines": total_lines,
        "code_lines": code_lines,
        "comment_lines": comment_lines,
        "comment_density": comment_lines / max(total_lines, 1),
        "cyclomatic_complexity": min(complexity, 200),
        "avg_function_complexity": round(complexity / max(func_count, 1), 2),
        "function_count": func_count,
        "class_count": class_count,
        "avg_function_length": 0,
        "max_nesting_depth": max_nesting,
        "variable_name_score": _js_variable_quality(content),
        "has_type_hints": filepath.endswith((".ts", ".tsx")),
    }


def _js_variable_quality(content: str) -> float:
    """Estimate JS variable naming quality."""
    vars_found = re.findall(r'(?:const|let|var)\s+(\w+)', content)
    if not vars_found:
        return 50.0
    good = sum(1 for v in vars_found if len(v) > 2 and (v[0].islower() or v.startswith("_")))
    return min(100, (good / len(vars_found)) * 100)


def _analyze_java_regex(content: str, filepath: str) -> dict[str, Any]:
    """Regex analysis for Java/Kotlin/Scala."""
    lines = content.split("\n")
    total_lines = len(lines)
    comment_lines = len([l for l in lines if l.strip().startswith(("//", "*", "/*"))])
    code_lines = total_lines - comment_lines

    func_pattern = r'(?:public|private|protected|static|\s)+[\w<>\[\]]+\s+(\w+)\s*\('
    functions = re.findall(func_pattern, content)
    class_count = len(re.findall(r'\bclass\s+\w+', content))

    complexity = 1
    for kw in ["if", "else if", "for", "while", "switch", "case", "catch", "&&", "\\|\\|"]:
        complexity += len(re.findall(rf'\b{kw}\b' if not kw.startswith("\\") else kw, content))

    return {
        "language": "java",
        "filepath": filepath,
        "total_lines": total_lines,
        "code_lines": code_lines,
        "comment_lines": comment_lines,
        "comment_density": comment_lines / max(total_lines, 1),
        "cyclomatic_complexity": min(complexity, 200),
        "avg_function_complexity": round(complexity / max(len(functions), 1), 2),
        "function_count": len(functions),
        "class_count": class_count,
        "avg_function_length": 0,
        "max_nesting_depth": _estimate_brace_nesting(content),
        "variable_name_score": 60.0,
        "has_type_hints": True,
    }


def _analyze_go_regex(content: str, filepath: str) -> dict[str, Any]:
    """Regex analysis for Go."""
    lines = content.split("\n")
    total_lines = len(lines)
    comment_lines = len([l for l in lines if l.strip().startswith("//")])

    func_count = len(re.findall(r'\bfunc\s+', content))
    struct_count = len(re.findall(r'\btype\s+\w+\s+struct\b', content))

    complexity = 1
    for kw in ["if", "for", "switch", "case", "select"]:
        complexity += len(re.findall(rf'\b{kw}\b', content))

    return {
        "language": "go",
        "filepath": filepath,
        "total_lines": total_lines,
        "code_lines": total_lines - comment_lines,
        "comment_lines": comment_lines,
        "comment_density": comment_lines / max(total_lines, 1),
        "cyclomatic_complexity": min(complexity, 200),
        "avg_function_complexity": round(complexity / max(func_count, 1), 2),
        "function_count": func_count,
        "class_count": struct_count,
        "avg_function_length": 0,
        "max_nesting_depth": _estimate_brace_nesting(content),
        "variable_name_score": 65.0,
        "has_type_hints": True,
    }


def _analyze_rust_regex(content: str, filepath: str) -> dict[str, Any]:
    """Regex analysis for Rust."""
    lines = content.split("\n")
    total_lines = len(lines)
    comment_lines = len([l for l in lines if l.strip().startswith("//")])

    func_count = len(re.findall(r'\bfn\s+\w+', content))
    struct_count = len(re.findall(r'\bstruct\s+\w+', content))

    complexity = 1
    for kw in ["if", "for", "while", "match", "loop"]:
        complexity += len(re.findall(rf'\b{kw}\b', content))

    return {
        "language": "rust",
        "filepath": filepath,
        "total_lines": total_lines,
        "code_lines": total_lines - comment_lines,
        "comment_lines": comment_lines,
        "comment_density": comment_lines / max(total_lines, 1),
        "cyclomatic_complexity": min(complexity, 200),
        "avg_function_complexity": round(complexity / max(func_count, 1), 2),
        "function_count": func_count,
        "class_count": struct_count,
        "avg_function_length": 0,
        "max_nesting_depth": _estimate_brace_nesting(content),
        "variable_name_score": 70.0,
        "has_type_hints": True,
    }


def _analyze_generic(content: str, filepath: str) -> dict[str, Any]:
    """Generic regex-based analysis."""
    lines = content.split("\n")
    total_lines = len(lines)
    comment_lines = len([l for l in lines if l.strip().startswith(("#", "//", "*", "/*"))])

    complexity = 1
    for kw in ["if", "for", "while", "switch", "case", "except", "catch"]:
        complexity += len(re.findall(rf'\b{kw}\b', content))

    return {
        "language": "unknown",
        "filepath": filepath,
        "total_lines": total_lines,
        "code_lines": total_lines - comment_lines,
        "comment_lines": comment_lines,
        "comment_density": comment_lines / max(total_lines, 1),
        "cyclomatic_complexity": min(complexity, 200),
        "avg_function_complexity": complexity,
        "function_count": 0,
        "class_count": 0,
        "avg_function_length": 0,
        "max_nesting_depth": 0,
        "variable_name_score": 50.0,
        "has_type_hints": False,
    }


def _estimate_brace_nesting(content: str) -> int:
    """Estimate max brace nesting depth."""
    depth = 0
    max_depth = 0
    for ch in content:
        if ch == "{":
            depth += 1
            max_depth = max(max_depth, depth)
        elif ch == "}":
            depth = max(0, depth - 1)
    return min(max_depth, 15)


def _aggregate_results(per_file: dict[str, dict]) -> dict[str, Any]:
    """Aggregate per-file AST results."""
    if not per_file:
        return {
            "total_functions": 0,
            "total_classes": 0,
            "avg_complexity": 0,
            "avg_function_length": 0,
            "max_nesting_depth": 0,
            "avg_comment_density": 0,
            "avg_variable_name_score": 50.0,
            "total_code_lines": 0,
            "files_analyzed": 0,
        }

    results = list(per_file.values())
    total_funcs = sum(r.get("function_count", 0) for r in results)
    total_classes = sum(r.get("class_count", 0) for r in results)
    total_code_lines = sum(r.get("code_lines", 0) for r in results)

    complexities = [r.get("cyclomatic_complexity", 1) for r in results]
    avg_complexity = sum(complexities) / len(complexities) if complexities else 0

    func_lengths = [r.get("avg_function_length", 0) for r in results if r.get("avg_function_length", 0) > 0]
    avg_func_len = sum(func_lengths) / len(func_lengths) if func_lengths else 0

    nestings = [r.get("max_nesting_depth", 0) for r in results]
    max_nesting = max(nestings) if nestings else 0

    densities = [r.get("comment_density", 0) for r in results]
    avg_density = sum(densities) / len(densities) if densities else 0

    var_scores = [r.get("variable_name_score", 50) for r in results]
    avg_var = sum(var_scores) / len(var_scores) if var_scores else 50.0

    return {
        "total_functions": total_funcs,
        "total_classes": total_classes,
        "avg_complexity": round(avg_complexity, 2),
        "avg_function_length": round(avg_func_len, 1),
        "max_nesting_depth": max_nesting,
        "avg_comment_density": round(avg_density, 3),
        "avg_variable_name_score": round(avg_var, 1),
        "total_code_lines": total_code_lines,
        "files_analyzed": len(results),
    }


def compute_code_quality_from_ast(per_file_results: dict[str, dict]) -> dict[str, Any]:
    """Compute a quality score from AST analysis results."""
    agg = _aggregate_results(per_file_results)

    # Complexity score (inverted)
    avg_c = agg["avg_complexity"]
    if avg_c <= 5:
        complexity_score = 100
    elif avg_c <= 10:
        complexity_score = 80
    elif avg_c <= 20:
        complexity_score = 60
    elif avg_c <= 40:
        complexity_score = 40
    else:
        complexity_score = 20

    # Nesting score (inverted)
    nesting = agg["max_nesting_depth"]
    nesting_score = max(0, 100 - nesting * 12)

    # Comment density score
    density = agg["avg_comment_density"]
    if density >= 0.15:
        comment_score = 100
    elif density >= 0.08:
        comment_score = 70
    elif density >= 0.03:
        comment_score = 50
    else:
        comment_score = 30

    # Variable naming score
    var_score = agg["avg_variable_name_score"]

    # Function length score (inverted)
    avg_len = agg["avg_function_length"]
    if avg_len <= 15:
        length_score = 100
    elif avg_len <= 30:
        length_score = 75
    elif avg_len <= 60:
        length_score = 50
    else:
        length_score = 25

    overall = (
        complexity_score * 0.30 +
        nesting_score * 0.15 +
        comment_score * 0.15 +
        var_score * 0.20 +
        length_score * 0.20
    )

    return {
        "overall_score": round(overall, 1),
        "complexity_score": complexity_score,
        "nesting_score": nesting_score,
        "comment_score": comment_score,
        "variable_name_score": round(var_score, 1),
        "function_length_score": length_score,
        "aggregate": agg,
    }


# ═══════════════════════════════════════════════════════════════════════
# STATIC ANALYZER (was static_analyzer.py)
# ═══════════════════════════════════════════════════════════════════════

"""
Static code analysis integration via Pylint (Python) and ESLint (JS/TS).

Runs tools via subprocess, parses JSON output, produces normalized quality scores.
Graceful fallback: returns score 50 if tools are unavailable.
"""

logger_static = logging.getLogger("repo_intelligence.static_analyzer")


def _tool_available(tool: str) -> bool:
    """Check if a CLI tool is available."""
    try:
        result = subprocess.run(
            [tool, "--version"],
            capture_output=True, text=True, timeout=10,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return False


PYLINT_AVAILABLE = _tool_available("pylint")
ESLINT_AVAILABLE = _tool_available("eslint")

if PYLINT_AVAILABLE:
    logger_static.info("Pylint available for Python analysis")
if ESLINT_AVAILABLE:
    logger_static.info("ESLint available for JS/TS analysis")


def run_static_analysis(
    files: dict[str, str],
    timeout: int = 120,
) -> dict[str, Any]:
    """
    Run static analysis across all files.

    Returns:
        {overall_score, python_results, js_results, issues, evidence}
    """
    python_files = {k: v for k, v in files.items() if k.endswith(".py")}
    js_files = {k: v for k, v in files.items()
                if k.endswith((".js", ".jsx", ".ts", ".tsx"))}

    python_result = run_pylint_on_content(python_files, timeout) if python_files else None
    js_result = run_eslint_on_content(js_files, timeout) if js_files else None

    all_issues = []
    scores = []
    evidence = []

    if python_result:
        all_issues.extend(python_result.get("issues", []))
        scores.append(python_result.get("score", 50))
        evidence.append(f"Python ({len(python_files)} files): score {python_result.get('score', 50):.0f}/100")

    if js_result:
        all_issues.extend(js_result.get("issues", []))
        scores.append(js_result.get("score", 50))
        evidence.append(f"JS/TS ({len(js_files)} files): score {js_result.get('score', 50):.0f}/100")

    if not scores:
        evidence.append("No static analysis tools available or no applicable files")
        overall = 50.0
    else:
        overall = sum(scores) / len(scores)

    return {
        "overall_score": round(overall, 1),
        "python_results": python_result,
        "js_results": js_result,
        "issues": all_issues[:100],
        "issue_count": len(all_issues),
        "evidence": evidence,
    }


def run_pylint_on_content(
    files: dict[str, str],
    timeout: int = 60,
) -> dict[str, Any]:
    """Run Pylint on Python file contents."""
    if not PYLINT_AVAILABLE:
        return _heuristic_python_score(files)

    tmp_dir = None
    try:
        tmp_dir = tempfile.mkdtemp(prefix="pylint_")
        file_paths = []

        for filepath, content in list(files.items())[:50]:  # Limit files
            safe_name = filepath.replace("/", "_").replace("\\", "_")
            tmp_path = os.path.join(tmp_dir, safe_name)
            with open(tmp_path, "w", encoding="utf-8", errors="replace") as f:
                f.write(content)
            file_paths.append(tmp_path)

        if not file_paths:
            return {"score": 50, "issues": [], "evidence": "No files to analyze"}

        result = subprocess.run(
            ["pylint", "--output-format=json", "--disable=C0114,C0115,C0116",
             "--max-line-length=120"] + file_paths,
            capture_output=True, text=True, timeout=timeout,
            cwd=tmp_dir,
        )

        issues = _parse_pylint_output(result.stdout)
        score = _compute_pylint_score(issues, files)

        return {
            "score": score,
            "issues": issues[:50],
            "issue_count": len(issues),
            "tool": "pylint",
        }

    except subprocess.TimeoutExpired:
        logger_static.warning("Pylint timed out")
        return _heuristic_python_score(files)
    except Exception as e:
        logger_static.warning(f"Pylint failed: {e}")
        return _heuristic_python_score(files)
    finally:
        if tmp_dir and os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _parse_pylint_output(output: str) -> list[dict]:
    """Parse Pylint JSON output."""
    if not output or not output.strip():
        return []
    try:
        data = json.loads(output)
        issues = []
        for item in data:
            issues.append({
                "type": item.get("type", "convention"),
                "symbol": item.get("symbol", ""),
                "message": item.get("message", ""),
                "line": item.get("line", 0),
                "file": item.get("path", ""),
                "severity": _pylint_severity(item.get("type", "")),
            })
        return issues
    except json.JSONDecodeError:
        return []


def _pylint_severity(msg_type: str) -> str:
    """Map Pylint message type to severity."""
    severity_map = {
        "error": "error",
        "fatal": "error",
        "warning": "warning",
        "convention": "info",
        "refactor": "info",
    }
    return severity_map.get(msg_type, "info")


def _compute_pylint_score(issues: list[dict], files: dict) -> float:
    """Compute score from Pylint issues."""
    total_loc = sum(len(c.split("\n")) for c in files.values())
    if total_loc == 0:
        return 50.0

    # Weight by severity
    error_count = sum(1 for i in issues if i.get("severity") == "error")
    warning_count = sum(1 for i in issues if i.get("severity") == "warning")
    info_count = sum(1 for i in issues if i.get("severity") == "info")

    # Weighted issue density per 100 LOC
    weighted_issues = error_count * 3 + warning_count * 1.5 + info_count * 0.5
    density = (weighted_issues / total_loc) * 100

    # Invert: fewer issues = higher score
    score = max(0, 100 - density * 5)
    return round(score, 1)


def run_eslint_on_content(
    files: dict[str, str],
    timeout: int = 60,
) -> dict[str, Any]:
    """Run ESLint on JS/TS file contents."""
    if not ESLINT_AVAILABLE:
        return _heuristic_js_score(files)

    tmp_dir = None
    try:
        tmp_dir = tempfile.mkdtemp(prefix="eslint_")
        file_paths = []

        for filepath, content in list(files.items())[:50]:
            safe_name = filepath.replace("/", "_").replace("\\", "_")
            tmp_path = os.path.join(tmp_dir, safe_name)
            with open(tmp_path, "w", encoding="utf-8", errors="replace") as f:
                f.write(content)
            file_paths.append(tmp_path)

        if not file_paths:
            return {"score": 50, "issues": [], "evidence": "No files"}

        result = subprocess.run(
            ["eslint", "-f", "json", "--no-eslintrc"] + file_paths,
            capture_output=True, text=True, timeout=timeout,
            cwd=tmp_dir,
        )

        issues = _parse_eslint_output(result.stdout)
        score = _compute_eslint_score(issues, files)

        return {
            "score": score,
            "issues": issues[:50],
            "issue_count": len(issues),
            "tool": "eslint",
        }

    except subprocess.TimeoutExpired:
        logger_static.warning("ESLint timed out")
        return _heuristic_js_score(files)
    except Exception as e:
        logger_static.warning(f"ESLint failed: {e}")
        return _heuristic_js_score(files)
    finally:
        if tmp_dir and os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _parse_eslint_output(output: str) -> list[dict]:
    """Parse ESLint JSON output."""
    if not output or not output.strip():
        return []
    try:
        data = json.loads(output)
        issues = []
        for file_result in data:
            for msg in file_result.get("messages", []):
                issues.append({
                    "type": "error" if msg.get("severity", 1) == 2 else "warning",
                    "symbol": msg.get("ruleId", ""),
                    "message": msg.get("message", ""),
                    "line": msg.get("line", 0),
                    "file": file_result.get("filePath", ""),
                    "severity": "error" if msg.get("severity", 1) == 2 else "warning",
                })
        return issues
    except json.JSONDecodeError:
        return []


def _compute_eslint_score(issues: list[dict], files: dict) -> float:
    """Compute score from ESLint issues."""
    total_loc = sum(len(c.split("\n")) for c in files.values())
    if total_loc == 0:
        return 50.0

    error_count = sum(1 for i in issues if i.get("severity") == "error")
    warning_count = sum(1 for i in issues if i.get("severity") == "warning")

    weighted = error_count * 3 + warning_count * 1
    density = (weighted / total_loc) * 100

    score = max(0, 100 - density * 5)
    return round(score, 1)


def _heuristic_python_score(files: dict[str, str]) -> dict[str, Any]:
    """Heuristic Python analysis when Pylint unavailable."""
    issues = []
    for filepath, content in files.items():
        # Check common issues
        patterns = [
            (r'except\s*:', "Bare except clause", "warning"),
            (r'eval\(', "Use of eval()", "error"),
            (r'exec\(', "Use of exec()", "error"),
            (r'import\s+\*', "Star import", "warning"),
            (r'def\s+\w+\([^)]*=\[\]', "Mutable default argument", "warning"),
            (r'global\s+', "Global variable usage", "info"),
        ]
        for pattern, message, severity in patterns:
            matches = re.findall(pattern, content)
            if matches:
                issues.append({
                    "type": severity,
                    "symbol": "heuristic",
                    "message": message,
                    "file": filepath,
                    "severity": severity,
                    "count": len(matches),
                })

    total_loc = sum(len(c.split("\n")) for c in files.values())
    total_issues = sum(i.get("count", 1) for i in issues)
    density = (total_issues / max(total_loc, 1)) * 100
    score = max(0, min(100, 100 - density * 10))

    return {
        "score": round(score, 1),
        "issues": issues[:30],
        "issue_count": len(issues),
        "tool": "heuristic",
    }


def _heuristic_js_score(files: dict[str, str]) -> dict[str, Any]:
    """Heuristic JS analysis when ESLint unavailable."""
    issues = []
    for filepath, content in files.items():
        patterns = [
            (r'\bvar\s+', "Use of var (prefer const/let)", "warning"),
            (r'==(?!=)', "Loose equality (use ===)", "warning"),
            (r'console\.log\(', "Console.log statement", "info"),
            (r'eval\(', "Use of eval()", "error"),
            (r'innerHTML\s*=', "innerHTML assignment (XSS risk)", "error"),
        ]
        for pattern, message, severity in patterns:
            matches = re.findall(pattern, content)
            if matches:
                issues.append({
                    "type": severity,
                    "symbol": "heuristic",
                    "message": message,
                    "file": filepath,
                    "severity": severity,
                    "count": len(matches),
                })

    total_loc = sum(len(c.split("\n")) for c in files.values())
    total_issues = sum(i.get("count", 1) for i in issues)
    density = (total_issues / max(total_loc, 1)) * 100
    score = max(0, min(100, 100 - density * 8))

    return {
        "score": round(score, 1),
        "issues": issues[:30],
        "issue_count": len(issues),
        "tool": "heuristic",
    }


# ═══════════════════════════════════════════════════════════════════════
# CODE ANALYZER (was code_analyzer.py)
# ═══════════════════════════════════════════════════════════════════════

"""
Code semantic embeddings using CodeBERT or fallback backends.

Compares code embeddings against JD text to answer:
"Does this code do what the JD needs?"

Backend fallback chain: CodeBERT -> SBERT -> TF-IDF -> Jaccard
"""

logger_code = logging.getLogger("repo_intelligence.code_analyzer")

if CODEBERT_AVAILABLE:
    logger_code.info("CodeBERT (transformers) available")
else:
    logger_code.info("transformers not installed - CodeBERT unavailable, using SBERT fallback")


class CodeEmbeddings:
    """Code semantic embedding engine with multi-backend fallback."""

    def __init__(self, backend: str = "auto"):
        self.backend = backend
        self.active_backend = None
        self._text_embeddings = None
        self._initialize()

    def _initialize(self):
        """Select best available backend."""
        if self.backend == "auto":
            if CODEBERT_AVAILABLE:
                self.active_backend = "codebert"
            else:
                self.active_backend = "sbert_fallback"
        else:
            self.active_backend = self.backend

        # Initialize CodeBERT if selected
        if self.active_backend == "codebert":
            try:
                self._init_codebert()
            except Exception as e:
                logger_code.warning(f"CodeBERT init failed: {e}, falling back to SBERT")
                self.active_backend = "sbert_fallback"

        # Fall back to text embeddings engine (now in same file)
        if self.active_backend == "sbert_fallback":
            try:
                self._text_embeddings = create_embeddings()
                logger_code.info("Using SBERT/text embeddings for code analysis")
            except Exception:
                self.active_backend = "jaccard"

        logger_code.info(f"Code embeddings: using {self.active_backend}")

    def _init_codebert(self):
        """Initialize CodeBERT model."""
        global _CODEBERT_MODEL, _CODEBERT_TOKENIZER
        if _CODEBERT_MODEL is None:
            model_name = "microsoft/codebert-base"
            _CODEBERT_TOKENIZER = AutoTokenizer.from_pretrained(model_name)
            _CODEBERT_MODEL = AutoModel.from_pretrained(model_name)
            _CODEBERT_MODEL.eval()
            logger_code.info("CodeBERT model loaded")

    def embed_code(self, code: str) -> np.ndarray:
        """Get embedding for a code snippet."""
        if not code or not code.strip():
            return np.zeros(768)

        # Truncate very long code
        code = code[:2000]

        if self.active_backend == "codebert":
            return self._embed_codebert(code)
        elif self.active_backend == "sbert_fallback" and self._text_embeddings:
            return self._text_embeddings.get_embedding(code)
        else:
            return np.zeros(768)

    def _embed_codebert(self, code: str) -> np.ndarray:
        """Get CodeBERT embedding."""
        try:
            inputs = _CODEBERT_TOKENIZER(
                code, return_tensors="pt", truncation=True,
                max_length=512, padding=True,
            )
            with torch.no_grad():
                outputs = _CODEBERT_MODEL(**inputs)
            # Use [CLS] token embedding
            embedding = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
            return embedding.astype(np.float32)
        except Exception as e:
            logger_code.debug(f"CodeBERT embedding failed: {e}")
            if self._text_embeddings:
                return self._text_embeddings.get_embedding(code)
            return np.zeros(768)

    def code_to_jd_similarity(
        self,
        code_snippets: list[str],
        jd_text: str,
    ) -> float:
        """Average cosine similarity of code embeddings vs JD embedding."""
        if not code_snippets or not jd_text:
            return 0.0

        jd_emb = self.embed_code(jd_text)
        if np.linalg.norm(jd_emb) == 0:
            return 0.0

        similarities = []
        for snippet in code_snippets:
            code_emb = self.embed_code(snippet)
            norm_code = np.linalg.norm(code_emb)
            norm_jd = np.linalg.norm(jd_emb)
            if norm_code > 0 and norm_jd > 0:
                sim = np.dot(code_emb, jd_emb) / (norm_code * norm_jd)
                # Normalize from [-1,1] to [0,1]
                similarities.append(float(max(0.0, min(1.0, (sim + 1) / 2))))

        return sum(similarities) / len(similarities) if similarities else 0.0

    def code_semantic_score(
        self,
        files: dict[str, str],
        jd_text: str,
        max_files: int = 20,
    ) -> dict[str, Any]:
        """
        Aggregate code-JD similarity across sampled files.

        Samples the largest/most representative files.
        """
        if not files or not jd_text:
            return {
                "score": 0.0,
                "files_analyzed": 0,
                "evidence": ["No code files or JD text provided"],
            }

        # Select representative code files
        code_files = _select_representative_files(files, max_files)

        # Extract code snippets (functions/classes or full content)
        snippets = []
        for filepath, content in code_files.items():
            extracted = _extract_code_summary(content, filepath)
            if extracted:
                snippets.append(extracted)

        if not snippets:
            return {
                "score": 0.0,
                "files_analyzed": 0,
                "evidence": ["No extractable code snippets"],
            }

        sim = self.code_to_jd_similarity(snippets, jd_text)

        return {
            "score": round(sim * 100, 2),
            "raw_similarity": round(sim, 4),
            "files_analyzed": len(snippets),
            "backend": self.active_backend,
            "evidence": [
                f"Analyzed {len(snippets)} code files",
                f"Code-JD similarity: {sim:.3f}",
                f"Backend: {self.active_backend}",
            ],
        }


CODE_EXTENSIONS = {".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".go",
                   ".rs", ".cpp", ".c", ".rb", ".php", ".kt", ".scala", ".cs", ".swift"}


def _select_representative_files(
    files: dict[str, str],
    max_files: int = 20,
) -> dict[str, str]:
    """Select the most representative code files for analysis."""
    code_files = {}
    for filepath, content in files.items():
        ext = "." + filepath.rsplit(".", 1)[-1].lower() if "." in filepath else ""
        if ext in CODE_EXTENSIONS and content and len(content.strip()) > 50:
            code_files[filepath] = content

    if len(code_files) <= max_files:
        return code_files

    # Sort by content length (proxy for importance), take top-k
    sorted_files = sorted(code_files.items(), key=lambda x: len(x[1]), reverse=True)
    return dict(sorted_files[:max_files])


def _extract_code_summary(content: str, filepath: str) -> str:
    """Extract a representative summary of the code file."""
    lines = content.split("\n")

    # For large files, extract imports + function/class signatures + docstrings
    if len(lines) > 100:
        summary_lines = []

        # Imports (first 30 lines or until non-import)
        for line in lines[:30]:
            stripped = line.strip()
            if stripped.startswith(("import ", "from ", "require(", "#include",
                                    "using ", "package ")):
                summary_lines.append(stripped)

        # Function/class signatures
        for line in lines:
            stripped = line.strip()
            if re.match(r'^(def |class |function |const \w+ = |async |export |pub fn |fn |func )', stripped):
                summary_lines.append(stripped)

        if summary_lines:
            return "\n".join(summary_lines[:50])

    # For smaller files, use full content (truncated)
    return content[:2000]


@lru_cache(maxsize=1)
def create_code_embeddings(backend: str = "auto") -> CodeEmbeddings:
    """Create code embeddings instance (cached singleton)."""
    return CodeEmbeddings(backend=backend)


# ═══════════════════════════════════════════════════════════════════════
# METRICS (was metrics.py)
# ═══════════════════════════════════════════════════════════════════════

"""
Comprehensive code metrics analysis with improved error handling.
Analyzes 15 categories of repository characteristics.
"""

logger_metrics = logging.getLogger("repo_intelligence.metrics")


def calculate_metrics(files: dict[str, str], tree: list, commits: list) -> dict[str, Any]:
    """
    Run complete metrics analysis.

    Args:
        files: {filepath: content}
        tree: Repository tree structure
        commits: Commit history

    Returns:
        Comprehensive metrics dict
    """
    logger_metrics.info("Analyzing repository metrics...")

    metrics = {
        "totals": _calculate_totals(files),
        "per_file": _per_file_metrics(files),
        "dependencies": _extract_dependencies(files),
        "frontend": _detect_frontend(files),
        "routes": _detect_routes(files),
        "architecture": _detect_architecture(files),
        "entry_points": _find_entry_points(files),
        "testing": _analyze_testing(files, tree),
        "devops": _analyze_devops(files, tree),
        "documentation": _analyze_documentation(files, tree),
        "git_history": _analyze_git_history(commits),
        "all_bugs": _detect_bugs(files),
        "all_security": _detect_security_issues(files),
        "duplicates": _find_duplicates(files),
    }

    # Enhanced AST analysis (proper cyclomatic complexity) - now in same file
    try:
        ast_results = analyze_all_files(files)
        metrics["ast_analysis"] = ast_results.get("aggregate", {})
        metrics["ast_quality"] = compute_code_quality_from_ast(ast_results.get("per_file", {}))
    except Exception as e:
        logger_metrics.debug(f"AST analysis skipped: {e}")

    # Static code analysis - now in same file
    try:
        static_results = run_static_analysis(files)
        metrics["static_analysis"] = {
            "overall_score": static_results.get("overall_score", 50),
            "issue_count": static_results.get("issue_count", 0),
            "evidence": static_results.get("evidence", []),
        }
    except Exception as e:
        logger_metrics.debug(f"Static analysis skipped: {e}")

    logger_metrics.info("Metrics analysis complete")
    return metrics


def _calculate_totals(files: dict) -> dict:
    """Calculate total LOC and file count."""
    total_loc = 0
    total_comment_lines = 0

    for content in files.values():
        lines = content.split('\n')
        total_loc += len([l for l in lines if l.strip()])
        total_comment_lines += len([l for l in lines if l.strip().startswith(('#', '//', '/*', '*', '"""', "'''"))])

    return {
        "lines_of_code": total_loc,
        "files_analyzed": len(files),
        "comment_lines": total_comment_lines,
        "comment_ratio": round(total_comment_lines / max(total_loc, 1), 3),
    }


def _per_file_metrics(files: dict) -> dict:
    """Calculate per-file metrics."""
    per_file = {}

    for path, content in files.items():
        lines = content.split('\n')
        code_lines = [l for l in lines if l.strip() and not l.strip().startswith('#')]

        per_file[path] = {
            "total_lines": len(lines),
            "code_lines": len(code_lines),
            "cyclomatic": _estimate_complexity(content),
            "max_nesting": _estimate_nesting(content),
        }

    return per_file


def _estimate_complexity(content: str) -> int:
    """Estimate cyclomatic complexity."""
    complexity_keywords = ['if', 'elif', 'else', 'for', 'while', 'except', 'and', 'or', 'case', 'switch']
    count = 1  # Base complexity

    for keyword in complexity_keywords:
        count += len(re.findall(rf'\b{keyword}\b', content, re.IGNORECASE))

    return min(count, 100)  # Cap at 100


def _estimate_nesting(content: str) -> int:
    """Estimate maximum nesting depth."""
    max_depth = 0

    for line in content.split('\n'):
        stripped = line.lstrip()
        if stripped:
            indent = len(line) - len(stripped)
            depth = indent // 4  # Assume 4-space indents
            max_depth = max(max_depth, depth)

    return min(max_depth, 10)  # Cap at 10


def _extract_dependencies(files: dict) -> list[dict]:
    """Extract dependencies from package files."""
    deps = []

    # Python requirements.txt
    if "requirements.txt" in files:
        for line in files["requirements.txt"].split('\n'):
            line = line.strip()
            if line and not line.startswith('#'):
                name = line.split('==')[0].split('>=')[0].split('<=')[0].strip()
                version = ""
                if '==' in line:
                    version = line.split('==')[1].strip()
                deps.append({"name": name, "version_spec": version, "source_file": "requirements.txt"})

    # package.json
    for path, content in files.items():
        if path.endswith('package.json'):
            try:
                data = json.loads(content)
                for name, version in data.get("dependencies", {}).items():
                    deps.append({"name": name, "version_spec": version, "source_file": path})
            except:
                pass

    return deps[:100]  # Limit


def _detect_frontend(files: dict) -> dict:
    """Detect frontend framework and features."""
    frontend = {
        "framework": None,
        "state_management": [],
        "uses_hooks": False,
    }

    all_content = " ".join(files.values()).lower()

    # Detect framework
    if "from react" in all_content or "import react" in all_content:
        frontend["framework"] = "React"
        if "usestate" in all_content or "useeffect" in all_content:
            frontend["uses_hooks"] = True
        if "redux" in all_content:
            frontend["state_management"].append("Redux")
    elif "vue" in all_content and ("new vue" in all_content or "createapp" in all_content):
        frontend["framework"] = "Vue"
        if "vuex" in all_content:
            frontend["state_management"].append("Vuex")
    elif "angular" in all_content and "@angular" in all_content:
        frontend["framework"] = "Angular"

    return frontend


def _detect_routes(files: dict) -> list[dict]:
    """Detect API routes."""
    routes = []

    # Flask routes
    flask_pattern = r'@app\.route\(["\']([^"\']+)["\'].*?methods=\[([^\]]+)\]'

    # Express routes (app.get, router.get, etc.)
    express_pattern = r'(?:app|router)\.(get|post|put|delete|patch)\(["\']([^"\']+)["\']'

    # Django URLs
    django_pattern = r'path\(["\']([^"\']+)["\']'

    for path, content in files.items():
        # Flask
        for match in re.finditer(flask_pattern, content):
            route_path, methods = match.groups()
            for method in methods.split(','):
                routes.append({"method": method.strip(' "\'\n'), "path": route_path, "file": path})

        # Express
        for match in re.finditer(express_pattern, content):
            method, route_path = match.groups()
            routes.append({"method": method.upper(), "path": route_path, "file": path})

        # Django
        if 'urls.py' in path:
            for match in re.finditer(django_pattern, content):
                routes.append({"method": "GET", "path": match.group(1), "file": path})

    return routes[:50]  # Limit


def _detect_architecture(files: dict) -> dict:
    """Detect architectural patterns."""
    patterns = set()
    style = "Unknown"

    all_content = " ".join(files.values()).lower()

    # Detect patterns
    if "class" in all_content and "factory" in all_content:
        patterns.add("Factory")
    if "singleton" in all_content or "__new__" in all_content:
        patterns.add("Singleton")
    if "observer" in all_content or "subscribe" in all_content:
        patterns.add("Observer")

    # Detect style
    if "microservice" in all_content:
        style = "Microservices"
    elif "api" in all_content and ("rest" in all_content or "graphql" in all_content):
        style = "API-Driven"
    elif len([f for f in files if "model" in f.lower()]) > 2:
        style = "MVC"
    else:
        style = "Monolithic"

    return {
        "style": style,
        "patterns": sorted(patterns),
    }


def _find_entry_points(files: dict) -> list[str]:
    """Find main entry points."""
    entry_points = []

    for path in files.keys():
        name = path.split('/')[-1].lower()
        if name in ['main.py', 'app.py', 'index.js', 'server.js', 'main.go', 'main.java']:
            entry_points.append(path)
        elif '__main__' in files[path]:
            entry_points.append(path)

    return entry_points[:10]


def _analyze_testing(files: dict, tree: list) -> dict:
    """Analyze testing setup."""
    test_files = []
    frameworks = set()

    for item in tree:
        if item.get("type") == "blob":
            path = item.get("path", "").lower()
            if "test" in path or "spec" in path:
                test_files.append(path)

    all_content = " ".join(files.values()).lower()

    if "pytest" in all_content or "import pytest" in all_content:
        frameworks.add("pytest")
    if "unittest" in all_content:
        frameworks.add("unittest")
    if "jest" in all_content:
        frameworks.add("Jest")
    if "junit" in all_content:
        frameworks.add("JUnit")

    return {
        "has_tests": len(test_files) > 0,
        "test_file_count": len(test_files),
        "test_files": test_files[:20],
        "frameworks": sorted(frameworks),
        "coverage_config": [f for f in files.keys() if ".coveragerc" in f or "coverage.xml" in f],
    }


def _analyze_devops(files: dict, tree: list) -> dict:
    """Analyze DevOps setup."""
    has_docker = any("dockerfile" in f.lower() for f in files.keys())
    has_compose = any("docker-compose" in f.lower() for f in files.keys())
    has_k8s = any("kubernetes" in f.lower() or f.endswith(".yaml") for f in files.keys())

    ci_tools = set()
    if any(".github/workflows" in item.get("path", "") for item in tree):
        ci_tools.add("GitHub Actions")
    if ".travis.yml" in files:
        ci_tools.add("Travis CI")
    if ".gitlab-ci.yml" in files:
        ci_tools.add("GitLab CI")
    if "Jenkinsfile" in files:
        ci_tools.add("Jenkins")

    return {
        "docker": has_docker,
        "docker_compose": has_compose,
        "kubernetes": has_k8s,
        "ci_tools": sorted(ci_tools),
        "makefile": "Makefile" in files or "makefile" in files,
        "vagrantfile": "Vagrantfile" in files,
    }


def _analyze_documentation(files: dict, tree: list) -> dict:
    """Analyze documentation quality."""
    readme_path = None
    readme_lines = 0
    quality = "missing"

    for path in files.keys():
        if "readme.md" in path.lower():
            readme_path = path
            readme_lines = len(files[path].split('\n'))

            if readme_lines > 100:
                quality = "comprehensive"
            elif readme_lines > 30:
                quality = "good"
            else:
                quality = "minimal"
            break

    return {
        "readme_path": readme_path,
        "readme_lines": readme_lines,
        "readme_quality": quality,
        "has_contributing": any("contributing" in f.lower() for f in files.keys()),
        "has_license": any("license" in f.lower() for f in files.keys()),
        "has_api_docs": any("api" in f.lower() and f.endswith(".md") for f in files.keys()),
        "inline_comment_ratio": _calculate_comment_ratio(files),
    }


def _calculate_comment_ratio(files: dict) -> float:
    """Calculate overall comment ratio."""
    total_lines = 0
    comment_lines = 0

    for content in files.values():
        lines = content.split('\n')
        total_lines += len(lines)
        comment_lines += len([l for l in lines if l.strip().startswith(('#', '//', '/*'))])

    return comment_lines / max(total_lines, 1)


def _analyze_git_history(commits: list) -> dict:
    """Analyze git commit history."""
    if not commits:
        return {}

    author_commits = defaultdict(int)
    dates = []

    for commit in commits:
        author = commit.get("commit", {}).get("author", {}).get("name", "Unknown")
        author_commits[author] += 1

        date_str = commit.get("commit", {}).get("author", {}).get("date")
        if date_str:
            dates.append(date_str)

    # Calculate bus factor
    sorted_authors = sorted(author_commits.items(), key=lambda x: -x[1])
    total_commits = sum(author_commits.values())
    cumulative = 0
    bus_factor = 0

    for _, count in sorted_authors:
        cumulative += count
        bus_factor += 1
        if cumulative / total_commits >= 0.8:
            break

    return {
        "first_commit": dates[-1] if dates else None,
        "last_commit": dates[0] if dates else None,
        "commits_per_day": round(len(commits) / max((len(set(dates))), 1), 2),
        "bus_factor": bus_factor,
        "author_commits": dict(sorted_authors[:10]),
    }


def _detect_bugs(files: dict) -> list[dict]:
    """Detect potential bugs."""
    bugs = []

    bug_patterns = [
        (r'except\s*:', "Bare except clause"),
        (r'eval\(', "Use of eval() - security risk"),
        (r'exec\(', "Use of exec() - security risk"),
        (r'def\s+\w+\([^)]*=\[\]', "Mutable default argument"),
    ]

    for path, content in files.items():
        for pattern, issue in bug_patterns:
            matches = list(re.finditer(pattern, content))
            if matches:
                lines = [content[:m.start()].count('\n') + 1 for m in matches]
                bugs.append({"file": path, "issue": issue, "lines": lines[:5]})

    return bugs[:30]


def _detect_security_issues(files: dict) -> list[dict]:
    """Detect security issues."""
    issues = []

    security_patterns = [
        (r'password\s*=\s*["\'][^"\']+["\']', "Hardcoded password"),
        (r'api[_-]?key\s*=\s*["\'][^"\']+["\']', "Hardcoded API key"),
        (r'\.execute\([^)]*%s', "Potential SQL injection"),
        (r'pickle\.loads?\(', "Unsafe deserialization"),
    ]

    for path, content in files.items():
        for pattern, issue in security_patterns:
            matches = list(re.finditer(pattern, content, re.IGNORECASE))
            if matches:
                lines = [content[:m.start()].count('\n') + 1 for m in matches]
                issues.append({"file": path, "issue": issue, "lines": lines[:3]})

    return issues[:30]


def _find_duplicates(files: dict) -> list[dict]:
    """Find duplicated code lines."""
    line_files = defaultdict(list)

    for path, content in files.items():
        for line in content.split('\n'):
            stripped = line.strip()
            if len(stripped) > 30 and not stripped.startswith('#'):
                line_files[stripped].append(path)

    duplicates = []
    for line, file_list in line_files.items():
        if len(file_list) >= 3:
            duplicates.append({"line": line, "files": file_list[:5]})

    return duplicates[:20]


# ═══════════════════════════════════════════════════════════════════════
# SCALE DETECTOR (was scale_detector.py)
# ═══════════════════════════════════════════════════════════════════════

"""
Detects real-world project scale signals to differentiate
production systems from toy projects.

Weighting:
  30% Deployment / Cloud evidence
  25% Team / Process metrics
  25% Releases / Stability
  20% Community / Impact (log-scaled)
"""

logger_scale = logging.getLogger("repo_intelligence.scale_detector")


def detect_project_scale(
    files: dict[str, str],
    tree: list[dict],
    meta: dict,
    contributors: list[dict],
    commits: list[dict],
    issues: list[dict],
    pulls: list[dict],
) -> ScoreResult:
    """
    Detect real-world scale signals.

    Returns ScoreResult with:
      30% Deployment + 25% Team/Process + 25% Releases/Stability + 20% Community
    """
    deployment = detect_deployment_ops(files, tree)
    runtime = detect_runtime_interfaces(files)
    team = detect_team_process(contributors, pulls, issues, commits)
    community = detect_community_impact(meta)
    stability = detect_stability_maturity(files, tree, commits)

    # Merge deployment + runtime
    deploy_score = (deployment["score"] * 0.6 + runtime["score"] * 0.4)

    # Weighted total
    score = (
        deploy_score * 0.30 +
        team["score"] * 0.25 +
        stability["score"] * 0.25 +
        community["score"] * 0.20
    )

    evidence = []
    evidence.extend(deployment.get("signals", [])[:3])
    evidence.extend(team.get("signals", [])[:2])
    evidence.extend(stability.get("signals", [])[:2])
    evidence.extend(community.get("signals", [])[:2])

    return ScoreResult(
        score=normalize_score(score),
        evidence=evidence,
        breakdown={
            "deployment_ops": round(deploy_score, 1),
            "team_process": round(team["score"], 1),
            "stability": round(stability["score"], 1),
            "community": round(community["score"], 1),
            "deployment_detail": deployment,
            "runtime_detail": runtime,
            "team_detail": team,
            "community_detail": community,
            "stability_detail": stability,
        },
    )


def detect_deployment_ops(files: dict[str, str], tree: list[dict]) -> dict[str, Any]:
    """Detect deployment infrastructure signals."""
    signals = []
    score = 0

    all_paths = set()
    for item in tree:
        all_paths.add(item.get("path", "").lower())
    all_paths.update(k.lower() for k in files.keys())

    file_content_lower = {k.lower(): v.lower() for k, v in files.items()}
    all_content = " ".join(file_content_lower.values())

    # Docker
    if any("dockerfile" in p for p in all_paths):
        signals.append("Dockerfile found")
        score += 15
    if any("docker-compose" in p for p in all_paths):
        signals.append("Docker Compose found")
        score += 10

    # Kubernetes
    k8s_patterns = ["kubernetes", "k8s", "helm", "kustomize"]
    for pat in k8s_patterns:
        if any(pat in p for p in all_paths) or pat in all_content:
            signals.append(f"Kubernetes/{pat} detected")
            score += 12
            break

    # Terraform / IaC
    if any(p.endswith(".tf") for p in all_paths) or "terraform" in all_content:
        signals.append("Terraform IaC detected")
        score += 12

    # Cloud SDK
    cloud_markers = {
        "aws": ["boto3", "aws-sdk", "aws_", "s3", "lambda", "dynamodb", "cloudformation"],
        "gcp": ["google-cloud", "gcloud", "firebase", "bigquery"],
        "azure": ["azure-", "microsoft.azure"],
    }
    for provider, markers in cloud_markers.items():
        if any(m in all_content for m in markers):
            signals.append(f"Cloud ({provider.upper()}) detected")
            score += 10
            break

    # CI/CD
    ci_patterns = [
        (".github/workflows", "GitHub Actions"),
        (".travis.yml", "Travis CI"),
        (".gitlab-ci.yml", "GitLab CI"),
        ("jenkinsfile", "Jenkins"),
        (".circleci", "CircleCI"),
        ("bitbucket-pipelines", "Bitbucket Pipelines"),
    ]
    for pattern, name in ci_patterns:
        if any(pattern in p for p in all_paths):
            signals.append(f"CI/CD: {name}")
            score += 10
            break

    # CD pipeline markers
    if "deploy" in all_content and ("production" in all_content or "staging" in all_content):
        signals.append("Deployment pipeline references found")
        score += 5

    return {
        "score": min(100, score),
        "signals": signals,
    }


def detect_runtime_interfaces(files: dict[str, str]) -> dict[str, Any]:
    """Detect runtime interfaces and integrations."""
    signals = []
    score = 0

    all_content = " ".join(files.values()).lower()
    all_paths = set(k.lower() for k in files.keys())

    # OpenAPI / Swagger
    if any(p for p in all_paths if "swagger" in p or "openapi" in p):
        signals.append("OpenAPI/Swagger spec found")
        score += 20

    # Message queues
    queues = ["kafka", "rabbitmq", "celery", "redis queue", "bull", "sqs"]
    for q in queues:
        if q in all_content:
            signals.append(f"Message queue: {q}")
            score += 15
            break

    # Database migrations
    migration_patterns = ["alembic", "migrate", "migration", "knex", "sequelize", "typeorm"]
    for m in migration_patterns:
        if m in all_content or any(m in p for p in all_paths):
            signals.append(f"DB migration: {m}")
            score += 15
            break

    # CLI tools
    cli_patterns = ["argparse", "click", "typer", "commander", "yargs", "cobra"]
    for c in cli_patterns:
        if c in all_content:
            signals.append(f"CLI framework: {c}")
            score += 10
            break

    # WebSocket / real-time
    if "websocket" in all_content or "socket.io" in all_content:
        signals.append("WebSocket / real-time communication")
        score += 10

    # Monitoring / logging
    if any(m in all_content for m in ["prometheus", "grafana", "datadog", "sentry", "newrelic"]):
        signals.append("Monitoring/observability detected")
        score += 10

    return {
        "score": min(100, score),
        "signals": signals,
    }


def detect_team_process(
    contributors: list[dict],
    pulls: list[dict],
    issues: list[dict],
    commits: list[dict],
) -> dict[str, Any]:
    """Detect team/process signals."""
    signals = []
    score = 0

    # Multiple contributors
    contrib_count = len(contributors)
    if contrib_count >= 10:
        signals.append(f"{contrib_count} contributors (large team)")
        score += 25
    elif contrib_count >= 5:
        signals.append(f"{contrib_count} contributors (medium team)")
        score += 18
    elif contrib_count >= 2:
        signals.append(f"{contrib_count} contributors (small team)")
        score += 10

    # PR review culture
    if pulls:
        merged_prs = [p for p in pulls if p.get("merged_at") or p.get("state") == "closed"]
        pr_ratio = len(merged_prs) / len(pulls) if pulls else 0
        if len(merged_prs) > 20:
            signals.append(f"Active PR culture ({len(merged_prs)} merged PRs)")
            score += 20
        elif len(merged_prs) > 5:
            signals.append(f"PR workflow present ({len(merged_prs)} merged PRs)")
            score += 12

    # Issue management
    if issues:
        closed_issues = [i for i in issues if i.get("state") == "closed"]
        if len(closed_issues) > 20:
            signals.append(f"Active issue management ({len(closed_issues)} closed)")
            score += 15
        elif len(closed_issues) > 5:
            signals.append(f"Issue tracking present ({len(closed_issues)} closed)")
            score += 8

    # Commit message quality (check for conventional commits)
    if commits:
        conventional = sum(1 for c in commits
                          if re.match(r'^(feat|fix|docs|style|refactor|test|chore)\(',
                                      c.get("commit", {}).get("message", "")))
        if conventional > len(commits) * 0.3:
            signals.append("Conventional commit messages")
            score += 10

    # Branching strategy (inferred from PR count)
    if pulls and len(pulls) > 10:
        signals.append("Branch-based development workflow")
        score += 10

    return {
        "score": min(100, score),
        "signals": signals,
        "contributors": contrib_count,
        "prs_merged": len([p for p in pulls if p.get("state") == "closed"]) if pulls else 0,
    }


def detect_community_impact(meta: dict) -> dict[str, Any]:
    """Detect community/impact signals (log-scaled)."""
    signals = []
    score = 0

    stars = meta.get("stargazers_count", 0)
    forks = meta.get("forks_count", 0)
    watchers = meta.get("subscribers_count", 0)

    # Stars (log-scaled)
    if stars > 0:
        star_score = min(40, math.log(stars + 1, 10) * 15)
        signals.append(f"{stars} stars (log-score: {star_score:.0f})")
        score += star_score

    # Forks (log-scaled)
    if forks > 0:
        fork_score = min(30, math.log(forks + 1, 10) * 12)
        signals.append(f"{forks} forks (log-score: {fork_score:.0f})")
        score += fork_score

    # Watchers
    if watchers > 10:
        signals.append(f"{watchers} watchers")
        score += min(15, math.log(watchers + 1, 10) * 8)

    # Topics / keywords
    topics = meta.get("topics", [])
    if topics:
        signals.append(f"Topics: {', '.join(topics[:5])}")
        score += min(10, len(topics) * 2)

    # Homepage (deployed/documented)
    if meta.get("homepage"):
        signals.append("Has homepage/demo URL")
        score += 5

    return {
        "score": min(100, score),
        "signals": signals,
        "stars": stars,
        "forks": forks,
    }


def detect_stability_maturity(
    files: dict[str, str],
    tree: list[dict],
    commits: list[dict],
) -> dict[str, Any]:
    """Detect stability/maturity signals."""
    signals = []
    score = 0

    all_paths = set(k.lower() for k in files.keys())
    for item in tree:
        all_paths.add(item.get("path", "").lower())

    all_content = " ".join(files.values()).lower()

    # CHANGELOG
    if any("changelog" in p for p in all_paths):
        signals.append("CHANGELOG present")
        score += 20

    # Semantic versioning
    version_patterns = re.findall(r'(?:version|__version__)\s*=\s*["\'](\d+\.\d+\.\d+)', all_content)
    if version_patterns:
        signals.append(f"Semantic versioning ({version_patterns[0]})")
        score += 15

    # License
    if any("license" in p for p in all_paths):
        signals.append("License present")
        score += 10

    # Contributing guide
    if any("contributing" in p for p in all_paths):
        signals.append("Contributing guide present")
        score += 10

    # Code of conduct
    if any("code_of_conduct" in p for p in all_paths):
        signals.append("Code of conduct present")
        score += 5

    # Active maintenance (commit recency)
    if commits:
        try:
            last_date_str = commits[0].get("commit", {}).get("author", {}).get("date", "")
            if last_date_str:
                last_date = datetime.fromisoformat(last_date_str.replace("Z", "+00:00"))
                days_ago = (datetime.now(last_date.tzinfo) - last_date).days
                if days_ago < 30:
                    signals.append(f"Actively maintained (last commit {days_ago}d ago)")
                    score += 20
                elif days_ago < 90:
                    signals.append(f"Recently maintained ({days_ago}d ago)")
                    score += 12
                elif days_ago < 365:
                    score += 5
        except (ValueError, TypeError):
            pass

    # Long commit history
    if len(commits) > 200:
        signals.append(f"Mature project ({len(commits)}+ commits)")
        score += 15
    elif len(commits) > 50:
        signals.append(f"Established project ({len(commits)} commits)")
        score += 8

    return {
        "score": min(100, score),
        "signals": signals,
    }


# ═══════════════════════════════════════════════════════════════════════
# AUTHORSHIP ANALYZER (was authorship_analyzer.py)
# ═══════════════════════════════════════════════════════════════════════
"""
Authorship analysis: contribution percentage, vendored code filtering,
commit density, and authorship scoring.
"""
logger_authorship = logging.getLogger("repo_intelligence.authorship")

VENDORED_PATTERNS = [
    r"node_modules/", r"vendor/", r"third_party/", r"third-party/",
    r"dist/", r"build/", r"\.min\.(js|css)$", r"__pycache__/",
    r"\.egg-info/", r"venv/", r"\.venv/", r"env/", r"site-packages/",
    r"bower_components/", r"packages/.*lock", r"yarn\.lock$",
    r"package-lock\.json$", r"\.bundle/", r"target/", r"bin/", r"obj/",
    r"\.gradle/", r"\.idea/", r"\.vscode/", r"coverage/", r"\.nyc_output/",
    r"generated/", r"auto-generated", r"proto-gen/",
]
_VENDORED_RE = re.compile("|".join(VENDORED_PATTERNS), re.IGNORECASE)


def analyze_authorship(
    username: str, commits: list[dict], tree: list[dict],
    contributors: list[dict] = None,
) -> dict[str, Any]:
    """Calculate authorship signals for a given username."""
    if not commits:
        return {"authorship_score": 0.5, "commit_percentage": 0.0,
                "files_touched_ratio": 0.0, "vendored_excluded": 0,
                "commit_density": {}, "evidence": ["No commit history available"]}
    real_files, vendored_files = filter_vendored_files(tree)
    total_real_files = len(real_files)
    commit_pct = _commit_percentage(commits, username)
    files_touched = _estimate_files_touched(commits, username)
    touch_ratio = files_touched / max(total_real_files, 1)
    density = calculate_commit_density(commits, username)
    contrib_rank = _contributor_rank(contributors, username) if contributors else None
    authorship_score = _compute_authorship_score(commit_pct, touch_ratio, density, contrib_rank)
    evidence = [
        f"Commit percentage: {commit_pct:.1%}",
        f"Files touched ratio: {touch_ratio:.1%} ({files_touched}/{total_real_files})",
        f"Vendored files excluded: {len(vendored_files)}",
    ]
    if contrib_rank is not None:
        evidence.append(f"Contributor rank: #{contrib_rank}")
    return {"authorship_score": round(authorship_score, 3),
            "commit_percentage": round(commit_pct, 4),
            "files_touched_ratio": round(touch_ratio, 4),
            "vendored_excluded": len(vendored_files),
            "commit_density": density, "evidence": evidence}


def filter_vendored_files(tree: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split tree into (real_files, vendored_files)."""
    real, vendored = [], []
    for item in tree:
        path = item.get("path", "")
        if item.get("type") != "blob":
            continue
        if _VENDORED_RE.search(path):
            vendored.append(item)
        else:
            real.append(item)
    return real, vendored


def _commit_percentage(commits: list[dict], username: str) -> float:
    """Calculate what percentage of commits belong to this user."""
    if not commits:
        return 0.0
    user_lower = username.lower()
    user_commits = 0
    for commit in commits:
        author_login = (commit.get("author") or {}).get("login", "").lower()
        author_name = commit.get("commit", {}).get("author", {}).get("name", "").lower()
        if author_login == user_lower or author_name == user_lower:
            user_commits += 1
    return user_commits / len(commits)


def _estimate_files_touched(commits: list[dict], username: str) -> int:
    """Estimate how many unique files this user has touched."""
    user_lower = username.lower()
    touched_files = set()
    for commit in commits:
        author_login = (commit.get("author") or {}).get("login", "").lower()
        author_name = commit.get("commit", {}).get("author", {}).get("name", "").lower()
        if author_login == user_lower or author_name == user_lower:
            touched_files.add(commit.get("sha", "")[:8])
    return len(touched_files) * 3


def calculate_commit_density(commits: list[dict], username: str) -> dict[str, Any]:
    """Commits per week/month for this author."""
    user_lower = username.lower()
    dates = []
    for commit in commits:
        author_login = (commit.get("author") or {}).get("login", "").lower()
        author_name = commit.get("commit", {}).get("author", {}).get("name", "").lower()
        if author_login == user_lower or author_name == user_lower:
            date_str = commit.get("commit", {}).get("author", {}).get("date", "")
            if date_str:
                try:
                    dt = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
                    dates.append(dt)
                except (ValueError, TypeError):
                    pass
    if not dates:
        return {"commits_per_week": 0, "commits_per_month": 0, "active_weeks": 0}
    dates.sort()
    span_days = max((dates[-1] - dates[0]).days, 1)
    weeks = max(span_days / 7, 1)
    months = max(span_days / 30, 1)
    week_set = set()
    for d in dates:
        week_set.add(d.isocalendar()[:2])
    return {"commits_per_week": round(len(dates) / weeks, 2),
            "commits_per_month": round(len(dates) / months, 2),
            "active_weeks": len(week_set), "total_commits": len(dates),
            "span_days": span_days}


def _contributor_rank(contributors: list[dict], username: str) -> int:
    """Find user's rank in contributor list (1-based)."""
    user_lower = username.lower()
    for i, contrib in enumerate(contributors):
        if (contrib.get("login") or "").lower() == user_lower:
            return i + 1
    return len(contributors) + 1


def _compute_authorship_score(commit_pct: float, touch_ratio: float,
                               density: dict, contrib_rank: int = None) -> float:
    """Compute authorship score (0-1)."""
    commit_component = min(0.4, commit_pct * 0.5)
    touch_component = min(0.3, touch_ratio * 0.4)
    active_weeks = density.get("active_weeks", 0)
    density_component = min(0.2, active_weeks * 0.02)
    rank_component = 0.0
    if contrib_rank is not None:
        if contrib_rank == 1:
            rank_component = 0.1
        elif contrib_rank <= 3:
            rank_component = 0.06
        elif contrib_rank <= 5:
            rank_component = 0.03
    score = commit_component + touch_component + density_component + rank_component
    return min(1.0, max(0.0, score / 0.9))


# ═══════════════════════════════════════════════════════════════════════
# ERROR ANALYZER (was error_analyzer.py)
# ═══════════════════════════════════════════════════════════════════════
"""
Analyzes error patterns across commit history.
"""
logger_error = logging.getLogger("repo_intelligence.error_analyzer")

ERROR_PATTERNS = {
    "bug_fix": [r'\bfix(?:ed|es|ing)?\b', r'\bbug\b', r'\bpatch\b', r'\bhotfix\b',
                r'\bresolve[ds]?\b', r'\bcorrect(?:ed|s|ing)?\b'],
    "syntax_error": [r'\bsyntax\b', r'\btypo\b', r'\bspelling\b',
                     r'\bmissing\s+(semicolon|bracket|paren|comma|import)', r'\bindentation\b'],
    "logic_error": [r'\bwrong\s+(output|result|value|behavior)', r'\bincorrect\b',
                    r'\boff-by-one\b', r'\bedge\s*case\b', r'\brace\s*condition\b', r'\bdeadlock\b'],
    "dependency_error": [r'\bdependency\b', r'\bupgrade\b', r'\bdowngrade\b',
                         r'\bversion\s*(bump|update|conflict)', r'\bcompat(?:ibility)?\b'],
    "config_error": [r'\bconfig(?:uration)?\b.*(?:fix|update|change)',
                     r'\benv(?:ironment)?\b.*(?:fix|update)', r'\bsetting\b'],
    "security_fix": [r'\bsecurity\b', r'\bvulnerability\b', r'\bcve\b',
                     r'\bxss\b', r'\bsql\s*injection\b', r'\bcsrf\b'],
}
_COMPILED_PATTERNS = {}
for _cat, _pats in ERROR_PATTERNS.items():
    _COMPILED_PATTERNS[_cat] = [re.compile(p, re.IGNORECASE) for p in _pats]


def analyze_error_patterns(commits: list[dict], files: dict[str, str] = None) -> dict[str, Any]:
    """Analyze error patterns across commit history."""
    if not commits:
        return {"error_frequency": 0.0, "error_types": {}, "recovery_rate": 0.0,
                "learning_curve": "unknown", "code_error_handling": {},
                "score": 50.0, "evidence": ["No commit history available"]}
    classified = classify_commit_messages(commits)
    total_commits = len(commits)
    error_commits = sum(len(v) for v in classified.values())
    error_frequency = error_commits / max(total_commits, 1)
    error_types = {k: len(v) for k, v in classified.items() if v}
    recovery_rate = detect_recovery_patterns(commits, classified)
    learning_curve = compute_learning_curve(commits, classified)
    code_handling = {}
    if files:
        code_handling = analyze_code_error_handling(files)
    score = _compute_error_score(error_frequency, recovery_rate, learning_curve, code_handling)
    evidence = [f"Error frequency: {error_frequency:.1%} of commits are fixes",
                f"Recovery rate: {recovery_rate:.1%}",
                f"Learning curve: {learning_curve.get('trend', 'unknown')}"]
    if error_types:
        top_type = max(error_types.items(), key=lambda x: x[1])
        evidence.append(f"Most common error type: {top_type[0]} ({top_type[1]} commits)")
    return {"error_frequency": round(error_frequency, 4), "error_types": error_types,
            "recovery_rate": round(recovery_rate, 4), "learning_curve": learning_curve,
            "code_error_handling": code_handling, "score": round(score, 1), "evidence": evidence}


def classify_commit_messages(commits: list[dict]) -> dict[str, list[dict]]:
    """Classify commits by error type."""
    classified = defaultdict(list)
    for commit in commits:
        message = commit.get("commit", {}).get("message", "")
        if not message:
            continue
        for category, patterns in _COMPILED_PATTERNS.items():
            if any(p.search(message) for p in patterns):
                classified[category].append({"sha": commit.get("sha", "")[:8],
                    "message": message[:100],
                    "date": commit.get("commit", {}).get("author", {}).get("date", "")})
                break
    return dict(classified)


def classify_error_types(commit_messages: list[str]) -> dict[str, int]:
    """Classify a list of commit messages by error type."""
    counts = defaultdict(int)
    for message in commit_messages:
        for category, patterns in _COMPILED_PATTERNS.items():
            if any(p.search(message) for p in patterns):
                counts[category] += 1
                break
    return dict(counts)


def detect_recovery_patterns(commits: list[dict], classified: dict[str, list[dict]]) -> float:
    """Detect fix-after-error patterns."""
    if not commits or not classified:
        return 0.0
    fix_shas = set()
    for category in ["bug_fix", "security_fix", "syntax_error", "logic_error"]:
        for item in classified.get(category, []):
            fix_shas.add(item.get("sha", ""))
    if not fix_shas:
        return 1.0
    fix_ratio = len(fix_shas) / len(commits)
    if fix_ratio < 0.05: return 0.9
    elif fix_ratio < 0.15: return 1.0
    elif fix_ratio < 0.30: return 0.7
    elif fix_ratio < 0.50: return 0.5
    else: return 0.3


def compute_learning_curve(commits: list[dict], classified: dict[str, list[dict]]) -> dict[str, Any]:
    """Analyze error density over time."""
    if len(commits) < 10:
        return {"trend": "insufficient_data", "improvement": 0.0}
    midpoint = len(commits) // 2
    recent_half = commits[:midpoint]
    older_half = commits[midpoint:]
    all_fix_dates = set()
    for category in classified.values():
        for item in category:
            all_fix_dates.add(item.get("sha", ""))
    recent_shas = {c.get("sha", "")[:8] for c in recent_half}
    older_shas = {c.get("sha", "")[:8] for c in older_half}
    recent_errors = len(all_fix_dates & recent_shas)
    older_errors = len(all_fix_dates & older_shas)
    recent_rate = recent_errors / max(len(recent_half), 1)
    older_rate = older_errors / max(len(older_half), 1)
    if older_rate == 0 and recent_rate == 0:
        trend, improvement = "stable_clean", 1.0
    elif older_rate > 0 and recent_rate < older_rate * 0.7:
        trend, improvement = "improving", (older_rate - recent_rate) / older_rate
    elif recent_rate > older_rate * 1.3:
        trend, improvement = "declining", -((recent_rate - older_rate) / max(older_rate, 0.01))
    else:
        trend, improvement = "stable", 0.0
    return {"trend": trend, "improvement": round(improvement, 3),
            "recent_error_rate": round(recent_rate, 4), "older_error_rate": round(older_rate, 4)}


def analyze_code_error_handling(files: dict[str, str]) -> dict[str, Any]:
    """Analyze error handling patterns in source code."""
    stats = {"try_catch_blocks": 0, "bare_excepts": 0, "specific_exceptions": 0,
             "error_logging": 0, "custom_exceptions": 0, "assertion_count": 0}
    for filepath, content in files.items():
        ext = filepath.rsplit(".", 1)[-1].lower() if "." in filepath else ""
        if ext == "py":
            stats["try_catch_blocks"] += len(re.findall(r'\btry\s*:', content))
            stats["bare_excepts"] += len(re.findall(r'\bexcept\s*:', content))
            stats["specific_exceptions"] += len(re.findall(r'\bexcept\s+\w+', content))
            stats["error_logging"] += len(re.findall(r'logger?\.(error|warning|exception)', content))
            stats["custom_exceptions"] += len(re.findall(r'class\s+\w+(?:Error|Exception)', content))
            stats["assertion_count"] += len(re.findall(r'\bassert\b', content))
        elif ext in ("js", "jsx", "ts", "tsx"):
            stats["try_catch_blocks"] += len(re.findall(r'\btry\s*\{', content))
            stats["specific_exceptions"] += len(re.findall(r'\bcatch\s*\(\w+', content))
            stats["error_logging"] += len(re.findall(r'console\.(error|warn)', content))
            stats["custom_exceptions"] += len(re.findall(r'class\s+\w+Error\s+extends', content))
        elif ext == "java":
            stats["try_catch_blocks"] += len(re.findall(r'\btry\s*\{', content))
            stats["specific_exceptions"] += len(re.findall(r'\bcatch\s*\(\w+Exception', content))
    total_handlers = stats["try_catch_blocks"]
    if total_handlers == 0:
        handling_score = 30
    else:
        bare_ratio = stats["bare_excepts"] / total_handlers
        specific_ratio = stats["specific_exceptions"] / total_handlers
        handling_score = ((1 - bare_ratio) * 40 + specific_ratio * 30 +
                         min(stats["error_logging"] * 2, 20) + min(stats["custom_exceptions"] * 5, 10))
    stats["quality_score"] = round(handling_score, 1)
    return stats


def _compute_error_score(error_frequency: float, recovery_rate: float,
                          learning_curve: dict, code_handling: dict) -> float:
    """Compute overall error analysis score (0-100)."""
    if error_frequency < 0.05: freq_score = 90
    elif error_frequency < 0.15: freq_score = 80
    elif error_frequency < 0.30: freq_score = 60
    else: freq_score = 40
    recovery_score = recovery_rate * 100
    trend = learning_curve.get("trend", "unknown")
    if trend == "improving": curve_score = 90
    elif trend == "stable_clean": curve_score = 85
    elif trend == "stable": curve_score = 70
    elif trend == "declining": curve_score = 40
    else: curve_score = 60
    handling_score = code_handling.get("quality_score", 50)
    score = freq_score * 0.25 + recovery_score * 0.25 + curve_score * 0.30 + handling_score * 0.20
    return max(0, min(100, score))


# ═══════════════════════════════════════════════════════════════════════
# COPY DETECTOR (was copy_detector.py)
# ═══════════════════════════════════════════════════════════════════════
"""
Detects copied/duplicated code using rolling hash and cross-file similarity.
"""
logger_copy = logging.getLogger("repo_intelligence.copy_detector")

BOILERPLATE_PATTERNS = [
    r'^\s*import\s+', r'^\s*from\s+\w+\s+import\s+', r'^\s*require\(',
    r'^\s*#include\s+', r'^\s*using\s+', r'^\s*package\s+',
    r'^\s*#\s*', r'^\s*//\s*', r'^\s*/\*', r'^\s*\*',
    r'^\s*$', r'^\s*\}\s*$', r'^\s*\)\s*$', r'^\s*\]\s*$',
    r'^\s*pass\s*$', r'^\s*return\s*$', r'^\s*break\s*$',
    r'^\s*continue\s*$', r'^\s*else\s*:\s*$',
    r'^\s*if\s+__name__', r'^\s*def\s+__init__', r'^\s*super\(\)',
]
_BOILERPLATE_RE = [re.compile(p) for p in BOILERPLATE_PATTERNS]


def detect_copied_code(files: dict[str, str], block_size: int = 5,
                        similarity_threshold: float = 0.8) -> dict[str, Any]:
    """Detect copied/duplicated code across files."""
    if not files:
        return {"suspicious_files": [], "duplicate_blocks": 0, "copy_score": 0.0,
                "originality_score": 100.0, "evidence": ["No files to analyze"]}
    code_files = {k: v for k, v in files.items() if _is_code_file(k) and len(v.strip()) > 100}
    if not code_files:
        return {"suspicious_files": [], "duplicate_blocks": 0, "copy_score": 0.0,
                "originality_score": 100.0, "evidence": ["No code files to analyze"]}
    hash_results = rolling_hash_similarity(code_files, block_size)
    structural_results = structural_similarity(code_files)
    suspicious_files = set()
    for result in hash_results:
        for f in result.get("files", []):
            suspicious_files.add(f)
    total_blocks = sum(max(0, len(content.split("\n")) - block_size + 1) for content in code_files.values())
    duplicate_blocks = len(hash_results)
    copy_ratio = duplicate_blocks / max(total_blocks, 1)
    copy_score = min(100, copy_ratio * 500)
    originality_score = max(0, 100 - copy_score)
    evidence = [f"Duplicate code blocks found: {duplicate_blocks}",
                f"Files with duplicates: {len(suspicious_files)}",
                f"Copy ratio: {copy_ratio:.1%}"]
    if structural_results:
        evidence.append(f"Structurally similar file pairs: {len(structural_results)}")
    return {"suspicious_files": sorted(suspicious_files)[:20], "duplicate_blocks": duplicate_blocks,
            "duplicate_details": hash_results[:20], "structural_similarities": structural_results[:10],
            "copy_score": round(copy_score, 1), "originality_score": round(originality_score, 1),
            "evidence": evidence}


def rolling_hash_similarity(files: dict[str, str], block_size: int = 5) -> list[dict]:
    """Rabin-Karp rolling hash on code blocks across files."""
    block_locations = defaultdict(list)
    for filepath, content in files.items():
        lines = content.split("\n")
        meaningful_lines = []
        for i, line in enumerate(lines):
            if not _is_boilerplate(line) and line.strip():
                meaningful_lines.append((i + 1, _normalize_line(line)))
        for i in range(len(meaningful_lines) - block_size + 1):
            block_lines = [ml[1] for ml in meaningful_lines[i:i + block_size]]
            block_text = "\n".join(block_lines)
            if len(block_text) < 50:
                continue
            block_hash = hashlib.md5(block_text.encode()).hexdigest()
            start_line = meaningful_lines[i][0]
            block_locations[block_hash].append({"file": filepath, "start_line": start_line,
                                                 "preview": block_text[:100]})
    duplicates = []
    for block_hash, locations in block_locations.items():
        unique_files = set(loc["file"] for loc in locations)
        if len(unique_files) >= 2:
            duplicates.append({"hash": block_hash[:12], "files": sorted(unique_files),
                               "occurrences": len(locations), "preview": locations[0]["preview"]})
    return sorted(duplicates, key=lambda x: x["occurrences"], reverse=True)


def structural_similarity(files: dict[str, str]) -> list[dict]:
    """Detect structurally similar files."""
    file_signatures = {}
    for filepath, content in files.items():
        file_signatures[filepath] = _compute_file_signature(content)
    similar_pairs = []
    file_list = list(file_signatures.keys())
    for i in range(len(file_list)):
        for j in range(i + 1, min(len(file_list), i + 50)):
            sig_a = file_signatures[file_list[i]]
            sig_b = file_signatures[file_list[j]]
            sim = _signature_similarity(sig_a, sig_b)
            if sim > 0.85:
                similar_pairs.append({"file_a": file_list[i], "file_b": file_list[j],
                                      "similarity": round(sim, 3)})
    return sorted(similar_pairs, key=lambda x: x["similarity"], reverse=True)


def _is_code_file(filepath: str) -> bool:
    """Check if file is a code file."""
    code_exts = {".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".go", ".rs",
                 ".cpp", ".c", ".h", ".rb", ".php", ".kt", ".scala", ".cs", ".swift"}
    ext = "." + filepath.rsplit(".", 1)[-1].lower() if "." in filepath else ""
    return ext in code_exts


def _is_boilerplate(line: str) -> bool:
    """Check if a line is boilerplate."""
    return any(p.match(line) for p in _BOILERPLATE_RE)


def _normalize_line(line: str) -> str:
    """Normalize a line for comparison."""
    return re.sub(r'\s+', ' ', line.strip()).lower()


def _compute_file_signature(content: str) -> dict:
    """Compute a structural signature for a file."""
    lines = content.split("\n")
    return {
        "line_count": len(lines),
        "import_count": len([l for l in lines if re.match(r'^\s*(import|from|require|#include|using)', l)]),
        "function_count": len(re.findall(r'\b(def |function |const \w+ = |fn |func )', content)),
        "class_count": len(re.findall(r'\bclass\s+\w+', content)),
        "indent_pattern": _indent_pattern(lines),
    }


def _indent_pattern(lines: list[str]) -> str:
    """Create a compact indent pattern representation."""
    pattern = []
    for line in lines[:100]:
        if line.strip():
            indent = len(line) - len(line.lstrip())
            level = indent // 4
            pattern.append(str(min(level, 5)))
    return "".join(pattern[:100])


def _signature_similarity(sig_a: dict, sig_b: dict) -> float:
    """Compare two file signatures."""
    if not sig_a or not sig_b:
        return 0.0
    features = ["line_count", "import_count", "function_count", "class_count"]
    diffs = []
    for f in features:
        a_val = sig_a.get(f, 0)
        b_val = sig_b.get(f, 0)
        max_val = max(a_val, b_val, 1)
        diffs.append(1 - abs(a_val - b_val) / max_val)
    pat_a = sig_a.get("indent_pattern", "")
    pat_b = sig_b.get("indent_pattern", "")
    if pat_a and pat_b:
        common = sum(1 for a, b in zip(pat_a, pat_b) if a == b)
        max_len = max(len(pat_a), len(pat_b), 1)
        diffs.append(common / max_len)
    else:
        diffs.append(0.5)
    return sum(diffs) / len(diffs) if diffs else 0.0


# ═══════════════════════════════════════════════════════════════════════
# CONTRIBUTION ANALYZER (was contribution_analyzer.py)
# ═══════════════════════════════════════════════════════════════════════
"""
Contribution graph analysis using networkx.
"""
logger_contribution = logging.getLogger("repo_intelligence.contribution")


def analyze_contributions(commits: list[dict], files: dict[str, str],
                           contributors: list[dict], username: str = "") -> dict[str, Any]:
    """Build contribution graph and calculate impact metrics."""
    author_files = _build_author_file_map(commits)
    bus_factor = calculate_bus_factor(author_files, files)
    collab = individual_vs_collaborative(commits, username)
    dep = analyze_dependencies(files)
    graph_stats = {}
    if NETWORKX_AVAILABLE:
        graph_stats = _build_graph_stats(author_files)
    evidence = [f"Bus factor: {bus_factor}",
                f"Individual work ratio: {collab.get('individual_ratio', 0):.1%}",
                f"Import dependency depth: {dep.get('max_depth', 0)}"]
    if graph_stats:
        evidence.append(f"Contribution graph: {graph_stats.get('nodes', 0)} nodes, "
                       f"{graph_stats.get('edges', 0)} edges")
    return {"bus_factor": bus_factor, "individual_impact": collab,
            "collaborative_score": round(collab.get("collaborative_ratio", 0) * 100, 1),
            "dependency_analysis": dep, "contribution_graph_stats": graph_stats,
            "evidence": evidence}


def _build_author_file_map(commits: list[dict]) -> dict[str, set]:
    """Build mapping of author -> set of files touched."""
    author_files = defaultdict(set)
    for commit in commits:
        author = (commit.get("author") or {}).get("login", "")
        if not author:
            author = commit.get("commit", {}).get("author", {}).get("name", "unknown")
        sha = commit.get("sha", "")
        msg = commit.get("commit", {}).get("message", "")
        file_mentions = re.findall(r'[\w/]+\.\w{1,5}', msg)
        for f in file_mentions:
            author_files[author].add(f)
        author_files[author].add(f"commit:{sha[:8]}")
    return dict(author_files)


def calculate_bus_factor(author_files: dict[str, set], files: dict[str, str]) -> int:
    """Calculate bus factor: minimum authors covering 80% of the codebase."""
    if not author_files:
        return 1
    sorted_authors = sorted(author_files.items(), key=lambda x: len(x[1]), reverse=True)
    total_files = max(len(files), sum(len(v) for v in author_files.values()))
    threshold = total_files * 0.8
    cumulative = 0
    bus_factor = 0
    for author, file_set in sorted_authors:
        cumulative += len(file_set)
        bus_factor += 1
        if cumulative >= threshold:
            break
    return max(1, bus_factor)


def individual_vs_collaborative(commits: list[dict], username: str) -> dict[str, Any]:
    """Ratio of solo vs co-authored/reviewed work."""
    if not commits:
        return {"individual_ratio": 1.0, "collaborative_ratio": 0.0,
                "solo_commits": 0, "collab_commits": 0}
    user_lower = username.lower()
    solo_commits = 0
    collab_commits = 0
    total_user_commits = 0
    for commit in commits:
        author_login = (commit.get("author") or {}).get("login", "").lower()
        author_name = commit.get("commit", {}).get("author", {}).get("name", "").lower()
        if author_login == user_lower or author_name == user_lower:
            total_user_commits += 1
            msg = commit.get("commit", {}).get("message", "")
            is_collab = ("co-authored-by" in msg.lower() or "merge pull request" in msg.lower() or
                         "merge branch" in msg.lower() or "reviewed-by" in msg.lower())
            if is_collab:
                collab_commits += 1
            else:
                solo_commits += 1
    total = max(total_user_commits, 1)
    return {"individual_ratio": round(solo_commits / total, 3),
            "collaborative_ratio": round(collab_commits / total, 3),
            "solo_commits": solo_commits, "collab_commits": collab_commits,
            "total_user_commits": total_user_commits}


def analyze_dependencies(files: dict[str, str]) -> dict[str, Any]:
    """Analyze import/dependency graph between project files."""
    imports = defaultdict(set)
    project_modules = set()
    for filepath in files:
        name = filepath.rsplit("/", 1)[-1] if "/" in filepath else filepath
        module = name.rsplit(".", 1)[0] if "." in name else name
        project_modules.add(module.lower())
    for filepath, content in files.items():
        ext = filepath.rsplit(".", 1)[-1].lower() if "." in filepath else ""
        name = filepath.rsplit("/", 1)[-1] if "/" in filepath else filepath
        module = name.rsplit(".", 1)[0].lower() if "." in name else name.lower()
        if ext == "py":
            for match in re.finditer(r'(?:from|import)\s+([\w.]+)', content):
                imported = match.group(1).split(".")[0].lower()
                if imported in project_modules and imported != module:
                    imports[module].add(imported)
        elif ext in ("js", "jsx", "ts", "tsx"):
            for match in re.finditer(r'(?:import|require)\s*\(?\s*["\']\.?\.?/?([\w/-]+)', content):
                imported = match.group(1).split("/")[-1].lower()
                if imported in project_modules and imported != module:
                    imports[module].add(imported)
    max_depth = 0
    if NETWORKX_AVAILABLE and imports:
        try:
            G = nx.DiGraph()
            for mod, deps in imports.items():
                for dep in deps:
                    G.add_edge(mod, dep)
            if G.nodes():
                try:
                    max_depth = nx.dag_longest_path_length(G)
                except nx.NetworkXUnfeasible:
                    max_depth = len(G.nodes())
        except Exception:
            max_depth = max(len(v) for v in imports.values()) if imports else 0
    elif imports:
        max_depth = max(len(v) for v in imports.values())
    return {"total_modules": len(project_modules), "modules_with_imports": len(imports),
            "total_internal_imports": sum(len(v) for v in imports.values()),
            "max_depth": max_depth,
            "import_graph": {k: sorted(v) for k, v in list(imports.items())[:20]}}


def _build_graph_stats(author_files: dict[str, set]) -> dict[str, Any]:
    """Build and analyze contribution graph using networkx."""
    if not NETWORKX_AVAILABLE or not author_files:
        return {}
    try:
        G = nx.Graph()
        for author, file_set in author_files.items():
            G.add_node(author, type="author")
            for f in file_set:
                if not f.startswith("commit:"):
                    G.add_node(f, type="file")
                    G.add_edge(author, f)
        if not G.edges():
            return {"nodes": len(G.nodes()), "edges": 0}
        stats = {"nodes": len(G.nodes()), "edges": len(G.edges()),
                 "density": round(nx.density(G), 4),
                 "components": nx.number_connected_components(G)}
        author_nodes = [n for n, d in G.nodes(data=True) if d.get("type") == "author"]
        if author_nodes:
            degree_centrality = nx.degree_centrality(G)
            top_authors = sorted([(a, degree_centrality.get(a, 0)) for a in author_nodes],
                                 key=lambda x: -x[1])
            stats["top_contributors"] = [{"author": a, "centrality": round(c, 3)}
                                          for a, c in top_authors[:5]]
        return stats
    except Exception as e:
        logger_contribution.debug(f"Graph analysis failed: {e}")
        return {}


# ═══════════════════════════════════════════════════════════════════════
# FORK HANDLER (was fork_handler.py)
# ═══════════════════════════════════════════════════════════════════════
"""
Handles special GitHub cases: forks, monorepos, multi-language repos,
and README-code mismatches.
"""
logger_fork = logging.getLogger("repo_intelligence.fork_handler")

SUBTREE_PATTERNS = [
    r"^services/", r"^packages/", r"^apps/", r"^modules/",
    r"^components/", r"^libs/", r"^projects/", r"^src/services/",
    r"^src/apps/", r"^plugins/",
]


def handle_special_cases(meta: dict, files: dict[str, str], tree: list[dict],
                          commits: list[dict], username: str = "",
                          jd_text: str = "") -> dict[str, Any]:
    """Detect and handle forks, monorepos, multi-language, README-only repos."""
    result = {"case_type": "standard", "is_fork": False, "unique_contribution_ratio": 1.0,
              "subtrees": [], "dominant_language": None, "readme_code_mismatch": False,
              "adjustments": {}, "evidence": []}
    fork_result = analyze_fork(meta, commits, username)
    result["is_fork"] = fork_result["is_fork"]
    if fork_result["is_fork"]:
        result["case_type"] = "fork"
        result["unique_contribution_ratio"] = fork_result["unique_ratio"]
        result["adjustments"]["authorship_multiplier"] = fork_result["unique_ratio"]
        result["evidence"].extend(fork_result["evidence"])
    mono_result = analyze_monorepo(tree, files)
    if mono_result["is_monorepo"]:
        result["case_type"] = "monorepo" if not result["is_fork"] else "forked_monorepo"
        result["subtrees"] = mono_result["subtrees"]
        result["evidence"].extend(mono_result["evidence"])
    lang_result = analyze_multi_language(files, jd_text)
    result["dominant_language"] = lang_result["dominant_language"]
    if lang_result["is_multi_language"]:
        if result["case_type"] == "standard":
            result["case_type"] = "multi_language"
        result["adjustments"]["language_match_bonus"] = lang_result.get("jd_match_ratio", 0)
        result["evidence"].extend(lang_result["evidence"])
    mismatch = check_readme_code_mismatch(files, jd_text)
    result["readme_code_mismatch"] = mismatch["has_mismatch"]
    if mismatch["has_mismatch"]:
        result["adjustments"]["readme_penalty"] = 0.7
        result["evidence"].extend(mismatch["evidence"])
    return result


def analyze_fork(meta: dict, commits: list[dict], username: str) -> dict[str, Any]:
    """Analyze forked repos - isolate unique contributions."""
    is_fork = meta.get("fork", False)
    parent = meta.get("parent", {})
    if not is_fork:
        return {"is_fork": False, "unique_ratio": 1.0, "evidence": []}
    user_lower = username.lower()
    total_commits = len(commits)
    user_commits = 0
    for commit in commits:
        author_login = (commit.get("author") or {}).get("login", "").lower()
        author_name = commit.get("commit", {}).get("author", {}).get("name", "").lower()
        if author_login == user_lower or author_name == user_lower:
            user_commits += 1
    unique_ratio = user_commits / max(total_commits, 1)
    evidence = [f"Forked from: {parent.get('full_name', 'unknown')}",
                f"User's commits: {user_commits}/{total_commits} ({unique_ratio:.0%})"]
    return {"is_fork": True, "parent_repo": parent.get("full_name", ""),
            "unique_ratio": round(unique_ratio, 3), "user_commits": user_commits,
            "total_commits": total_commits, "evidence": evidence}


def analyze_monorepo(tree: list[dict], files: dict[str, str]) -> dict[str, Any]:
    """Detect and analyze monorepo subtrees."""
    all_paths = [item.get("path", "") for item in tree]
    subtrees = []
    detected_roots = set()
    for pattern in SUBTREE_PATTERNS:
        for path in all_paths:
            match = re.match(pattern, path)
            if match:
                parts = path.split("/")
                if len(parts) >= 2:
                    root = f"{parts[0]}/{parts[1]}"
                    if root not in detected_roots:
                        detected_roots.add(root)
                        subtree_files = [p for p in all_paths if p.startswith(root)]
                        subtrees.append({"path": root, "file_count": len(subtree_files)})
    is_monorepo = len(subtrees) >= 2
    evidence = []
    if is_monorepo:
        evidence.append(f"Monorepo detected with {len(subtrees)} subtrees")
        for st in subtrees[:5]:
            evidence.append(f"  Subtree: {st['path']} ({st['file_count']} files)")
    return {"is_monorepo": is_monorepo, "subtrees": subtrees[:20], "evidence": evidence}


def get_jd_matching_subtrees(subtrees: list[dict], files: dict[str, str],
                              jd_text: str) -> list[dict]:
    """Filter monorepo subtrees to only JD-matching ones."""
    if not subtrees or not jd_text:
        return subtrees
    try:
        embeddings = create_embeddings()
    except Exception:
        return subtrees
    jd_lower = jd_text.lower()
    matching = []
    for subtree in subtrees:
        subtree_path = subtree["path"]
        subtree_content = []
        for filepath, content in files.items():
            if filepath.startswith(subtree_path):
                subtree_content.append(content[:500])
        if subtree_content:
            combined = " ".join(subtree_content)[:2000]
            sim = embeddings.similarity(combined, jd_text)
            subtree["jd_similarity"] = round(sim, 3)
            if sim > 0.3:
                matching.append(subtree)
    return matching or subtrees


LANGUAGE_EXTENSIONS = {
    "python": [".py"], "javascript": [".js", ".jsx"], "typescript": [".ts", ".tsx"],
    "java": [".java"], "go": [".go"], "rust": [".rs"],
    "cpp": [".cpp", ".c", ".h", ".hpp"], "csharp": [".cs"],
    "ruby": [".rb"], "php": [".php"], "swift": [".swift"], "kotlin": [".kt"],
}


def analyze_multi_language(files: dict[str, str], jd_text: str = "") -> dict[str, Any]:
    """Analyze multi-language repos, find dominant language."""
    lang_lines = {}
    for filepath, content in files.items():
        ext = "." + filepath.rsplit(".", 1)[-1].lower() if "." in filepath else ""
        for lang, exts in LANGUAGE_EXTENSIONS.items():
            if ext in exts:
                lang_lines[lang] = lang_lines.get(lang, 0) + len(content.split("\n"))
                break
    if not lang_lines:
        return {"is_multi_language": False, "dominant_language": None,
                "languages": {}, "evidence": []}
    total_lines = sum(lang_lines.values())
    sorted_langs = sorted(lang_lines.items(), key=lambda x: -x[1])
    dominant = sorted_langs[0][0]
    dominant_pct = sorted_langs[0][1] / max(total_lines, 1)
    is_multi = len(sorted_langs) >= 2 and dominant_pct < 0.85
    jd_match_ratio = 0.0
    if jd_text:
        jd_lower = jd_text.lower()
        for lang, _ in sorted_langs:
            if lang in jd_lower:
                jd_match_ratio = lang_lines[lang] / max(total_lines, 1)
                break
    evidence = []
    if is_multi:
        lang_summary = ", ".join(f"{l}: {c} lines" for l, c in sorted_langs[:4])
        evidence.append(f"Multi-language repo: {lang_summary}")
    return {"is_multi_language": is_multi, "dominant_language": dominant,
            "dominant_percentage": round(dominant_pct, 3), "languages": dict(sorted_langs),
            "jd_match_ratio": round(jd_match_ratio, 3), "evidence": evidence}


def check_readme_code_mismatch(files: dict[str, str], jd_text: str = "") -> dict[str, Any]:
    """Flag repos where README is highly relevant but code is not."""
    if not jd_text:
        return {"has_mismatch": False, "evidence": []}
    readme_content = ""
    for path, content in files.items():
        if "readme" in path.lower():
            readme_content = content
            break
    if not readme_content:
        return {"has_mismatch": False, "evidence": ["No README found"]}
    try:
        embeddings = create_embeddings()
        readme_sim = embeddings.similarity(readme_content[:2000], jd_text)
        code_snippets = []
        for path, content in files.items():
            ext = path.rsplit(".", 1)[-1].lower() if "." in path else ""
            if ext in ("py", "js", "ts", "java", "go", "rs"):
                code_snippets.append(content[:500])
                if len(code_snippets) >= 10:
                    break
        if code_snippets:
            code_combined = " ".join(code_snippets)[:2000]
            code_sim = embeddings.similarity(code_combined, jd_text)
        else:
            code_sim = 0.0
        has_mismatch = readme_sim > 0.7 and code_sim < 0.3
        evidence = []
        if has_mismatch:
            evidence.append(f"README-code mismatch: README similarity={readme_sim:.2f}, "
                           f"code similarity={code_sim:.2f}")
        return {"has_mismatch": has_mismatch, "readme_similarity": round(readme_sim, 3),
                "code_similarity": round(code_sim, 3), "evidence": evidence}
    except Exception as e:
        logger_fork.debug(f"Mismatch check failed: {e}")
        return {"has_mismatch": False, "evidence": []}


# ═══════════════════════════════════════════════════════════════════════
# ML SCORER (was ml_scorer.py)
# ═══════════════════════════════════════════════════════════════════════
"""
ML-based scoring model for Repo->JD relevance prediction.

Supports:
  - XGBoost/LightGBM trained models (loaded from file)
  - Heuristic fallback (weighted linear combination)
  - Feature extraction from all analysis modules
"""
logger_ml = logging.getLogger("repo_intelligence.ml_scorer")

if XGBOOST_AVAILABLE:
    logger_ml.info("XGBoost available")
if LIGHTGBM_AVAILABLE and not XGBOOST_AVAILABLE:
    logger_ml.info("LightGBM available")

FEATURE_NAMES = [
    # Relevance features
    "readme_similarity", "code_similarity", "techstack_match_ratio",
    "domain_match", "intent_similarity",
    # Quality features
    "static_analysis_score", "cyclomatic_complexity", "comment_density",
    "variable_name_quality", "test_coverage_score",
    "security_issues_count", "bug_risk_count",
    # Scale features
    "stars_log", "forks_log", "contributors_count",
    "has_docker", "has_ci", "has_k8s",
    # Authorship features
    "authorship_score", "commit_percentage",
    # Activity features
    "recency_days", "commits_per_week", "active_weeks",
    # Error features
    "error_frequency", "recovery_rate", "learning_curve_improvement",
    # Copy detection
    "originality_score",
]


class MLScorer:
    """ML-based scoring model with heuristic fallback."""

    def __init__(self, model_path: Optional[str] = None):
        self.model = None
        self.model_type = None  # "xgboost", "lightgbm", or "heuristic"
        if model_path:
            self._load_model(model_path)
        if self.model is None:
            self.model_type = "heuristic"
            logger_ml.info("Using heuristic scoring (no trained model)")

    def _load_model(self, model_path: str):
        """Load a trained model from file."""
        path = Path(model_path)
        if not path.exists():
            logger_ml.warning(f"Model file not found: {model_path}")
            return
        try:
            if path.suffix == ".pkl":
                with open(path, "rb") as f:
                    self.model = pickle.load(f)
                self.model_type = "pickle"
            elif XGBOOST_AVAILABLE and path.suffix in (".json", ".xgb"):
                self.model = xgb.Booster()
                self.model.load_model(str(path))
                self.model_type = "xgboost"
            elif LIGHTGBM_AVAILABLE and path.suffix == ".lgb":
                self.model = lgb.Booster(model_file=str(path))
                self.model_type = "lightgbm"
            else:
                logger_ml.warning(f"Unknown model format: {path.suffix}")
                return
            logger_ml.info(f"Loaded {self.model_type} model from {model_path}")
        except Exception as e:
            logger_ml.warning(f"Failed to load model: {e}")
            self.model = None

    def extract_features(self, analysis_data: dict) -> dict[str, float]:
        """Extract feature vector from all analysis dimensions."""
        features = {}
        rel = analysis_data.get("relevance", {})
        features["readme_similarity"] = rel.get("readme_similarity", 0.0)
        features["code_similarity"] = rel.get("code_similarity", 0.0)
        features["techstack_match_ratio"] = rel.get("techstack_match_ratio", 0.0)
        features["domain_match"] = 1.0 if rel.get("domain_match", False) else 0.0
        features["intent_similarity"] = rel.get("intent_similarity", 0.0)
        quality = analysis_data.get("quality", {})
        features["static_analysis_score"] = quality.get("static_score", 50.0)
        features["cyclomatic_complexity"] = quality.get("avg_complexity", 10.0)
        features["comment_density"] = quality.get("comment_density", 0.05)
        features["variable_name_quality"] = quality.get("variable_name_score", 50.0)
        features["test_coverage_score"] = quality.get("test_score", 0.0)
        features["security_issues_count"] = quality.get("security_issues", 0)
        features["bug_risk_count"] = quality.get("bug_risks", 0)
        scale = analysis_data.get("scale", {})
        features["stars_log"] = math.log(scale.get("stars", 0) + 1)
        features["forks_log"] = math.log(scale.get("forks", 0) + 1)
        features["contributors_count"] = scale.get("contributors", 1)
        features["has_docker"] = 1.0 if scale.get("has_docker", False) else 0.0
        features["has_ci"] = 1.0 if scale.get("has_ci", False) else 0.0
        features["has_k8s"] = 1.0 if scale.get("has_k8s", False) else 0.0
        auth = analysis_data.get("authorship", {})
        features["authorship_score"] = auth.get("authorship_score", 0.5)
        features["commit_percentage"] = auth.get("commit_percentage", 0.0)
        activity = analysis_data.get("activity", {})
        features["recency_days"] = activity.get("recency_days", 365)
        features["commits_per_week"] = activity.get("commits_per_week", 0)
        features["active_weeks"] = activity.get("active_weeks", 0)
        errors = analysis_data.get("errors", {})
        features["error_frequency"] = errors.get("error_frequency", 0.0)
        features["recovery_rate"] = errors.get("recovery_rate", 0.5)
        features["learning_curve_improvement"] = errors.get("improvement", 0.0)
        copy = analysis_data.get("copy_detection", {})
        features["originality_score"] = copy.get("originality_score", 100.0)
        return features

    def predict(self, features: dict[str, float]) -> ScoreResult:
        """Predict Repo->JD relevance score."""
        if self.model_type == "heuristic" or self.model is None:
            return self.predict_heuristic(features)
        try:
            feature_array = np.array([features.get(f, 0.0) for f in FEATURE_NAMES]).reshape(1, -1)
            if self.model_type == "xgboost":
                dmatrix = xgb.DMatrix(feature_array, feature_names=FEATURE_NAMES)
                prediction = self.model.predict(dmatrix)[0]
            elif self.model_type == "lightgbm":
                prediction = self.model.predict(feature_array)[0]
            elif self.model_type == "pickle":
                prediction = self.model.predict(feature_array)[0]
            else:
                return self.predict_heuristic(features)
            score = normalize_score(float(prediction) * 100)
            return ScoreResult(score=score,
                evidence=[f"ML model ({self.model_type}) prediction: {prediction:.4f}"],
                breakdown={"model_type": self.model_type, "raw_prediction": float(prediction)})
        except Exception as e:
            logger_ml.warning(f"ML prediction failed: {e}, falling back to heuristic")
            return self.predict_heuristic(features)

    def predict_heuristic(self, features: dict[str, float]) -> ScoreResult:
        """Heuristic scoring with hand-tuned weights."""
        weights = {"readme_similarity": 8.0, "code_similarity": 10.0,
                    "techstack_match_ratio": 12.0, "domain_match": 8.0,
                    "intent_similarity": 7.0, "static_analysis_score": 0.08,
                    "variable_name_quality": 0.04, "test_coverage_score": 0.06,
                    "authorship_score": 10.0, "originality_score": 0.05}
        penalties = {"security_issues_count": -2.0, "bug_risk_count": -1.5,
                      "error_frequency": -15.0}
        bonuses = {"has_docker": 3.0, "has_ci": 3.0, "has_k8s": 2.0}
        recency_days = features.get("recency_days", 365)
        if recency_days < 30: recency_bonus = 5
        elif recency_days < 90: recency_bonus = 3
        elif recency_days < 180: recency_bonus = 1
        else: recency_bonus = 0
        raw_score = 0.0
        breakdown = {}
        for feat, weight in weights.items():
            val = features.get(feat, 0.0)
            contribution = val * weight
            raw_score += contribution
            breakdown[feat] = round(contribution, 2)
        for feat, weight in penalties.items():
            val = features.get(feat, 0.0)
            contribution = val * weight
            raw_score += contribution
            breakdown[feat] = round(contribution, 2)
        for feat, bonus in bonuses.items():
            val = features.get(feat, 0.0)
            contribution = val * bonus
            raw_score += contribution
            breakdown[feat] = round(contribution, 2)
        raw_score += recency_bonus
        breakdown["recency_bonus"] = recency_bonus
        recovery = features.get("recovery_rate", 0.5)
        improvement = features.get("learning_curve_improvement", 0.0)
        raw_score += recovery * 5 + max(0, improvement) * 3
        score = normalize_score(raw_score)
        sorted_contributions = sorted(breakdown.items(), key=lambda x: abs(x[1]), reverse=True)
        evidence = [f"Heuristic model ({len(weights)} features)"]
        for feat, contrib in sorted_contributions[:5]:
            sign = "+" if contrib >= 0 else ""
            evidence.append(f"  {feat}: {sign}{contrib:.1f}")
        return ScoreResult(score=score, evidence=evidence, breakdown=breakdown)

    def get_feature_importance(self) -> dict[str, float]:
        """Get feature importance from model or heuristic weights."""
        if self.model_type == "heuristic":
            return {"techstack_match_ratio": 0.15, "code_similarity": 0.12,
                    "readme_similarity": 0.10, "authorship_score": 0.10,
                    "domain_match": 0.08, "intent_similarity": 0.08,
                    "static_analysis_score": 0.07, "test_coverage_score": 0.06,
                    "originality_score": 0.05, "has_docker": 0.04, "has_ci": 0.04,
                    "variable_name_quality": 0.04, "recency_days": 0.03,
                    "security_issues_count": 0.02, "error_frequency": 0.02}
        try:
            if self.model_type == "xgboost":
                importance = self.model.get_score(importance_type="gain")
                total = sum(importance.values())
                return {k: v / total for k, v in importance.items()}
        except Exception:
            pass
        return {}


@lru_cache(maxsize=1)
def create_scorer(model_path: Optional[str] = None) -> MLScorer:
    """Create ML scorer instance (cached singleton)."""
    return MLScorer(model_path=model_path)


# ═══════════════════════════════════════════════════════════════════════
# SHAP EXPLAINER (was shap_explainer.py)
# ═══════════════════════════════════════════════════════════════════════
"""
SHAP-based score explainability and subgroup bias detection.

Features:
  - SHAP values for per-feature contribution
  - Human-readable explanation formatting
  - Subgroup bias checks (popularity vs skill signals)
  - Fallback: simple feature-ranking when SHAP unavailable
"""
logger_shap = logging.getLogger("repo_intelligence.shap_explainer")

if SHAP_AVAILABLE:
    logger_shap.info("SHAP available for explainability")
else:
    logger_shap.info("SHAP not installed - using simple feature ranking")

FEATURE_GROUPS = {
    "skill_signals": ["readme_similarity", "code_similarity", "techstack_match_ratio",
                      "domain_match", "intent_similarity"],
    "quality_signals": ["static_analysis_score", "cyclomatic_complexity", "comment_density",
                        "variable_name_quality", "test_coverage_score",
                        "security_issues_count", "bug_risk_count"],
    "popularity_signals": ["stars_log", "forks_log", "contributors_count"],
    "process_signals": ["has_docker", "has_ci", "has_k8s",
                        "authorship_score", "commit_percentage"],
    "activity_signals": ["recency_days", "commits_per_week", "active_weeks",
                         "error_frequency", "recovery_rate", "learning_curve_improvement"],
    "originality_signals": ["originality_score"],
}


def explain_score(scorer: Any, features: dict[str, float],
                   score: float) -> dict[str, Any]:
    """Generate SHAP-based or fallback explanation."""
    if (SHAP_AVAILABLE and hasattr(scorer, 'model') and scorer.model is not None
            and scorer.model_type != "heuristic"):
        shap_result = _compute_shap_values(scorer, features)
    else:
        shap_result = _compute_feature_contributions(scorer, features)
    explanation_text = format_explanation(shap_result.get("contributions", {}))
    bias_checks = check_subgroup_bias(features, shap_result.get("contributions", {}))
    return {"feature_contributions": shap_result.get("contributions", {}),
            "explanation_text": explanation_text, "bias_checks": bias_checks,
            "method": shap_result.get("method", "feature_ranking"),
            "base_value": shap_result.get("base_value", 50.0)}


def _compute_shap_values(scorer: Any, features: dict[str, float]) -> dict[str, Any]:
    """Compute SHAP values using the scorer's model."""
    try:
        feature_array = np.array([features.get(f, 0.0) for f in FEATURE_NAMES]).reshape(1, -1)
        if scorer.model_type == "xgboost":
            explainer = shap.TreeExplainer(scorer.model)
        else:
            def predict_fn(X):
                results = []
                for row in X:
                    feat_dict = dict(zip(FEATURE_NAMES, row))
                    result = scorer.predict_heuristic(feat_dict)
                    results.append(result.score / 100.0)
                return np.array(results)
            background = np.zeros((10, len(FEATURE_NAMES)))
            explainer = shap.KernelExplainer(predict_fn, background)
        shap_values = explainer.shap_values(feature_array)
        if isinstance(shap_values, list):
            shap_values = shap_values[0]
        contributions = {}
        for i, name in enumerate(FEATURE_NAMES):
            if i < len(shap_values[0]):
                contributions[name] = float(shap_values[0][i]) * 100
        base_value = float(explainer.expected_value) * 100 if hasattr(explainer, 'expected_value') else 50.0
        return {"contributions": contributions, "method": "shap", "base_value": base_value}
    except Exception as e:
        logger_shap.warning(f"SHAP computation failed: {e}, falling back to feature ranking")
        return _compute_feature_contributions(scorer, features)


def _compute_feature_contributions(scorer: Any, features: dict[str, float]) -> dict[str, Any]:
    """Simple feature contribution estimation (fallback)."""
    importance = scorer.get_feature_importance() if hasattr(scorer, 'get_feature_importance') else {}
    contributions = {}
    for feat, value in features.items():
        weight = importance.get(feat, 0.02)
        if feat in ("security_issues_count", "bug_risk_count", "error_frequency", "cyclomatic_complexity"):
            contribution = -value * weight * 50
        elif feat == "recency_days":
            contribution = max(0, (365 - value) / 365) * weight * 100
        else:
            contribution = value * weight * 100
        contributions[feat] = round(contribution, 2)
    return {"contributions": contributions, "method": "feature_ranking", "base_value": 50.0}


def format_explanation(contributions: dict[str, float]) -> str:
    """Format contributions as human-readable text."""
    if not contributions:
        return "No feature contributions available"
    friendly_names = {
        "readme_similarity": "README relevance", "code_similarity": "code semantic match",
        "techstack_match_ratio": "tech stack match", "domain_match": "domain alignment",
        "intent_similarity": "intent match", "static_analysis_score": "code cleanliness",
        "cyclomatic_complexity": "code complexity", "comment_density": "documentation",
        "variable_name_quality": "naming quality", "test_coverage_score": "test coverage",
        "security_issues_count": "security issues", "bug_risk_count": "bug risks",
        "stars_log": "community stars", "forks_log": "community forks",
        "contributors_count": "team size", "has_docker": "Docker setup",
        "has_ci": "CI pipeline", "has_k8s": "Kubernetes",
        "authorship_score": "authorship", "commit_percentage": "commit activity",
        "recency_days": "recency", "commits_per_week": "commit frequency",
        "active_weeks": "active weeks", "error_frequency": "error rate",
        "recovery_rate": "error recovery", "learning_curve_improvement": "learning curve",
        "originality_score": "code originality",
    }
    sorted_contribs = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)
    parts = []
    for feat, value in sorted_contribs[:8]:
        name = friendly_names.get(feat, feat)
        if abs(value) < 0.5:
            continue
        sign = "+" if value > 0 else ""
        parts.append(f"{name} {sign}{value:.0f}")
    return ", ".join(parts) if parts else "Balanced contributions across features"


def check_subgroup_bias(features: dict[str, float],
                         contributions: dict[str, float]) -> list[dict[str, Any]]:
    """Check if certain feature groups dominate unfairly."""
    warnings = []
    group_contributions = {}
    for group_name, group_features in FEATURE_GROUPS.items():
        group_total = sum(abs(contributions.get(f, 0)) for f in group_features)
        group_contributions[group_name] = group_total
    total_contribution = sum(group_contributions.values())
    if total_contribution == 0:
        return []
    for group_name, group_total in group_contributions.items():
        ratio = group_total / total_contribution
        if group_name == "popularity_signals" and ratio > 0.35:
            warnings.append({"type": "popularity_bias",
                "message": f"Popularity signals contribute {ratio:.0%} of score - "
                           f"stars/forks may be overweighting actual skill match",
                "severity": "warning", "ratio": round(ratio, 3)})
        if group_name == "skill_signals" and ratio < 0.15:
            warnings.append({"type": "skill_underweight",
                "message": f"Skill-based signals only contribute {ratio:.0%} - "
                           f"code/tech matching may be underrepresented",
                "severity": "warning", "ratio": round(ratio, 3)})
    pop = group_contributions.get("popularity_signals", 0)
    skill = group_contributions.get("skill_signals", 0)
    if pop > skill * 2 and pop > 5:
        warnings.append({"type": "popularity_over_skill",
            "message": "Popularity signals outweigh skill signals 2:1 - "
                       "consider that stars do not equal skill",
            "severity": "info"})
    return warnings
