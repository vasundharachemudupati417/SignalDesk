"""
config.py
─────────
Production configuration management using Pydantic.

Handles:
  • Environment variable loading
  • Configuration validation
  • Multi-environment support (dev, staging, prod)
  • Secrets management
  • Logging setup
"""

import os
import logging
from typing import Optional
from pathlib import Path

# Base directory for the app package (resolves relative paths correctly)
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

try:
    from pydantic import BaseSettings, Field, validator
except Exception:
    try:
        # Pydantic v2 moved BaseSettings into a separate optional package.
        from pydantic_settings import BaseSettings
        from pydantic import Field, field_validator as validator
    except Exception:
        class BaseSettings:
            """Tiny settings fallback used when pydantic settings is unavailable."""

            def __init__(self, **overrides):
                for name, value in self.__class__.__dict__.items():
                    if name.startswith("_") or callable(value) or isinstance(value, (classmethod, staticmethod)):
                        continue
                    setattr(self, name, overrides.get(name, value))

        def Field(default=None, env=None, default_factory=None, **kwargs):
            if default_factory is not None:
                return default_factory()
            return default

        def validator(*args, **kwargs):
            def decorator(fn):
                return fn
            return decorator

try:
    from dotenv import load_dotenv
    # Look for .env in project root (one level above app/)
    _env_file = PROJECT_ROOT / ".env"
    if _env_file.exists():
        load_dotenv(_env_file)
    else:
        load_dotenv()  # fallback to CWD search
except ImportError:
    pass  # dotenv optional


class AppConfig(BaseSettings):
    """Main application configuration with validation."""
    
    # ── Environment ────────────────────────────────────────────────────
    environment: str = Field(default="development", env="ENVIRONMENT")
    debug: bool = Field(default=False, env="DEBUG")
    
    # ── API Keys ───────────────────────────────────────────────────────
    github_token: Optional[str] = Field(default=None, env="GITHUB_TOKEN")
    gemini_api_key: Optional[str] = Field(default=None, env="GEMINI_API_KEY")
    
    # ── Model Selection ────────────────────────────────────────────────
    spacy_model: str = Field(default="en_core_web_sm", env="SPACY_MODEL")
    embedding_backend: str = Field(default="auto", env="EMBEDDING_BACKEND")
    
    # ── Analysis Options ───────────────────────────────────────────────
    enable_tree_sitter: bool = Field(default=True, env="ENABLE_TREE_SITTER")
    enable_semgrep: bool = Field(default=False, env="ENABLE_SEMGREP")  # Optional
    enable_shap: bool = Field(default=False, env="ENABLE_SHAP")
    
    # ── Performance ────────────────────────────────────────────────────
    max_workers: int = Field(default=10, env="MAX_WORKERS")
    cache_enabled: bool = Field(default=True, env="CACHE_ENABLED")
    cache_ttl: int = Field(default=3600, env="CACHE_TTL")
    
    # ── Timeouts ───────────────────────────────────────────────────────
    github_timeout: int = Field(default=30, env="GITHUB_TIMEOUT")
    semgrep_timeout: int = Field(default=120, env="SEMGREP_TIMEOUT")
    embedding_timeout: int = Field(default=10, env="EMBEDDING_TIMEOUT")
    
    # ── Rate Limits ────────────────────────────────────────────────────
    github_rate_limit: int = Field(default=5000, env="GITHUB_RATE_LIMIT")
    gemini_rate_limit: int = Field(default=100, env="GEMINI_RATE_LIMIT")
    
    # ── Scoring Weights (Single Repo Matching) ──────────────────────────
    weight_domain: float = Field(default=0.30, env="WEIGHT_DOMAIN")
    weight_stack: float = Field(default=0.35, env="WEIGHT_STACK")
    weight_maturity: float = Field(default=0.20, env="WEIGHT_MATURITY")
    weight_recency: float = Field(default=0.15, env="WEIGHT_RECENCY")

    # ── Repo-Level Scoring Weights ────────────────────────────────────
    weight_relevance: float = Field(default=0.50, env="WEIGHT_RELEVANCE")
    weight_quality: float = Field(default=0.35, env="WEIGHT_QUALITY")
    weight_scale: float = Field(default=0.15, env="WEIGHT_SCALE")

    # ── ATS Formula Weights ───────────────────────────────────────────
    ats_github_weight: float = Field(default=0.50, env="ATS_GITHUB_WEIGHT")
    ats_leetcode_weight: float = Field(default=0.30, env="ATS_LEETCODE_WEIGHT")
    ats_consistency_weight: float = Field(default=0.20, env="ATS_CONSISTENCY_WEIGHT")
    ats_resume_weight: float = Field(default=0.25, env="ATS_RESUME_WEIGHT")

    # ── Feature Flags for New Modules ─────────────────────────────────
    enable_codebert: bool = Field(default=True, env="ENABLE_CODEBERT")
    enable_static_analysis: bool = Field(default=True, env="ENABLE_STATIC_ANALYSIS")
    enable_leetcode: bool = Field(default=False, env="ENABLE_LEETCODE")
    enable_resume: bool = Field(default=False, env="ENABLE_RESUME")

    # ── Model Configuration ───────────────────────────────────────────
    codebert_model: str = Field(default="microsoft/codebert-base", env="CODEBERT_MODEL")
    ml_model_path: Optional[str] = Field(default=None, env="ML_MODEL_PATH")

    # ── Profile Analysis ──────────────────────────────────────────────
    max_repos_per_user: int = Field(default=50, env="MAX_REPOS_PER_USER")
    top_k_repos: int = Field(default=10, env="TOP_K_REPOS")

    # ── Tool Timeouts ─────────────────────────────────────────────────
    pylint_timeout: int = Field(default=60, env="PYLINT_TIMEOUT")
    eslint_timeout: int = Field(default=60, env="ESLINT_TIMEOUT")

    # ── File Processing ────────────────────────────────────────────────
    max_file_size: int = Field(default=1_000_000, env="MAX_FILE_SIZE")
    supported_languages: list = Field(
        default_factory=lambda: ["python", "javascript", "typescript", "java", "go", "rust"]
    )

    # ── Output ─────────────────────────────────────────────────────────
    output_dir: str = Field(default=str(BASE_DIR / "outputs"), env="OUTPUT_DIR")
    save_intermediate: bool = Field(default=False, env="SAVE_INTERMEDIATE")
    
    def get_weights(self) -> dict[str, float]:
        """Get normalized scoring weights for single-repo matching."""
        weights = {
            "domain": self.weight_domain,
            "stack": self.weight_stack,
            "maturity": self.weight_maturity,
            "recency": self.weight_recency,
        }
        total = sum(weights.values())
        if total > 0:
            weights = {k: v / total for k, v in weights.items()}
        return weights

    def get_repo_score_weights(self) -> dict[str, float]:
        """Get normalized repo-level scoring weights (relevance/quality/scale)."""
        weights = {
            "relevance": self.weight_relevance,
            "quality": self.weight_quality,
            "scale": self.weight_scale,
        }
        total = sum(weights.values())
        if total > 0:
            weights = {k: v / total for k, v in weights.items()}
        return weights

    def get_ats_weights(self) -> dict[str, float]:
        """Get ATS formula weights."""
        return {
            "github": self.ats_github_weight,
            "leetcode": self.ats_leetcode_weight,
            "consistency": self.ats_consistency_weight,
            "resume": self.ats_resume_weight,
        }
    
    class Config:
        env_file = str(PROJECT_ROOT / ".env")
        env_file_encoding = "utf-8"
        case_sensitive = False


class DevelopmentConfig(AppConfig):
    """Development environment configuration."""
    environment: str = "development"
    debug: bool = True
    save_intermediate: bool = True
    cache_enabled: bool = False


class ProductionConfig(AppConfig):
    """Production environment configuration."""
    environment: str = "production"
    debug: bool = False
    cache_enabled: bool = True
    enable_shap: bool = False
    max_workers: int = 20


def get_config() -> AppConfig:
    """Get configuration based on ENVIRONMENT variable."""
    env = os.getenv("ENVIRONMENT", "development").lower()
    
    config_map = {
        "development": DevelopmentConfig,
        "production": ProductionConfig,
    }
    
    config_class = config_map.get(env, AppConfig)
    return config_class()


# Singleton instance
config = get_config()


# ── Logging Setup ──────────────────────────────────────────────────────

def setup_logging(cfg: AppConfig = None) -> logging.Logger:
    """Configure logging based on environment."""
    if cfg is None:
        cfg = config
    
    log_level = logging.DEBUG if cfg.debug else logging.INFO
    
    # Basic configuration
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # Set third-party loggers to WARNING
    for logger_name in ["urllib3", "github", "semgrep", "httpx"]:
        logging.getLogger(logger_name).setLevel(logging.WARNING)
    
    logger = logging.getLogger("talent_signal")
    logger.info(f"Talent Signal Console - {cfg.environment} mode")
    
    return logger


# Initialize logger
logger = setup_logging(config)
