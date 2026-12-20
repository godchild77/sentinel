"""Service settings, read from environment variables (never hard-coded, never committed).

  DATABASE_URL            default sqlite:///data/sentinel.db  (local, zero setup)
                          PostgreSQL:  postgresql+psycopg://user:password@localhost:5432/sentinel
  SENTINEL_MODEL_PATH     default models/random_forest.joblib   (a ModelBundle)
  SENTINEL_PIPELINE_PATH  default data/processed/feature_pipeline.joblib
  SENTINEL_API_KEY        if set, every endpoint except /health needs header  X-API-Key: <value>
  SENTINEL_MAX_BATCH      default 1000, most flows accepted by one /score call
  SENTINEL_KNOWLEDGE_DIR  default data/knowledge (ATT&CK file and search indexes, Phase 5)
  SENTINEL_KNOWLEDGE_EMBEDDER  default hybrid (best on the gold queries, EXP-015); tfidf works
                               without the MiniLM model
  SENTINEL_LLM            default offline (free rule-based agent). Free LLMs: ollama (local),
                          groq (GROQ_API_KEY), openrouter (OPENROUTER_API_KEY). Paid: claude
                          (ANTHROPIC_API_KEY). Keys go in the environment, never in code.
  SENTINEL_LLM_MODEL      model name (claude default: claude-haiku-5-5; others: provider default)
  SENTINEL_AGENT_MAX_STEPS  default 8 model turns per investigation
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ServiceSettings:
    database_url: str = field(
        default_factory=lambda: os.environ.get("DATABASE_URL", "sqlite:///data/sentinel.db")
    )
    model_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("SENTINEL_MODEL_PATH", "models/random_forest.joblib")
        )
    )
    pipeline_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("SENTINEL_PIPELINE_PATH", "data/processed/feature_pipeline.joblib")
        )
    )
    api_key: str | None = field(default_factory=lambda: os.environ.get("SENTINEL_API_KEY") or None)
    max_batch: int = field(
        default_factory=lambda: int(os.environ.get("SENTINEL_MAX_BATCH", "1000"))
    )

    knowledge_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("SENTINEL_KNOWLEDGE_DIR", "data/knowledge"))
    )
    knowledge_embedder: str = field(
        default_factory=lambda: os.environ.get("SENTINEL_KNOWLEDGE_EMBEDDER", "hybrid")
    )

    llm: str = field(default_factory=lambda: os.environ.get("SENTINEL_LLM", "offline"))
    llm_model: str = field(
        default_factory=lambda: os.environ.get("SENTINEL_LLM_MODEL", "claude-haiku-5-5")
    )
    agent_max_steps: int = field(
        default_factory=lambda: int(os.environ.get("SENTINEL_AGENT_MAX_STEPS", "8"))
    )

    def safe_database_url(self) -> str:
        """The URL with any password hidden, for logs and /health."""
        from sqlalchemy.engine import make_url

        return make_url(self.database_url).render_as_string(hide_password=True)
