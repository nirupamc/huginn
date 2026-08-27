"""Central application configuration via environment variables / .env file."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime-configurable settings for Huginn."""

    model_config = SettingsConfigDict(
        env_prefix="HUGINN_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------ app
    app_name: str = Field(default="huginn")
    environment: str = Field(default="development")

    # ------------------------------------------------------------ workspace
    workspace_path: Path = Field(default=Path("./demo_workspace"))

    # -------------------------------------------------------- model provider
    model_base_url: str = Field(default="http://localhost:8080/v1")
    model_api_key: str = Field(default="")
    model_name: str = Field(default="local-model")
    model_timeout_seconds: int = Field(default=60)

    # -------------------------------------------------------- runtime limits
    max_steps: int = Field(default=25)
    tool_timeout_seconds: int = Field(default=30)

    # ----------------------------------------------------------- persistence
    database_url: str = Field(
        default="sqlite:///./data/huginn.db",
        description=(
            "SQLAlchemy database URL.  Default is a local SQLite file. "
            "Set to 'sqlite:///:memory:' for in-process tests."
        ),
    )

    # ----------------------------------------------------------- memory (M3)
    memory_provider: str = Field(
        default="none",
        description="Memory provider backend: 'none' or 'munin'.",
    )
    munin_base_url: str = Field(
        default="http://localhost:8001",
        description="Base URL for the Munin HTTP API.",
    )
    munin_namespace: str = Field(
        default="huginn",
        description="Namespace passed to Munin for retrieval / event writes.",
    )
    munin_api_key: str = Field(
        default="",
        description="Optional bearer token for the Munin API.",
    )
    munin_timeout_seconds: int = Field(
        default=10,
        description="HTTP timeout for Munin memory requests.",
    )
    memory_retrieval_limit: int = Field(
        default=5,
        ge=1,
        description="Default maximum number of memory items to retrieve per Run.",
    )

    # ----------------------------------------------------------- approvals (M4)
    approvals_enabled: bool = Field(
        default=True,
        description="If False, all tools execute immediately (AllowAllApprovalPolicy).",
    )

    # ----------------------------------------------------------- MCP (M7)
    mcp_config_path: str = Field(
        default="config/mcp_servers.json",
        description=(
            "Path to the MCP server configuration JSON. "
            "Set to an empty string to disable MCP entirely."
        ),
    )

    # ----------------------------------------------------------- routing (M8)
    models_config_path: str = Field(
        default="config/models.json",
        description=(
            "Path to the multi-model configuration JSON. "
            "Set to an empty string to fall back to a single settings-derived provider."
        ),
    )
    routing_policy: str = Field(
        default="static",
        description=(
            "Default routing policy: 'static' (preserves M7), 'tag_based', or "
            "'benchmark_aware'.  Routing is deterministic and policy-driven."
        ),
    )


# Module-level singleton — imported by the rest of the application.
settings = Settings()
