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


# Module-level singleton — imported by the rest of the application.
settings = Settings()
