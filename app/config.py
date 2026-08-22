"""Central application configuration via environment variables / .env file."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime-configurable settings for Huginn.

    Values are read from environment variables (case-insensitive) or a .env
    file in the working directory.  Every variable is prefixed with HUGINN_.
    """

    model_config = SettingsConfigDict(
        env_prefix="HUGINN_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------ app
    app_name: str = Field(default="huginn", description="Human-readable service name")
    environment: str = Field(default="development", description="Runtime environment")

    # ------------------------------------------------------------ workspace
    workspace_path: Path = Field(
        default=Path("./demo_workspace"),
        description="Root directory that file tools are sandboxed to",
    )

    # -------------------------------------------------------- model provider
    model_base_url: str = Field(
        default="http://localhost:8080/v1",
        description="Base URL for the OpenAI-compatible model endpoint",
    )
    model_api_key: str = Field(
        default="",
        description="API key for the model endpoint (empty = no auth)",
    )
    model_name: str = Field(
        default="local-model",
        description="Model identifier sent in chat completion requests",
    )
    model_timeout_seconds: int = Field(
        default=60,
        description="HTTP timeout for model requests in seconds",
    )

    # -------------------------------------------------------- runtime limits
    max_steps: int = Field(
        default=25,
        description="Maximum reasoning steps per run before forcing termination",
    )
    tool_timeout_seconds: int = Field(
        default=30,
        description="Maximum wall-clock seconds allowed for a single tool execution",
    )


# Module-level singleton — imported by the rest of the application.
settings = Settings()
