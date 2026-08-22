"""FastAPI application entry point for Huginn."""

import logging

from fastapi import FastAPI

from app.api.routes import router
from app.config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""
    app = FastAPI(
        title=settings.app_name,
        description="Durable, model-agnostic AI agent runtime — M0A foundation",
        version="0.1.0",
    )
    app.include_router(router)
    return app


app = create_app()
