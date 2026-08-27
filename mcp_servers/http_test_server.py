"""Streamable-HTTP MCP test server for Huginn M7 tests/demos.

Serves the SAME deterministic tool set as the stdio test server over the
modern Streamable HTTP transport (no legacy SSE as primary path).  The
dynamic tool-visibility behaviour (configure_tools + refresh testing)
behaves identically.

Run: python mcp_servers/http_test_server.py [--port 9842]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_server  # noqa: E402  (registers all tools onto test_server.mcp)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--port", type=int,
        default=int(os.environ.get("MCP_HTTP_PORT", "9842")),
    )
    args = parser.parse_args()

    import uvicorn

    app = test_server.mcp.streamable_http_app()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
