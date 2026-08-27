"""MCPToolAdapter — makes a discovered MCP tool an ordinary Huginn tool.

The adapter satisfies the exact same :class:`~app.tools.base.BaseTool`
contract as built-in tools, so it flows through the normal
ToolRegistry → ApprovalPolicy → ToolExecutor path with no special-casing
anywhere in the runtime.

Validation strategy (§13): built-in tools validate via typed Pydantic
models; MCP tools validate against the remote tool's JSON Schema
(``inputSchema``) using the standards-compliant ``jsonschema`` library
(Draft 2020-12).  Both satisfy the same Tool abstraction.  Invalid
arguments NEVER reach the remote server (§49).

Result normalisation (§19, documented):

* every text content block is collected, in order, and joined with ``\n``
* if the result carries structured content (JSON-compatible), it is
  appended as a final line: ``[structured] <json with sort_keys=True>``
* image/audio/resource-link blocks become short bracketed placeholders
* no Python ``repr()`` of SDK objects ever reaches observations

Failure mapping (§20):

===================================  =============================
condition                            Huginn error code
===================================  =============================
schema validation failure            INVALID_ARGUMENTS (no call)
connection / transport failure       TEMPORARY_FAILURE (retryable)
client-level timeout                 TIMEOUT
remote tool no longer exposed        NOT_FOUND
server reports is_error              EXECUTION_ERROR
input-required (MRTR) result         EXECUTION_ERROR (documented)
unexpected adapter crash             EXECUTION_ERROR (executor catch)
===================================  ==============================

Approval metadata (§23/§24/§25): LOCAL configuration is authoritative.
Default for any MCP tool without an explicit policy entry is conservative:
``requires_approval=True`` (ASK).  Remote annotations (read-only hints) are
ingested as advisory metadata only and can never auto-allow execution.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as JsonSchemaValidationError

from app.mcp.errors import (
    MCPConnectionError,
    MCPTimeoutError,
    MCPToolNotFoundError,
)
from app.mcp.manager import MCPManager
from app.mcp.models import MCPServerConfig, MCPToolDefinition
from app.telemetry.models import TelemetryEventType
from app.tools.base import BaseTool, ToolResult, ToolRisks
from app.tools.retry import RetryPolicy
from app.tools.errors import ToolErrorCode

logger = logging.getLogger("huginn.mcp")

# Conservative default retry behaviour: connection-class failures are worth
# one logical retry; logical retry decisions stay with the ToolExecutor (§21).
MCP_DEFAULT_RETRY_POLICY = RetryPolicy(
    max_attempts=2,
    initial_delay_seconds=0.25,
    backoff_multiplier=2.0,
    max_delay_seconds=2.0,
    retryable_codes={ToolErrorCode.TEMPORARY_FAILURE},
)


def _validate_against_schema(schema: dict[str, Any], arguments: dict[str, Any]) -> str | None:
    """Validate arguments against a JSON Schema 2020-12 document.

    Returns None when valid, otherwise a concise model-readable message.
    Supports everything Draft 2020-12 supports (required, types, nested
    objects, arrays, enums, additionalProperties, oneOf/anyOf/allOf…).
    """
    try:
        validator = Draft202012Validator(schema)
    except Exception as exc:  # malformed remote schema → treat as config-level
        logger.warning("Malformed inputSchema from MCP tool: %r", exc)
        return f"Tool schema is invalid and cannot be validated against: {exc}"

    errors = sorted(validator.iter_errors(arguments), key=lambda e: list(e.absolute_path))
    if not errors:
        return None
    first = errors[0]
    path = ".".join(str(p) for p in first.absolute_path) or "(root)"
    others = len(errors) - 1
    suffix = f" (+{others} more error(s))" if others else ""
    return f"{path}: {first.message}{suffix}"


class MCPToolAdapter(BaseTool):
    """Adapter binding one discovered MCP tool into Huginn's tool system."""

    def __init__(
        self,
        manager: MCPManager,
        definition: MCPToolDefinition,
        config: MCPServerConfig,
        telemetry_service=None,
    ) -> None:
        self._manager = manager
        self._definition = definition
        self._config = config
        self._telemetry = telemetry_service
        self._policy = config.policy_for(definition.remote_name)

    # ------------------------------------------------------------- identity

    @property
    def name(self) -> str:
        return self._definition.registry_name          # mcp.<server>.<tool>

    @property
    def description(self) -> str:
        desc = self._definition.description.strip()
        prefix = f"[MCP:{self._config.name}] "
        return prefix + (desc or f"MCP tool {self._definition.remote_name!r}")

    @property
    def source_metadata(self) -> Optional[dict]:
        return {
            "source": "mcp",
            "server": self._config.name,
            "transport": self._config.transport.value,
            "remote_tool": self._definition.remote_name,
        }

    # ---------------------------------------------------------------- schema

    @property
    def args_model(self):
        # §13: MCP tools use JSON Schema validation (in execute()), not a
        # dynamically generated Pydantic model.
        return None

    @property
    def schema(self):
        from app.models.base import ToolSchema

        parameters = dict(self._definition.input_schema or {"type": "object"})
        parameters.setdefault("type", "object")
        return ToolSchema(
            name=self.name,
            description=self.description,
            parameters=parameters,
        )

    # ------------------------------------------------------------ approvals

    @property
    def read_only(self) -> bool:
        """Local policy first; advisory read-only hints never auto-allow."""
        if self._policy is not None and self._policy.read_only is not None:
            return self._policy.read_only
        return False   # conservative: unknown side effects

    @property
    def requires_approval(self) -> bool:
        """Conservative default: unknown MCP tools require approval (§23)."""
        if self._policy is not None and self._policy.requires_approval is not None:
            return self._policy.requires_approval
        return True

    @property
    def risk_level(self) -> ToolRisks:
        if self._policy is not None:
            try:
                return ToolRisks(self._policy.risk_level)
            except ValueError:
                return ToolRisks.MEDIUM
        return ToolRisks.MEDIUM     # unknown remote tool → medium risk

    @property
    def forbidden(self) -> bool:
        if self._policy is not None:
            return self._policy.forbidden
        return False

    @property
    def retry_policy(self) -> RetryPolicy:
        return MCP_DEFAULT_RETRY_POLICY

    # -------------------------------------------------------------- telemetry

    def _emit(self, event_type: TelemetryEventType, **kwargs) -> None:
        if self._telemetry is None:
            return
        from app.telemetry.context import get_run_correlation
        from app.telemetry.models import TelemetryEvent

        task_id, run_id, step_number = get_run_correlation()
        kwargs.pop("task_id", None)
        kwargs.pop("run_id", None)
        kwargs.pop("step_number", None)
        try:
            self._telemetry.record(
                TelemetryEvent(
                    event_type=event_type,
                    task_id=task_id,
                    run_id=run_id,
                    step_number=step_number,
                    **kwargs,
                )
            )
        except Exception:  # noqa: BLE001 — telemetry must never break tools
            logger.debug("telemetry emission failed", exc_info=True)

    # --------------------------------------------------------------- execute

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        # ---------------------------------------- 1. local schema validation
        validation_error = _validate_against_schema(
            self._definition.input_schema or {"type": "object"}, arguments
        )
        if validation_error is not None:
            return ToolResult.fail(
                f"Invalid arguments for '{self.name}': {validation_error}",
                metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS},
            )

        # --------------------------------------------- 2. supplemental event
        self._emit(
            TelemetryEventType.MCP_TOOL_CALL_STARTED,
            success=True,
            payload={
                "tool_name": self.name,
                "registry_tool_name": self.name,
                "remote_tool_name": self._definition.remote_name,
                "server_name": self._config.name,
                "arguments": arguments,
            },
        )

        # --------------------------------------------------- 3. remote call
        import time

        started = time.monotonic()
        try:
            result, _definition = await self._manager.call_by_registry_name(
                self.name, arguments
            )
        except MCPTimeoutError as exc:
            return self._fail_with_event(exc, ToolErrorCode.TIMEOUT, started, arguments)
        except MCPToolNotFoundError as exc:
            return self._fail_with_event(exc, ToolErrorCode.NOT_FOUND, started, arguments)
        except MCPConnectionError as exc:
            return self._fail_with_event(
                exc, ToolErrorCode.TEMPORARY_FAILURE, started, arguments,
                extra_metadata={"retryable": True},
            )

        duration_ms = (time.monotonic() - started) * 1000.0

        # -------------------------------------------- 4. normalise outcome
        output_text = "\n".join(result.text_parts).strip()

        if result.is_error:
            message = result.error_message or "Remote MCP tool reported an error"
            self._emit(
                TelemetryEventType.MCP_TOOL_CALL_FAILED,
                success=False,
                duration_ms=duration_ms,
                error_code="EXECUTION_ERROR",
                payload={
                    "tool_name": self.name,
                    "registry_tool_name": self.name,
                    "remote_tool_name": self._definition.remote_name,
                    "server_name": self._config.name,
                    "error_message": message[:500],
                },
            )
            return ToolResult.fail(
                f"MCP tool '{self._definition.remote_name}' failed: {message}",
                metadata={"error_code": ToolErrorCode.EXECUTION_ERROR},
            )

        if result.result_kind == "input_required":
            message = (
                result.error_message
                or "Remote tool requested additional user input (unsupported)"
            )
            self._emit(
                TelemetryEventType.MCP_TOOL_CALL_FAILED,
                success=False,
                duration_ms=duration_ms,
                error_code="EXECUTION_ERROR",
                payload={
                    "tool_name": self.name,
                    "server_name": self._config.name,
                    "error_message": message[:500],
                },
            )
            return ToolResult.fail(
                message,
                metadata={"error_code": ToolErrorCode.EXECUTION_ERROR},
            )

        if result.structured_content is not None:
            try:
                structured_json = json.dumps(
                    result.structured_content, sort_keys=True, default=str
                )
                output_text = (
                    f"{output_text}\n[structured] {structured_json}"
                    if output_text else f"[structured] {structured_json}"
                ).strip()
            except (TypeError, ValueError):
                pass   # non-serialisable structured content → text-only output

        if not output_text:
            output_text = "(empty result)"

        self._emit(
            TelemetryEventType.MCP_TOOL_CALL_COMPLETED,
            success=True,
            duration_ms=duration_ms,
            payload={
                "tool_name": self.name,
                "registry_tool_name": self.name,
                "remote_tool_name": self._definition.remote_name,
                "server_name": self._config.name,
            },
        )
        return ToolResult.ok(output_text[:8000])

    def _fail_with_event(
        self,
        exc: Exception,
        code: ToolErrorCode,
        started_mono: float,
        arguments: dict[str, Any],
        extra_metadata: dict | None = None,
    ) -> ToolResult:
        import time

        duration_ms = (time.monotonic() - started_mono) * 1000.0
        self._emit(
            TelemetryEventType.MCP_TOOL_CALL_FAILED,
            success=False,
            duration_ms=duration_ms,
            error_code=code.value,
            payload={
                "tool_name": self.name,
                "registry_tool_name": self.name,
                "remote_tool_name": self._definition.remote_name,
                "server_name": self._config.name,
                "error_message": str(exc)[:500],
            },
        )
        metadata = {"error_code": code}
        if extra_metadata:
            metadata.update(extra_metadata)
        return ToolResult.fail(str(exc), metadata=metadata)
