import logging
import time
from typing import Any

from google.adk.agents import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.plugins import BasePlugin, ReflectAndRetryToolPlugin
from google.adk.tools import BaseTool, ToolContext
from google.genai import types

logger = logging.getLogger(__name__)


class CairnTelemetryPlugin(BasePlugin):
    """Lightweight ADK BasePlugin logging agent lifecycle timings and tool errors."""

    def __init__(self) -> None:
        super().__init__(name="cairn_telemetry_plugin")
        self._agent_started: dict[tuple[str, str], float] = {}

    async def before_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> types.Content | None:
        key = (callback_context.invocation_id, agent.name)
        self._agent_started[key] = time.perf_counter()
        logger.debug("ADK agent started: %s", agent.name)
        return None

    async def after_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> types.Content | None:
        started = self._agent_started.pop((callback_context.invocation_id, agent.name), None)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2) if started else 0.0
        logger.debug("ADK agent completed: %s (%.2f ms)", agent.name, elapsed_ms)
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        del tool_args, tool_context
        logger.debug("ADK tool completed: %s keys=%s", tool.name, sorted(result.keys()))
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        del tool_context
        logger.warning(
            "ADK tool error on %s (args=%s): %s",
            tool.name,
            sorted(tool_args.keys()),
            error,
        )
        return None


def build_adk_plugins() -> list[BasePlugin]:
    """Return the standard ADK plugin stack for Cairn App instances."""
    return [
        ReflectAndRetryToolPlugin(
            max_retries=2,
            throw_exception_if_retry_exceeded=False,
        ),
        CairnTelemetryPlugin(),
    ]
