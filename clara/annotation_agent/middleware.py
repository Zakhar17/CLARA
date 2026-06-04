import uuid
from typing import Callable, Iterable

from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import ToolMessage, HumanMessage, AIMessage
from langchain_core.messages.tool import tool_call
from langgraph.config import get_config
from langgraph.types import Command

from clara.annotation_agent.constants import (
    FINAL_REPORT_TOOL_NAME,
    CONFIG_KEY_MAX_TOOL_CALLS,
)


def _read_config_value(config: dict, key: str):
    configurable = config.get("configurable") if isinstance(config, dict) else None
    if isinstance(configurable, dict) and key in configurable:
        return configurable[key]
    if isinstance(config, dict):
        return config.get(key)
    return None


def _coerce_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _count_tool_calls(messages: Iterable) -> int:
    count = 0
    for message in messages:
        if isinstance(message, AIMessage) and message.tool_calls:
            count += sum(
                1 for tc in message.tool_calls if tc.get("name") != FINAL_REPORT_TOOL_NAME
            )
    return count


def _has_final_report(messages: Iterable) -> bool:
    for message in messages:
        if isinstance(message, AIMessage) and message.tool_calls:
            if any(tc.get("name") == FINAL_REPORT_TOOL_NAME for tc in message.tool_calls):
                return True
        if isinstance(message, ToolMessage) and message.name == FINAL_REPORT_TOOL_NAME:
            return True
    return False


class AppendCroppedImageMiddleware(AgentMiddleware):
    """After the crop tool runs, append a HumanMessage containing ONLY the cropped image."""

    target_tool = "crop_rectangle_and_scale_it"

    def wrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], ToolMessage | Command]
    ):
        result = handler(request)

        if isinstance(result, ToolMessage) and result.name == self.target_tool and result.status == "success":
            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            content="Cropped, see below.",
                            name="crop_rectangle_and_scale_it",
                            tool_call_id=result.tool_call_id,
                        ),
                        HumanMessage(
                            content=[
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{result.content}"},
                                }
                            ]
                        ),
                    ]
                }
            )
        return result

    async def awrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], ToolMessage | Command]
    ):
        result = await handler(request)

        if isinstance(result, ToolMessage) and result.name == self.target_tool and result.status == "success":
            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            content="Cropped, see below.",
                            name="crop_rectangle_and_scale_it",
                            tool_call_id=result.tool_call_id,
                        ),
                        HumanMessage(
                            content=[
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{result.content}"},
                                }
                            ]
                        ),
                    ]
                }
            )
        return result


class ForceFinalReportOnToolLimitMiddleware(AgentMiddleware):
    @hook_config(can_jump_to=["tools"])
    def before_model(self, state, runtime):
        try:
            config = get_config()
        except Exception:
            config = {}

        max_tool_calls = _coerce_int(_read_config_value(config, CONFIG_KEY_MAX_TOOL_CALLS))
        if max_tool_calls is None or max_tool_calls < 0:
            return None

        messages = state.get("messages", [])
        if _has_final_report(messages):
            return None

        if _count_tool_calls(messages) < max_tool_calls:
            return None

        tool_call_id = f"final_{uuid.uuid4().hex[:32]}"
        final_call = tool_call(name=FINAL_REPORT_TOOL_NAME, args={}, id=tool_call_id)
        return {
            "jump_to": "tools",
            "messages": [AIMessage(content="", tool_calls=[final_call])],
        }
