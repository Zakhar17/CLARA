import io
import json
from typing import Literal

from langchain.tools import tool
from langchain.tools.tool_node import ToolRuntime
from langchain_core.messages import ToolMessage, SystemMessage, HumanMessage
from PIL import Image
from langchain_openai import ChatOpenAI

from clara.utils.llm import (
    get_model_temperature,
    get_request_timeout_for_model,
    get_reasoning_effort,
)
from clara.annotation_agent.constants import (
    FINAL_REPORT_TOOL_NAME,
    CONFIG_KEY_FINAL_MODEL,
    CONFIG_KEY_FINAL_REASONING_EFFORT,
    CONFIG_KEY_FINAL_REMOVE_INTERMEDIATE_IMAGES,
)
from clara.annotation_agent.prompts import (
    BUILDING_ANNOTATION_PROMPT_FINAL,
)
from clara.annotation_agent.schemas import Building2BuildingAnnotations
from clara.annotation_agent.utils import (
    decode_png_b64,
    encode_png,
    pil_enlarge_region,
    apply_rotation,
)


@tool(parse_docstring=True)
def crop_rectangle_and_scale_it(
    runtime: ToolRuntime,
    top_left_rel_x_coord: int,
    top_left_rel_y_coord: int,
    bottom_right_rel_x_coord: int,
    bottom_right_rel_y_coord: int,
    zoom_factor: int = 3,
    image_source: Literal["drone", "satellite"] = "drone",
    rotate: int | None = None,
) -> ToolMessage:
    """
    Select a rectangle from the chosen image (relative 0..100 coords), upscale it,
    and return it as base64 PNG so the model can inspect details.

    Args:
      top_left_rel_x_coord (int): 0..100 relative X of top-left corner.
      top_left_rel_y_coord (int): 0..100 relative Y of top-left corner.
      bottom_right_rel_x_coord (int): 0..100 relative X of bottom-right corner.
      bottom_right_rel_y_coord (int): 0..100 relative Y of bottom-right corner.
      zoom_factor (int): integer upscale factor (>=1), e.g. 3-5 for tiny labels.
      image_source (Literal["drone", "satellite"]): which image to crop.
      rotate (int | None): -90, 90, or 180. Negative values mean counter-clockwise.

    Returns:
      ToolMessage: base64 PNG of the cropped+scaled (and optionally rotated) region.
    """
    if image_source not in ("drone", "satellite"):
        return ToolMessage(
            status="error",
            content="Tool error: image_source must be 'drone' or 'satellite'.",
            name="crop_rectangle_and_scale_it",
            tool_call_id=runtime.tool_call_id,
        )

    if not (
        0 <= top_left_rel_x_coord <= 100
        and 0 <= top_left_rel_y_coord <= 100
        and 0 <= bottom_right_rel_x_coord <= 100
        and 0 <= bottom_right_rel_y_coord <= 100
    ):
        return ToolMessage(
            status="error",
            content="Tool error: All coordinates must be in [0,100].",
            name="crop_rectangle_and_scale_it",
            tool_call_id=runtime.tool_call_id,
        )

    image_b64_key = "drone_image_b64" if image_source == "drone" else "satellite_image_b64"
    if image_b64_key not in runtime.state:
        return ToolMessage(
            status="error",
            content=f"Tool error: Missing {image_b64_key} in state.",
            name="crop_rectangle_and_scale_it",
            tool_call_id=runtime.tool_call_id,
        )

    raw = decode_png_b64(runtime.state[image_b64_key])
    base = Image.open(io.BytesIO(raw)).convert("RGB")

    up = pil_enlarge_region(
        base,
        top_left_rel_x_coord,
        top_left_rel_y_coord,
        bottom_right_rel_x_coord,
        bottom_right_rel_y_coord,
        zoom_factor,
    )
    up = apply_rotation(up, rotate)
    cropped_b64 = encode_png(up)

    return ToolMessage(
        content=cropped_b64,
        name="crop_rectangle_and_scale_it",
        tool_call_id=runtime.tool_call_id,
    )


def _read_config_value(config: dict, key: str):
    configurable = config.get("configurable") if isinstance(config, dict) else None
    if isinstance(configurable, dict) and key in configurable:
        return configurable[key]
    if isinstance(config, dict):
        return config.get(key)
    return None


def _normalize_model_output(value: object) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=True, default=str)


def _is_image_only_human_message(message: HumanMessage) -> bool:
    content = message.content
    if not isinstance(content, list):
        return False
    has_text = any(
        isinstance(item, dict) and item.get("type") == "text" and item.get("text")
        for item in content
    )
    has_image = any(
        isinstance(item, dict) and item.get("type") == "image_url"
        for item in content
    )
    return has_image and not has_text


def _filter_intermediate_images(messages: list) -> list:
    if not messages:
        return messages
    filtered = [messages[0]]
    for message in messages[1:]:
        if isinstance(message, HumanMessage) and _is_image_only_human_message(message):
            continue
        filtered.append(message)
    return filtered


def _set_additional_properties_false(schema: object) -> None:
    if isinstance(schema, dict):
        if (
            ("type" in schema and schema.get("type") == "object")
            or "properties" in schema
        ):
            schema.setdefault("additionalProperties", False)
        for value in schema.values():
            _set_additional_properties_false(value)
    elif isinstance(schema, list):
        for value in schema:
            _set_additional_properties_false(value)


@tool(return_direct=True)
def make_the_final_annotation_report(runtime: ToolRuntime) -> ToolMessage:
    """
    Generate the final building annotation report using a dedicated model call.
    This tool takes no arguments; it reuses the full conversation history and images.

    Returns:
      ToolMessage: JSON string matching Building2BuildingAnnotations schema.
    """
    config = runtime.config or {}
    final_model = _read_config_value(config, CONFIG_KEY_FINAL_MODEL) or "gpt-5-mini"
    final_reasoning_effort = _read_config_value(config, CONFIG_KEY_FINAL_REASONING_EFFORT)
    final_remove_intermediate_images = bool(
        _read_config_value(config, CONFIG_KEY_FINAL_REMOVE_INTERMEDIATE_IMAGES)
    )

    schema = Building2BuildingAnnotations.model_json_schema()
    _set_additional_properties_false(schema)
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "building_annotation_report",
            "schema": schema,
            "strict": True,
        },
    }

    model = ChatOpenAI(
        model=final_model,
        temperature=get_model_temperature(model_name=final_model),
        timeout=get_request_timeout_for_model(model_name=final_model),
        reasoning_effort=get_reasoning_effort(
            model_name=final_model,
            force_value=final_reasoning_effort,
        ),
        max_retries=1,
        model_kwargs={"response_format": response_format},
    )

    messages = list(runtime.state.get("messages", []))
    if final_remove_intermediate_images:
        messages = _filter_intermediate_images(messages)
    tool_call_id = runtime.tool_call_id or "final_report_call"
    messages.append(
        ToolMessage(
            content=f"""\
Now generate the full annotation JSON for the original first 2 images strictly following the schema rules:
<schema>{schema}</schema>
""",
            name=FINAL_REPORT_TOOL_NAME,
            tool_call_id=tool_call_id,
        )
    )
    response = model.invoke(
        [SystemMessage(content=BUILDING_ANNOTATION_PROMPT_FINAL), *messages]
    )

    return ToolMessage(
        content=_normalize_model_output(response.content),
        name=FINAL_REPORT_TOOL_NAME,
        tool_call_id=runtime.tool_call_id,
    )
