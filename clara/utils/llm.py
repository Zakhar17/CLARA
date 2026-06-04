from __future__ import annotations

import base64
from pathlib import Path
from typing import Literal

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    convert_to_messages,
)


ReasoningEffort = Literal["minimal", "low", "medium", "high"]


def get_request_timeout_for_model(model_name: str) -> int:
    """Return the request timeout, in seconds, used by the annotation agent."""
    _ = model_name
    return 600


def get_model_temperature(model_name: str) -> Literal[0, 1] | None:
    """Return the temperature setting used for supported chat models."""
    if model_name.startswith(("o", "gpt-5")):
        return 1
    return 0


def get_reasoning_effort(
    model_name: str,
    force_value: ReasoningEffort | None = None,
    force_value_per_model: dict[str, ReasoningEffort] | None = None,
) -> ReasoningEffort | None:
    """Resolve a reasoning effort value for models that support it."""
    if model_name.startswith(("o1-preview", "gpt-4")):
        return None
    if not model_name.startswith("gpt-5") and force_value == "minimal":
        return None

    force_value_per_model = force_value_per_model or {}
    model_key = sorted(
        [key for key in force_value_per_model if model_name.startswith(key)],
        key=len,
        reverse=True,
    )
    configured_value = force_value_per_model.get(model_key[0], force_value) if model_key else force_value
    if configured_value:
        return configured_value
    if model_name.startswith("o"):
        return "high"
    if model_name.startswith("gpt-5"):
        return "minimal"
    return None


def image_to_base64(image: Path) -> str:
    """Read an image file and return a base64 string."""
    if not image.exists():
        raise FileNotFoundError(f"Image file does not exist: {image}")
    return base64.b64encode(image.read_bytes()).decode("utf-8")


def create_message_with_prompt_and_images(
    prompt: str | None,
    role: Literal["developer", "user", "system", "assistant"],
    images: list[Path | str],
    return_format: Literal["langchain", "openai"],
) -> HumanMessage | AIMessage | SystemMessage | dict:
    """Create a multimodal message from text and image paths/base64 strings."""
    if role not in ("developer", "user", "system", "assistant"):
        raise ValueError(f"Unsupported role '{role}' for message creation with images.")

    content = []
    if prompt:
        content.append({"type": "text", "text": prompt})

    for image in images:
        base64_image = image_to_base64(image) if isinstance(image, Path) else image
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
            }
        )

    message = {"role": role, "content": content}
    if return_format == "langchain":
        return convert_to_messages([message])[0]
    if return_format == "openai":
        return message
    raise ValueError(f"Invalid return format: {return_format}")
