import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from clara.vpair import paths as vpair_paths
from clara.annotation_agent.constants import (
    FINAL_REPORT_TOOL_NAME,
    CONFIG_KEY_FINAL_REASONING_EFFORT,
    CONFIG_KEY_MAX_TOOL_CALLS,
    CONFIG_KEY_FINAL_MODEL,
    CONFIG_KEY_FINAL_REMOVE_INTERMEDIATE_IMAGES,
)
from clara.annotation_agent.prompts import (
    BUILDING_ANNOTATION_PROMPT_WITH_TOOLS,
)


def _serialize_messages(messages: list[Any]) -> list[dict]:
    try:
        from langchain_core.messages import messages_to_dict

        return messages_to_dict(messages)
    except Exception:
        try:
            from langchain_core.messages import message_to_dict

            return [message_to_dict(msg) for msg in messages]
        except Exception:
            serialized = []
            for msg in messages:
                serialized.append(
                    {
                        "type": getattr(msg, "type", msg.__class__.__name__),
                        "content": getattr(msg, "content", None),
                        "additional_kwargs": getattr(msg, "additional_kwargs", None),
                    }
                )
            return serialized


def _extract_final_output(messages: list[Any]) -> Any:
    for msg in reversed(messages):
        if getattr(msg, "name", None) == FINAL_REPORT_TOOL_NAME:
            return msg.content
        msg_type = getattr(msg, "type", "")
        if msg_type == "ai" or msg.__class__.__name__ == "AIMessage":
            return msg.content
    return ""


def _parse_output(output_text: str) -> Any | None:
    from clara.annotation_agent.schemas import Building2BuildingAnnotations

    try:
        return Building2BuildingAnnotations.model_validate_json(output_text)
    except AttributeError:
        try:
            return Building2BuildingAnnotations.parse_raw(output_text)
        except Exception:
            return None
    except Exception:
        return None


def _normalize_output_text(output_text: Any) -> str:
    if isinstance(output_text, str):
        return output_text
    return json.dumps(output_text, ensure_ascii=True, default=str)


def _render_system_prompt() -> str:
    return BUILDING_ANNOTATION_PROMPT_WITH_TOOLS


def _build_agent_config(
    *,
    model: str,
    reasoning_effort: str | None,
    final_model: str | None,
    final_reasoning_effort: str | None,
    final_remove_intermediate_images: bool,
    max_tool_calls: int | None,
    system_prompt: str,
) -> dict:
    prompt_hash = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()
    return {
        "model": model,
        "reasoning_effort": reasoning_effort or "default",
        "final_model": final_model or model,
        "final_reasoning_effort": final_reasoning_effort or "default",
        "final_remove_intermediate_images": final_remove_intermediate_images,
        "max_tool_calls": max_tool_calls,
        "system_prompt_sha256": prompt_hash,
    }


def _config_dir_name(config: dict) -> str:
    model_slug = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in config["model"])
    reasoning_slug = "".join(
        ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in config["reasoning_effort"]
    )
    final_model_slug = "".join(
        ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in config.get("final_model", "default")
    )
    final_reasoning_slug = "".join(
        ch if ch.isalnum() or ch in ("-", "_") else "_"
        for ch in config.get("final_reasoning_effort", "default")
    )
    max_tool_calls_slug = str(config.get("max_tool_calls", "none"))
    final_remove_images_slug = "rm_imgs" if config.get("final_remove_intermediate_images") else "keep_imgs"
    prompt_hash = config["system_prompt_sha256"][:12]
    return (
        f"model_{model_slug}__reasoning_{reasoning_slug}"
        f"__final_model_{final_model_slug}__final_reasoning_{final_reasoning_slug}"
        f"__max_tools_{max_tool_calls_slug}__final_imgs_{final_remove_images_slug}"
        f"__prompt_{prompt_hash}"
    )


def _normalize_image_id(image_id: str | int) -> str:
    image_str = str(image_id).strip()
    if image_str.endswith(".png"):
        image_str = image_str.replace(".png", "")
    return image_str.zfill(5)


def _parse_image_ids(raw_ids: list[str]) -> list[str]:
    image_ids: list[str] = []
    for value in raw_ids:
        for token in str(value).split(","):
            token = token.strip()
            if token:
                image_ids.append(token)
    return image_ids


def _ensure_config_manifest(trace_dir: Path, config: dict) -> None:
    trace_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = trace_dir / "config.json"
    if not manifest_path.exists():
        manifest_path.write_text(json.dumps(config, ensure_ascii=True, indent=2))


def save_trace(
    trace_dir: Path,
    *,
    image_id: str,
    model: str,
    config: dict,
    system_prompt: str,
    drone_b64: str,
    satellite_b64: str,
    messages: list[Any],
    output_text: str,
    parsed_output: Any | None,
) -> Path:
    from clara.annotation_agent.image_utils import get_image_paths

    trace_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    run_id = f"image_{image_id}"
    trace_path = trace_dir / f"{run_id}.json"

    drone_path, satellite_path = get_image_paths(image_id)

    trace_payload = {
        "run_id": run_id,
        "timestamp": timestamp,
        "image_id": image_id,
        "model": model,
        "system_prompt": system_prompt,
        "agent_config": config,
        "inputs": {
            "drone_image_path": str(drone_path),
            "satellite_image_path": str(satellite_path),
            "drone_image_b64": drone_b64,
            "satellite_image_b64": satellite_b64,
        },
        "messages": _serialize_messages(messages),
        "output_text": output_text,
        "parsed_output": (
            parsed_output.model_dump() if hasattr(parsed_output, "model_dump") else parsed_output.dict()
        )
        if parsed_output
        else None,
    }

    trace_path.write_text(json.dumps(trace_payload, ensure_ascii=True, indent=2))
    return trace_path


def build_input_messages(drone_b64: str, satellite_b64: str) -> list[Any]:
    from langchain_core.messages import HumanMessage

    return [
        HumanMessage(
            content=[
                {"type": "image_url", "image_url": {"url": drone_b64}},
                {"type": "image_url", "image_url": {"url": satellite_b64}},
                {
                    "type": "text",
                    "text": "Drone image first, satellite image second. Provide building matches.",
                },
            ]
        )
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run buildings annotation agent.")
    parser.add_argument(
        "image_ids",
        nargs="+",
        help="Image ids, e.g. 1 2 00001 (comma-separated also supported)",
    )
    parser.add_argument("--model", default="gpt-5.2", help="Model name")
    parser.add_argument("--reasoning-effort", default="low", help="Override reasoning effort")
    parser.add_argument(
        "--final-reasoning-effort",
        default="medium",
        help="Reasoning effort for the final report tool call",
    )
    parser.add_argument(
        "--final-model",
        default=None,
        help="Model name for the final report tool call (defaults to --model)",
    )
    parser.add_argument(
        "--final-remove-intermediate-images",
        action="store_true",
        help="Remove intermediate cropped images from the final report context",
    )
    parser.add_argument(
        "--trace-dir",
        default=str(vpair_paths.annotation_traces_root()),
        help="Directory to store execution traces",
    )
    parser.add_argument("--no-trace", action="store_true", help="Disable trace saving")
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=10,
        help="Max concurrent requests for batch execution",
    )
    parser.add_argument(
        "--max-tool-calls",
        type=int,
        default=None,
        help="Max tool calls before forcing the final report tool",
    )
    args = parser.parse_args()

    from dotenv import load_dotenv
    from clara.annotation_agent.agent import build_buildings_annotation_agent
    from clara.annotation_agent.image_utils import load_annotated_images_b64

    load_dotenv()

    image_ids = _parse_image_ids(args.image_ids)
    if not image_ids:
        raise SystemExit("No image ids provided.")

    system_prompt = _render_system_prompt()
    agent = build_buildings_annotation_agent(
        model=args.model, reasoning_effort=args.reasoning_effort, system_prompt=system_prompt
    )

    batch_inputs = []
    batch_metadata = []
    for image_id in image_ids:
        try:
            drone_b64, satellite_b64 = load_annotated_images_b64(image_id)
        except Exception as exc:
            print(f"Failed to load image {image_id}: {exc}")
            continue
        input_state = {
            "messages": build_input_messages(drone_b64, satellite_b64),
            "drone_image_b64": drone_b64,
            "satellite_image_b64": satellite_b64,
        }
        batch_inputs.append(input_state)
        batch_metadata.append(
            {
                "image_id": _normalize_image_id(image_id),
                "drone_b64": drone_b64,
                "satellite_b64": satellite_b64,
            }
        )

    if not batch_inputs:
        raise SystemExit("No valid images to process.")

    final_model = args.final_model or args.model
    configurable = {
        CONFIG_KEY_FINAL_REASONING_EFFORT: args.final_reasoning_effort,
        CONFIG_KEY_MAX_TOOL_CALLS: args.max_tool_calls,
        CONFIG_KEY_FINAL_MODEL: final_model,
        CONFIG_KEY_FINAL_REMOVE_INTERMEDIATE_IMAGES: args.final_remove_intermediate_images,
    }
    batch_config = {
        "max_concurrency": args.max_concurrency,
        "configurable": configurable,
        "recursion_limit": 50,
    }
    results = agent.batch(batch_inputs, config=batch_config, return_exceptions=True)

    if not args.no_trace:
        config = _build_agent_config(
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            final_model=final_model,
            final_reasoning_effort=args.final_reasoning_effort,
            final_remove_intermediate_images=args.final_remove_intermediate_images,
            max_tool_calls=args.max_tool_calls,
            system_prompt=system_prompt,
        )
        trace_root = Path(args.trace_dir)
        trace_dir = trace_root / _config_dir_name(config)
        _ensure_config_manifest(trace_dir, config)

    for meta, result in zip(batch_metadata, results):
        image_id = meta["image_id"]
        if isinstance(result, Exception):
            print(f"Agent failed for image {image_id}: {result}")
            continue

        messages = result.get("messages", []) if isinstance(result, dict) else []
        output_text = _normalize_output_text(_extract_final_output(messages))
        parsed_output = _parse_output(output_text)

        print(f"=== image {image_id} ===")
        print(output_text)

        if not args.no_trace:
            trace_path = save_trace(
                trace_dir,
                image_id=image_id,
                model=args.model,
                config=config,
                system_prompt=system_prompt,
                drone_b64=meta["drone_b64"],
                satellite_b64=meta["satellite_b64"],
                messages=messages,
                output_text=output_text,
                parsed_output=parsed_output,
            )
            print(f"Saved trace: {trace_path}")


if __name__ == "__main__":
    main()
