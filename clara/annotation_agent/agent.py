from clara.utils.llm import (
    get_model_temperature,
    get_request_timeout_for_model,
    get_reasoning_effort,
)
from clara.annotation_agent.prompts import (
    BUILDING_ANNOTATION_PROMPT_WITH_TOOLS,
)
from clara.annotation_agent.tools import (
    crop_rectangle_and_scale_it,
    make_the_final_annotation_report,
)
from clara.annotation_agent.middleware import (
    AppendCroppedImageMiddleware,
    ForceFinalReportOnToolLimitMiddleware,
)
from clara.annotation_agent.states import BuildingsAnnotationState

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langgraph.graph.state import CompiledStateGraph
from langchain.agents.middleware.types import _InputAgentState, _OutputAgentState, AgentState


def build_buildings_annotation_agent(
    model: str = "gpt-5-mini",
    reasoning_effort: str | None = None,
    system_prompt: str | None = None,
) -> CompiledStateGraph[AgentState, None, _InputAgentState, _OutputAgentState]:
    if system_prompt is None:
        system_prompt = BUILDING_ANNOTATION_PROMPT_WITH_TOOLS

    force_reasoning_effort_value_per_model = {
        "gpt-5-mini": "medium",
        "gpt-5": "minimal",
    }
    if reasoning_effort is not None:
        force_reasoning_effort_value_per_model[model] = reasoning_effort

    model = ChatOpenAI(
        model=model,
        temperature=get_model_temperature(model_name=model),
        timeout=get_request_timeout_for_model(model_name=model),
        reasoning_effort=get_reasoning_effort(
            model_name=model, force_value_per_model=force_reasoning_effort_value_per_model
        ),
        max_retries=1,
        parallel_tool_calls=False
    )

    return create_agent(
        model=model,
        system_prompt=system_prompt,
        tools=[crop_rectangle_and_scale_it, make_the_final_annotation_report],
        middleware=[ForceFinalReportOnToolLimitMiddleware(), AppendCroppedImageMiddleware()],
        state_schema=BuildingsAnnotationState,
    )
