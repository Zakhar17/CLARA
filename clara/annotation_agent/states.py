from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class BuildingsAnnotationState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    drone_image_b64: str
    satellite_image_b64: str
    cropped_last_img_b64: str
    cropped_last_img_source: str
