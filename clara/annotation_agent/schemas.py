from pydantic import BaseModel, Field
from typing import Literal


class Match(BaseModel):
    satellite_building_id: int | Literal['NOT_VISIBLE'] | None = Field(
        description="None, if no match found."
    )
    confidence: float = Field(
        description=(
            "Must be within 0 to 1 range. Set how confident are you in your matching decision."
        )
    )


class DroneBuildingAnnotation(BaseModel):
    drone_building_id: int
    exact_matching_satellite_building: Match
    non_exact_matching_satellite_buildings: list[Match] | None


class Building2BuildingAnnotations(BaseModel):
    annotations: list[DroneBuildingAnnotation]


