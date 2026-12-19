from pydantic import BaseModel, Field
from typing import Literal 


ActionType = Literal["straight","turn_left","turn_right","u_turn","arrive"]
RelationType = Literal["before","at","after","opposite"]

class DirectionStep(BaseModel):
    step:int = Field(ge=1)
    action :ActionType
    turn_count:int | None = Field(default= None, ge =1)
    search_query: str | None = None
    distance_m: int | None = Field(default=None, ge=0)
    relation: RelationType | None = None
    is_visual_hint: bool = False

class LatLng(BaseModel):
    lat: float = Field (ge=-90,le=90)
    lng: float = Field (ge=-180,le=180)


class POI(BaseModel):
    name: str
    lat: float
    lng: float


class RouteSolution(BaseModel):
    verified_waypoints: list[LatLng] = Field(default_factory=list)
    road_distance_m: int = Field(ge=0)
    score:float=0.0


class RouteRender(BaseModel):
    polyline: str
    distance_m: int = Field(ge=0)
    eta_min: int = Field(ge=0)

class HealthResponse(BaseModel):
    status: str = "ok"


class NavigateResponse(BaseModel):
    steps: list[DirectionStep]
    verified_waypoints: list[LatLng] = Field(default_factory=list)
    polyline: str | None = None
    distance_m: int | None = None
    eta_min: int | None = None


#just for testing purposes

if __name__ == "__main__":
    steps_json = [
        DirectionStep(step=1, action="straight", turn_count=1, search_query="chowk", relation="at"),
        DirectionStep(step=2, action="turn_left", turn_count=2),
        DirectionStep(step=3, action="straight", search_query="peela gate", relation="at", is_visual_hint=True),
        DirectionStep(step=4, action="turn_right", search_query="Shiv Mandir", relation="before"),
        DirectionStep(step=5, action="arrive", search_query="Pharmacy", relation="opposite"),
    ]
    for s in steps_json:
        print(s.model_dump_json())