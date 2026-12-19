FIX_PENALTY = 10
BEAM_WIDTH = 2
TOP_N = 5
BACKUP_TURN_PENALTY = 1  # Set the constant values later

import src.graph_topo as gt
from dataclasses import dataclass, field
from src.schema import RouteSolution, POI, DirectionStep, LatLng


@dataclass
class BeamState:
    edge: dict
    node: int
    bearing: float
    waypoints: list[int] = field(default_factory=list)
    poi_pins: list[POI] = field(default_factory=list)
    score: float = 0.0
    road_distance_m: float = 0.0


def turn_count_penalty(expected_count, actual_count) -> float:
    if expected_count is None or actual_count is None:
        return 0.0
    else:
        return abs(expected_count - actual_count) * FIX_PENALTY


def distance_penalty(actual, expected) -> float:
    if expected is None or actual is None:
        return 0.0
    else:
        return abs(expected - actual) * FIX_PENALTY


def turn_angle_penalty(turn_angle, target_dir) -> float:
    ideal = 90.0 if target_dir == "right" else -90.0
    if target_dir == "straight":
        ideal = 0
    return abs(ideal - turn_angle) * FIX_PENALTY


def _expand_step(
    G, states: list[BeamState], step: DirectionStep, find_places_fn
) -> list[BeamState]:
    if step.is_visual_hint:
        return states

    res = []
    if not step.search_query:
        for state in states:
            if step.action == "turn_left" or step.action == "turn_right":
                candidates = gt.get_nth_turn(
                    G, state.edge, step.action, step.turn_count or 1
                )
                for c in candidates:
                    new_state = BeamState(
                        node=c["node"], edge=c["edge"], bearing=c["bearing"]
                    )
                    new_state.waypoints = state.waypoints + [c["node"]]
                    new_state.poi_pins = list(state.poi_pins)
                    new_state.score = (
                        state.score
                        + turn_count_penalty(step.turn_count, c.get("turn_index"))
                        + distance_penalty(c["distance_m"], step.distance_m)
                    )
                    new_state.road_distance_m = state.road_distance_m + c["distance_m"]
                    res.append(new_state)
            elif step.action == "straight" and step.distance_m is not None:
                candidates = gt.walk_straight(G, state.edge, step.distance_m)
                for c in candidates:
                    new_state = BeamState(
                        node=c["node"], edge=c["edge"], bearing=c["bearing"]
                    )
                    new_state.waypoints = state.waypoints + [c["node"]]
                    new_state.poi_pins = list(state.poi_pins)
                    new_state.score = state.score + distance_penalty(
                        c["distance_m"], step.distance_m
                    )
                    new_state.road_distance_m = state.road_distance_m + c["distance_m"]
                    res.append(new_state)
    else:
        for state in states:
            cur_lat, cur_lng = gt.get_node_coords(G, state.node)
            pois = find_places_fn(cur_lat, cur_lng, step.search_query, 1000)
            if not pois:
                res.append(state)
                continue
            for poi in pois:
                poi_node = gt.snap_landmark(G, poi.lat, poi.lng)
                d = gt.road_distance(G, state.node, poi_node)
                if d == float("inf"):
                    continue
                if step.action == "arrive":
                    new_state = BeamState(
                        edge=state.edge,
                        bearing=state.bearing,
                        node=poi_node,
                        waypoints=state.waypoints + [poi_node],
                        poi_pins=state.poi_pins + [poi],
                        score=state.score + distance_penalty(d, step.distance_m),
                        road_distance_m=state.road_distance_m + d,
                    )
                    res.append(new_state)
                elif step.action in ("turn_left", "turn_right"):
                    target_dir = "left" if "left" in step.action else "right"
                    anchor_node = poi_node
                    if step.relation == "before":
                        preds = list(G.predecessors(poi_node))
                        if preds:
                            anchor_node = min(
                                preds, key=lambda p: gt.road_distance(G, state.node, p)
                            )
                    for _, next_node, next_key, edge_data in G.out_edges(
                        anchor_node, keys=True, data=True
                    ):
                        raw_bearing = edge_data.get("bearing")
                        if raw_bearing is None:
                            continue
                        turn_angle = gt.get_turn_angle(
                            state.bearing, float(raw_bearing)
                        )
                        if gt.classify_turn(turn_angle) == target_dir:
                            new_edge = {
                                "u": int(anchor_node),
                                "v": int(next_node),
                                "key": int(next_key),
                                "bearing": float(raw_bearing),
                            }
                            res.append(
                                BeamState(
                                    edge=new_edge,
                                    bearing=float(raw_bearing),
                                    node=int(anchor_node),
                                    waypoints=state.waypoints + [int(anchor_node)],
                                    poi_pins=state.poi_pins + [poi],
                                    score=state.score
                                    + distance_penalty(d, step.distance_m)
                                    + turn_angle_penalty(turn_angle, target_dir),
                                    road_distance_m=state.road_distance_m + d,
                                )
                            )
                else:  # straight past landmark
                    best_edge = state.edge
                    best_bearing = state.bearing
                    best_diff = 999.0
                    for _, next_node, next_key, edge_data in G.out_edges(
                        poi_node, keys=True, data=True
                    ):
                        raw_bearing = edge_data.get("bearing")
                        if raw_bearing is None:
                            continue
                        diff = gt.angle_btw(state.bearing, float(raw_bearing))
                        if diff < best_diff:
                            best_diff = diff
                            best_bearing = float(raw_bearing)
                            best_edge = {
                                "u": int(poi_node),
                                "v": int(next_node),
                                "key": int(next_key),
                                "bearing": best_bearing,
                            }
                    res.append(
                        BeamState(
                            edge=best_edge,
                            bearing=best_bearing,
                            node=poi_node,
                            waypoints=state.waypoints + [poi_node],
                            poi_pins=state.poi_pins + [poi],
                            score=state.score + distance_penalty(d, step.distance_m),
                            road_distance_m=state.road_distance_m + d,
                        )
                    )
    return res or states


def _to_solution(G, start_lat, start_lng, state):
    return RouteSolution(
        road_distance_m=int(round(state.road_distance_m)),
        score=state.score,
        verified_waypoints=[LatLng(lat=start_lat, lng=start_lng)]
        + [
            LatLng(
                lat=gt.get_node_coords(G=G, node_id=waypoint)[0],
                lng=gt.get_node_coords(G=G, node_id=waypoint)[1],
            )
            for waypoint in state.waypoints
        ],
    )


def solve_route(G, lat, lng, heading, steps, find_places_fn) -> list[RouteSolution]:
    start_state = gt.snap_start(G, lat, lng, heading)
    states = [
        BeamState(edge=start_state, node=start_state["v"], bearing=start_state["bearing"])
    ]
    for step in steps:
        new_states = _expand_step(G, states, step, find_places_fn)
        new_states.sort(key=lambda x: x.score)
        states = new_states[:BEAM_WIDTH]
    states.sort(key=lambda x: x.score)

    return [_to_solution(G, lat, lng, s) for s in states]