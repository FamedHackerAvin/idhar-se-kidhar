import pickle
import networkx as nx
import osmnx as ox

# Angle helper funcs:

def angle_btw(angle_a: float, angle_b: float) -> float:
    """Smallest gap between two compass angles (always 0 to 180 degrees)."""

    diff = abs(angle_a - angle_b) % 360
    return min(diff, 360 - diff)


def get_turn_angle(current_bearing: float, next_bearing: float) -> float:
    """Returns the signed turn angle between two compass bearings."""

    diff = (next_bearing - current_bearing + 180) % 360 - 180
    return diff


# Func For Graph loader and Basic Graph Operations:

def classify_turn(turn_angle: float) -> str:
    """Classifies the turn based on its angle."""

    if -45 <= turn_angle <= 45:
        return "straight"
    elif 45 < turn_angle <= 135:
        return "right"
    elif -135 <= turn_angle < -45:
        return "left"
    else:
        return "u_turn"
    

def load_graph(filepath: str = "data/demo_graph.pkl"):
    """Opens data/demo_graph.pkl and Loads the pre-saved road graph into RAM."""
    with open(filepath, "rb") as f:
        return pickle.load(f)


def get_node_coords(G, node_id: int) -> tuple[float, float]:
    """Returns the (lat, lng) coordinates of a node in the graph."""
    # remember that like each node had x ,y , streen_count attribute here we are using x & y
    node = G.nodes[node_id]
    return (float(node["y"]), float(node["x"])) # here i used float to prevent numpy.float64 error when FastAPI converts to JSON



def snap_landmark(G, lat: float, lng: float) -> int:
    """Finds the closest road intersection (node) to a landmark pin."""
    # OSMnx always takes X=longitude, Y=latitude
    nearest_node = ox.distance.nearest_nodes(G, X=lng, Y=lat)
    # pay attention that OSMnx uses Cartesian math (X = longitude, Y = latitude), which is the opposite of Google Maps' (lat, lng)
    return int(nearest_node)


_DIST_CACHE: dict[tuple[int, int, int], float] = {}

def road_distance(G, node_a: int, node_b: int) -> float:
    if node_a == node_b:
        return 0.0
    cache_key = (id(G), node_a, node_b)
    if cache_key in _DIST_CACHE:
        return _DIST_CACHE[cache_key]
    try:
        dist = float(nx.shortest_path_length(G, node_a, node_b, weight="length"))
    except nx.NetworkXNoPath:
        dist = float("inf")
    _DIST_CACHE[cache_key] = dist
    return dist


#  IMP FUNC : FOR DIRECTIONALLY AWARE START SNAP

def snap_start(G, lat: float, lng: float, heading: float) -> dict:
    """
    Snaps the user's starting GPS + facing direction (heading) now basically what is does is to 
    figure which direction are you heading by first finding the nearest road segment to your gps 
    now say if 2 way street then we but both direction in candidates and use angle_btw to find 
    the correct direction and return the edge u,v,key and bearing of that edge which is used in next step to find the turn angle and classify the turn
    """
    u, v, key = ox.distance.nearest_edges(G, X=lng, Y=lat)

    # see both directions on this road segment: (u ->v) and (v ->u)
    candidates = []
    #the forward edge 
    fwd_data = G[u][v][key]
    if fwd_data.get("bearing") is not None:
        candidates.append({
            "u": int(u),
            "v": int(v),
            "key": int(key),
            "bearing": float(fwd_data["bearing"]),
        })

    # ALL reverse edges (v -> u),
    if G.has_edge(v, u):
        for rev_key, rev_data in G[v][u].items():
            if rev_data.get("bearing") is not None:
                candidates.append({
                    "u": int(v),
                    "v": int(u),
                    "key": int(rev_key),
                    "bearing": float(rev_data["bearing"]),
                })

    # for safety in case if the nearest edge was a self-loop with no bearing
    if not candidates:
        return {
            "u": int(u),
            "v": int(v),
            "key": int(key),
            "bearing": float(heading),
        }

    # Pick whichever direction aligns closest to the user's compass heading
    best_edge = min(candidates, key=lambda c: angle_btw(heading, c["bearing"]))

    # in case  if the snapped edge is more than 45° off from the user's heading,
    # so we have check all outgoing roads from both endpoints (u and v) and pick the best match.
    if angle_btw(best_edge["bearing"], heading) > 45.0:
        best_diff = angle_btw(best_edge["bearing"], heading)

        for node in (best_edge["u"], best_edge["v"]):
            for u, v, key, data in G.out_edges(node, keys=True, data=True):
                raw_bearing = data.get("bearing")
                if raw_bearing is None:
                    continue
                diff = angle_btw(float(raw_bearing), heading)
                if diff < best_diff:
                    best_diff = diff
                    best_edge = {
                        "u": int(u),
                        "v": int(v),
                        "key": int(key),
                        "bearing": float(raw_bearing),
                    }

    return best_edge


# IMP FUNC : FOR TURN COUNTING AND WALKING ALONG THE ROAD:

def get_nth_turn(
    G,
    start_edge: dict,
    action: str,
    turn_count: int = 1,
    max_steps: int = 25, # safety limit in case to avoid infinte loops or like if soeone says to take left turn but road is straight fro 10 km like that.
    max_dist_m: float = 1500.0,
) -> list[dict]:
    """
    Walks straight along the road from `start_edge` so basically you start from end of the start edge and counts real left/right turns.
    Returns candidates for `turn_count` as well as `turn_count - 1` and `turn_count + 1` in case the speaker slightly miscounted.
    """
    action_lower = action.lower()
    if "left" in action_lower:
        target_dir = "left"
    elif "right" in action_lower:
        target_dir = "right"
    else:
        return []

    prev_node = start_edge["u"]
    current_node = start_edge["v"]
    current_bearing = start_edge["bearing"]
    first_edge_len = G[prev_node][current_node][start_edge["key"]].get("length", 0.0)
    distance_walked = float(first_edge_len)
    # a bit inaccurate say if a person is in mid of road why add full len of road but :
    #  Human directions ("go 200 meters") are already rough estimates with ±50m–100m error,
    #  and city blocks are short also adding complex math for small gain not worth it here .

    visited = {prev_node, current_node}
    turns_found = 0
    candidates = []

    for _ in range(max_steps):
        if distance_walked > max_dist_m:
            break

        # Look at every road leaving this intersection
        best_turn_edge = None
        best_turn_diff = 999.0

        best_straight_edge = None
        best_straight_diff = 999.0

        for _, next_node, next_key, edge_data in G.out_edges(current_node, keys=True, data=True):
            if next_node == prev_node:
                continue

            raw_bearing = edge_data.get("bearing")
            if raw_bearing is None:
                continue

            next_bearing = float(raw_bearing)
            turn_angle = get_turn_angle(current_bearing, next_bearing)
            direction = classify_turn(turn_angle)

            # Now i want to check 2 things here :
            # 1.) which edge best maches the target direction (if i want take turn here )
            # 2.) which edge is straighest (for continuing along the road)

            if direction == target_dir:
                ideal_angle = -90.0 if target_dir == "left" else 90.0
                if abs(turn_angle - ideal_angle) < best_turn_diff:
                    best_turn_diff = abs(turn_angle - ideal_angle)
                    best_turn_edge = (next_node, next_key, next_bearing)

            if direction == "straight" and abs(turn_angle) < best_straight_diff:
                best_straight_diff = abs(turn_angle)
                best_straight_edge = (next_node, next_key, next_bearing, float(edge_data.get("length", 0.0)))

        if best_turn_edge is not None:
            turns_found += 1
            next_node, next_key, next_bearing = best_turn_edge

            if turn_count - 1 <= turns_found <= turn_count + 1:
            # i have put a soft buffer of ±1 turn to account for human error in counting turns,
            #  so we return candidates for turn_count - 1, turn_count, and turn_count + 1
                candidates.append({
                    "node": int(current_node),
                    "edge": {
                        "u": int(current_node),
                        "v": int(next_node),
                        "key": int(next_key),
                        "bearing": float(next_bearing),
                    },
                    "bearing": float(next_bearing),
                    "turn_index": int(turns_found),
                    "distance_m": round(distance_walked, 1),
                })

            # break once we've grabbed the +1 backup turn
            if turns_found >= turn_count + 1:
                break

        # forward to the next intersection along the straight road
        if best_straight_edge is None:
            break

        next_node, next_key, next_bearing, st_seg_len = best_straight_edge
        if next_node in visited:
            break  # roundabout / cycle guard

        visited.add(next_node)
        prev_node = current_node
        current_node = next_node
        current_bearing = next_bearing
        distance_walked += st_seg_len

    return candidates


# IMP FUNC : TO WALK STRAIGHT :

def walk_straight(
    G,
    start_edge: dict,
    distance_m: float,
    max_steps: int = 25,
) -> list[dict]:
    """
    Walks straight along the road from `start_edge` and returns candidate
    intersections within a human-error buffer around `distance_m`.
    """
    prev_node = start_edge["u"]
    current_node = start_edge["v"]
    current_key = start_edge["key"]
    current_bearing = start_edge["bearing"]

    first_edge_len = G[prev_node][current_node][current_key].get("length", 0.0)
    distance_walked = float(first_edge_len)
    visited = {prev_node, current_node}

    buffer_m = max(100.0, 0.25 * distance_m)
    min_dist = distance_m - buffer_m
    max_dist = distance_m + buffer_m

    candidates = []
    closest_state = None
    closest_err = float("inf")

    for _ in range(max_steps):
        state = {
            "node": int(current_node),
            "edge": {
                "u": int(prev_node),
                "v": int(current_node),
                "key": int(current_key),
                "bearing": float(current_bearing),
            },
            "bearing": float(current_bearing),
            "distance_m": round(distance_walked, 1),
        }

        # Track the single closest node as a fallback (in case a huge block jumps over the buffer)
        err = abs(distance_m - distance_walked)
        if err < closest_err:
            closest_err = err
            closest_state = state

        if min_dist <= distance_walked <= max_dist:
            candidates.append(state)

        if distance_walked > max_dist:
            break

        best_straight_edge = None
        best_straight_diff = 999.0

        for _, next_node, next_key, edge_data in G.out_edges(current_node, keys=True, data=True):
            if next_node == prev_node:
                continue

            raw_bearing = edge_data.get("bearing")
            if raw_bearing is None:
                continue

            next_bearing = float(raw_bearing)
            turn_angle = get_turn_angle(current_bearing, next_bearing)
            direction = classify_turn(turn_angle)

            if direction == "straight" and abs(turn_angle) < best_straight_diff:
                best_straight_diff = abs(turn_angle)
                best_straight_edge = (
                    next_node,
                    next_key,
                    next_bearing,
                    float(edge_data.get("length", 0.0)),
                )

        if best_straight_edge is None:
            break

        next_node, next_key, next_bearing, st_seg_len = best_straight_edge
        if next_node in visited:
            break  # roundabout / cycle guard

        visited.add(next_node)
        prev_node = current_node
        current_node = next_node
        current_key = next_key
        current_bearing = next_bearing
        distance_walked += st_seg_len

    # If no intersection fell inside the buffer, return the single closest one
    if not candidates and closest_state is not None:
        candidates.append(closest_state)

    return candidates



