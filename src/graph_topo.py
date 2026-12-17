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


def road_distance(G, node_a: int, node_b: int) -> float:
    """Returns true driving distance in meters using Dijkstra's algorithm."""
    try:

        dist = nx.shortest_path_length(G, node_a, node_b, weight="length")
        return float(dist)
    except nx.NetworkXNoPath:
        # One-way streets or disconnected roads -> return infinity instead of crashing server
        return float("inf")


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
    if G.has_edge(u, v, key):
        candidates.append({
            "u": int(u),
            "v": int(v),
            "key": int(key),
            "bearing": float(G[u][v][key]["bearing"]),
        })
    if G.has_edge(v, u, 0):
        candidates.append({
            "u": int(v),
            "v": int(u),
            "key": 0,
            "bearing": float(G[v][u][0]["bearing"]),
        })

    # now just pick whichever direction is closest to the user's compass heading
    best_edge = min(candidates, key=lambda edge: angle_btw(edge["bearing"], heading))
    return best_edge


# IMP FUNC : FOR TURN COUNTING AND WALKING ALONG THE ROAD:

def get_nth_turn(
    G,
    start_edge: dict,
    action: str,
    turn_count: int = 1,
    max_steps: int = 25, # safety limit in case to avoid infinte loops or like if soeone says to take left turn but road is straight fro 10 km like that.
) -> list[dict]:
    """
    Walks straight along the road from `start_edge` so basically you start from end of the start edge and counts real left/right turns.
    Returns candidates for `turn_count` as well as `turn_count - 1` and `turn_count + 1` in case the speaker slightly miscounted.
    """
    target_dir = "left" if "left" in action.lower() else "right"

    prev_node = start_edge["u"]
    current_node = start_edge["v"]
    current_bearing = start_edge["bearing"]
    first_edge_len = G[prev_node][current_node][start_edge["key"]].get("length", 0.0)
    distance_walked = float(first_edge_len) 
    # a bit inaccurate say if a person is in mid of road why add full len of road but :
    #  Human directions ("go 200 meters") are already rough estimates with ±50m–100m error,
    #  and city blocks are short also adding complex math for small gain not worth it here .

    visited = {prev_node}
    turns_found = 0
    candidates = []

    for _ in range(max_steps):
        if current_node in visited:
            break
        visited.add(current_node)

        # Look at every road leaving this intersection
        best_turn_edge = None
        best_turn_diff = 999.0

        best_straight_edge = None
        best_straight_diff = 999.0

        for _, next_node, next_key, edge_data in G.out_edges(current_node, keys=True, data=True):
            if next_node == prev_node:
                continue  

            next_bearing = float(edge_data.get("bearing", current_bearing))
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

            if abs(turn_angle) < 60 and abs(turn_angle) < best_straight_diff:
                best_straight_diff = abs(turn_angle)
                best_straight_edge = (next_node, next_key, next_bearing, float(edge_data.get("length", 0.0)))

        if best_turn_edge is not None:
            turns_found += 1
            next_node, next_key, next_bearing = best_turn_edge

            if turn_count - 1 <= turns_found <= turn_count + 1:
            # i have put a soft buffer of ±1 turn to account for human error in counting turns, so we return candidates for turn_count - 1, turn_count, and turn_count + 1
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
        prev_node = current_node
        current_node = next_node
        current_bearing = next_bearing
        distance_walked += st_seg_len

    return candidates






