import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.graph_topo import (
    load_graph,
    snap_start,
    snap_landmark,
    road_distance,
    get_nth_turn,
    get_node_coords,
)

G = load_graph("data/demo_graph.pkl")
print("Graph loaded successfully!\n")

# 1. Get user input (press Enter to use Sector 22 defaults)
lat = float(input("Start latitude  [30.7333]: ") or 30.7333)
lng = float(input("Start longitude [76.7794]: ") or 76.7794)
heading = float(input("Compass heading 0=N, 90=E, 180=S, 270=W [0]: ") or 0)
action = input("Turn direction (left/right) [left]: ") or "left"
turn_count = int(input("Which turn number? (1, 2, 3...) [2]: ") or 2)

# 2. Test snap_start
start_edge = snap_start(G, lat, lng, heading)
start_coords = get_node_coords(G, start_edge["u"])
print("\n--- 1. snap_start ---")
print("Snapped edge:", start_edge)
print(f"Start map link: https://www.google.com/maps?q={start_coords[0]},{start_coords[1]}")

# 3. Test get_nth_turn
turns = get_nth_turn(G, start_edge, action=action, turn_count=turn_count)
print(f"\n--- 2. get_nth_turn ({turn_count} {action}) ---")
if not turns:
    print("No turns found in that direction (might have hit a dead end or map edge).")
for t in turns:
    c = get_node_coords(G, t["node"])
    print(f"  Turn #{t['turn_index']} | {t['distance_m']}m | new bearing {t['bearing']:.1f}°")
    print(f"    Map link: https://www.google.com/maps?q={c[0]},{c[1]}")

# 4. Test snap_landmark + road_distance (using a nearby point ~400m away)
poi_lat = lat + 0.003
poi_lng = lng + 0.003
poi_node = snap_landmark(G, poi_lat, poi_lng)
dist = road_distance(G, start_edge["v"], poi_node)
print("\n--- 3. snap_landmark & road_distance ---")
print(f"Snapped landmark node: {poi_node}")
print(f"Driving distance from start to landmark: {dist:.1f} meters")

# 5. Quick check: non-turn guard & Dijkstra cache
assert get_nth_turn(G, start_edge, action="straight") == [], "Non-turn guard failed!"
dist_cached = road_distance(G, start_edge["v"], poi_node)
assert dist_cached == dist, "Cache mismatch!"
print("All edge-case & cache checks passed!")