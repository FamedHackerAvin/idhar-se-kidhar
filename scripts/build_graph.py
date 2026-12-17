import os
import pickle
import osmnx as ox

os.makedirs("data", exist_ok=True)

# Sector 22, Chandigarh (2 km radius)
CENTER_LAT = 30.7333
CENTER_LNG = 76.7794

print("Downloading road graph from OpenStreetMap...")
G = ox.graph_from_point((CENTER_LAT, CENTER_LNG), dist=2000, network_type="drive")
G = ox.bearing.add_edge_bearings(G)

output_path = "data/demo_graph.pkl"
with open(output_path, "wb") as f:
    pickle.dump(G, f)

print(f"Done! Saved {len(G.nodes)} nodes and {len(G.edges)} edges to {output_path}")
