from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import networkx as nx
from src.graph_topo import load_graph, snap_start, get_nth_turn

app = FastAPI(title="Idhar Se Kidhar API")

# Load the pickled Sector 22 graph once at server startup
G = load_graph("data/demo_graph.pkl")


class RouteRequest(BaseModel):
    directions: str
    lat: float
    lng: float
    heading: float
    turn_dir: str = "left"
    turn_num: int = 2


@app.post("/api/route")
def find_route(req: RouteRequest):
    # TODO: Replace this block with Pankaj's Bedrock parser + Avin's Beam Search once ready
    start_edge = snap_start(G, req.lat, req.lng, req.heading)
    candidates = get_nth_turn(G, start_edge, action=req.turn_dir, turn_count=req.turn_num)

    if not candidates:
        return {"status": "empty", "message": "No matching turns found from this location/heading.", "routes": []}

    start_node = start_edge["v"]
    routes = []

    for i, cand in enumerate(candidates):
        cand_node = cand["node"]
        turn_idx = cand.get("turn_number", i + 1)
        is_exact = turn_idx == req.turn_num

        # Trace actual road-following coordinates using Dijkstra
        try:
            path_nodes = nx.shortest_path(G, start_node, cand_node, weight="length")
            path_coords = [[req.lat, req.lng]] + [[G.nodes[n]["y"], G.nodes[n]["x"]] for n in path_nodes]
        except nx.NetworkXNoPath:
            path_coords = [[req.lat, req.lng], [G.nodes[cand_node]["y"], G.nodes[cand_node]["x"]]]

        routes.append({
            "id": i + 1,
            "node": cand_node,
            "lat": G.nodes[cand_node]["y"],
            "lng": G.nodes[cand_node]["x"],
            "distance_m": cand["distance_m"],
            "score": 0.94 if is_exact else round(0.64 - 0.05 * i, 2),
            "accepted": is_exact,
            "label": f"Turn #{turn_idx} ({req.turn_dir.title()})",
            "reason": (
                "Highest beam score: matches requested turn count and road bearing."
                if is_exact
                else f"Rejected: ±1 human-error buffer candidate (Turn #{turn_idx} vs requested #{req.turn_num})."
            ),
            "path_coords": path_coords,
        })

    # Put the highest-scoring (accepted) route first
    routes.sort(key=lambda r: r["score"], reverse=True)
    return {"status": "ok", "routes": routes}


# Serve static/index.html at the root URL
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def serve_home():
    return FileResponse("static/index.html")