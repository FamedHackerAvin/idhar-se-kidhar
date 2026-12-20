import os
from typing import Literal
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import osmnx as ox

import src.graph_topo as gt
from src.schema import POI
from src.nlp_parser import parse_directions_from_text
from src.route_solver import solve_route
from src.transcriber import transcribe

app = FastAPI(title="Idhar Se Kidhar")

# Serve static/index.html
app.mount("/static", StaticFiles(directory="static"), name="static")

# In-memory caches keyed by rounded (lat, lng, mode/radius)
_graph_cache = {}
_places_cache = {}


def get_graph(lat: float, lng: float, mode: str = "drive", dist: int = 1500):
    key = (round(lat, 2), round(lng, 2), mode)
    if key not in _graph_cache:
        G = ox.graph_from_point((lat, lng), dist=dist, network_type=mode)
        G = ox.bearing.add_edge_bearings(G)
        _graph_cache[key] = G
    return _graph_cache[key]


def find_places_osm(lat: float, lng: float, query: str, radius: int = 1000) -> list[POI]:
    """Cached OSMnx landmark lookup by name substring."""
    try:
        key = (round(lat, 2), round(lng, 2), radius)
        if key not in _places_cache:
            _places_cache[key] = ox.features_from_point(
                (lat, lng), tags={"name": True}, dist=radius
            )

        gdf = _places_cache[key]
        if gdf.empty or "name" not in gdf.columns:
            return []

        q = query.strip().lower()
        matches = gdf[gdf["name"].fillna("").str.lower().str.contains(q, regex=False)]

        pois = []
        for _, row in matches.head(5).iterrows():
            geom = row.geometry
            pt = geom if geom.geom_type == "Point" else geom.centroid
            pois.append(POI(name=str(row["name"]), lat=float(pt.y), lng=float(pt.x)))
        return pois
    except Exception:
        return []


class RouteRequest(BaseModel):
    lat: float
    lng: float
    heading: float = 0.0
    directions: str
    mode: Literal["drive", "walk"] = "drive"


@app.get("/")
def serve_home():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/route")
def compute_route(req: RouteRequest):
    if not req.directions.strip():
        raise HTTPException(status_code=400, detail="Directions text is empty.")

    try:
        steps = parse_directions_from_text(req.directions)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"NLP parser failed: {e}")

    try:
        G = get_graph(req.lat, req.lng, mode=req.mode)
        solutions = solve_route(G, req.lat, req.lng, req.heading, steps, find_places_osm)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Route solver failed: {e}")

    if not solutions:
        return {
            "status": "empty",
            "message": "No matching routes found.",
            "parsed_steps": [s.model_dump() for s in steps],
            "routes": [],
        }

    routes = []
    for idx, sol in enumerate(solutions):
        if not sol.verified_waypoints:
            continue
        confidence = round(max(0.1, 1.0 / (1.0 + sol.score / 100.0)), 2)
        path_coords = [[pt.lat, pt.lng] for pt in sol.verified_waypoints]
        end_pt = sol.verified_waypoints[-1]

        routes.append({
            "label": "Best Matched Route" if idx == 0 else f"Candidate #{idx + 1}",
            "accepted": idx == 0,
            "score": confidence,
            "distance_m": sol.road_distance_m,
            "lat": end_pt.lat,
            "lng": end_pt.lng,
            "path_coords": path_coords,
            "reason": (
                f"Lowest beam penalty ({sol.score:.1f}) across {len(steps)} parsed steps."
                if idx == 0
                else f"Rejected: higher beam penalty ({sol.score:.1f}) than top candidate."
            ),
        })

    return {
        "status": "ok",
        "parsed_steps": [s.model_dump() for s in steps],
        "routes": routes,
    }


@app.post("/api/transcribe")
async def transcribe_audio(
    audio: UploadFile = File(...),
    lang: str = Form("en-IN"),
    lat: float = Form(30.7333),
    lng: float = Form(76.7794),
):
    audio_bytes = await audio.read()
    try:
        result = transcribe(audio_bytes, lat=lat, lng=lng, language_code=lang)
        return {"status": "ok", **result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))