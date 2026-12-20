# Idhar Se Kidhar — English & Hindi Spoken Route Finder

Most navigation apps expect you to type an exact address or business name into a search bar. **In India, people rarely give directions that way.** Instead, someone standing on the street tells you:

> *"Yahan se seedha jao, pehle chowk se right le lo, phir Shiv Mandir ke just pehle ruk jana."*

Standard maps can't parse that—they don't understand relative turns, Hinglish self-corrections, or informal local landmarks. **Idhar Se Kidhar** turns spoken English, Hindi, or Hinglish directions directly into a matched route on a real road network, starting from your GPS location and compass heading.

![Pipeline Overview](assets/pipeline.png)

---

## How It Works

### 1. Speech-to-Text with Local Landmark Vocabulary (`src/transcriber.py`)
Generic speech-to-text models frequently mishear local Indian landmark names (like *"Shiv Mandir"*, *"Sector 17"*, or *"Udyog Path"*).

Before transcribing the user's audio with **Amazon Transcribe**, the backend uses the user's GPS coordinates to fetch nearby schools, hospitals, temples, parks, malls, and bus stops from OpenStreetMap, strips out common English words, and passes those local names as an inline **custom vocabulary**. This biases the transcription toward places that actually exist around the user.

### 2. Spoken Hinglish to Structured JSON (`src/nlp_parser.py`)
Spoken directions are messy—people mix Hindi and English, use relative phrasing (*"doosri gali"*, *"mandir ke saamne"*), and correct themselves mid-sentence (*"left... nahi, right le lo"*).

We pass the transcript to **Amazon Bedrock (Nova Lite)** via the Converse API with structured tool-calling. It strips out self-corrections, transliterates Hindi landmarks into Roman script, and outputs an ordered JSON list of navigation steps:

* `action`: `straight`, `turn_left`, `turn_right`, `u_turn`, or `arrive`
* `turn_count`: counted intersections or turns (e.g., `"pehle chowk"` → `1`, `"doosri gali"` → `2`)
* `distance_m`: explicit distance in meters, if spoken
* `search_query` & `relation`: the landmark name and position relative to it (`before`, `at`, `after`, `opposite`)
* `is_visual_hint`: flags informal cues not listed on maps (e.g., `"peela gate"`, `"bada ped"`) so the solver doesn't penalize missing map POIs

### 3. Road Network & Compass Bearings (`src/graph_topo.py`)
You can't match turn-by-turn directions on a flat map image—you need a mathematical road graph.

Using **OSMnx** and **NetworkX**, we pull the local drive or walk road network around the user's starting point and compute the exact compass bearing (angle) of every road segment. This lets the solver know which outgoing road at any intersection counts as *straight*, *left*, *right*, or a *U-turn* relative to the direction the user is currently facing.

### 4. Beam Search Route Solver (`src/route_solver.py`)
Starting from the user's GPS pin and compass heading, the solver walks through the road graph step by step using **Beam Search**.

At each parsed instruction, it explores candidate paths and scores them with a penalty based on:
* How closely the turn angle matches the spoken direction
* How closely the road distance matches any spoken distance
* Whether the referenced OpenStreetMap landmark actually exists near that segment

High-penalty paths are pruned at every step, and the lowest-penalty path is returned as the **Best Matched Route** alongside alternative candidates and confidence scores.

### 5. Web Interface & Deployment (`server.py`, `static/index.html`)
The **FastAPI** backend caches local road graphs and landmark lookups in memory for fast repeat queries, and serves an interactive **Leaflet.js** map UI where users can set their GPS pin, adjust their compass heading, switch between Drive/Walk modes, and inspect the matched route. The application is deployed live on **AWS EC2**.

---

## Project Structure

```text
idhar-se-kidhar/
├── server.py               # FastAPI app, OSMnx caching, /api/route & /api/transcribe
├── static/
│   └── index.html          # Leaflet.js map UI, GPS & compass controls
├── src/
│   ├── transcriber.py      # Amazon Transcribe + dynamic OSM custom vocabulary
│   ├── nlp_parser.py       # Amazon Bedrock (Nova Lite) structured JSON parser
│   ├── graph_topo.py       # Road network topology & intersection bearing logic
│   ├── route_solver.py     # Beam Search path matching & landmark penalty scoring
│   └── schema.py           # Pydantic models for DirectionStep and POI
└── requirements.txt

## Data Attribution & License
Road network and map data © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, available under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/).
