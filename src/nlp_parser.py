import json
import os
import boto3
from google import genai
from google.genai import types
from .schema import DirectionStep

PROVIDER = os.getenv("LLM_PROVIDER", "bedrock").lower()
REGION = os.getenv("AWS_REGION", "us-east-1")
BEDROCK_MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "amazon.nova-lite-v1:0")
GEMINI_MODEL_ID = os.getenv("GEMINI_MODEL_ID", "gemini-2.5-flash")

# Tells the LLM how to output the result as required by the beam search
SYSTEM_PROMPT = """
You convert spoken Hindi/Hinglish/English road directions into ordered steps.
Rules:
- Split the sentence into sequential steps starting at step = 1.
- Ignore self-corrections and keep only the final direction (e.g. "left... nahi right" -> turn_right).
- action must be one of: straight, turn_left, turn_right, u_turn, arrive. Use "arrive" for stopping.
- turn_count: positive integer for counted turns/roundabouts (e.g. "pehle chowk" -> 1, "doosri gali" -> 2). Omit if not counted; never output 0.
- relation: position relative to the landmark — before ("pehle"), at ("par"/"pe"/"se"), after ("baad"/"aage"), opposite ("saamne"). Omit if no landmark.
- search_query: the landmark mentioned. Omit if the step has no landmark.
- Always transliterate or translate search_query into English/Roman script (e.g. "शिव मंदिर" -> "Shiv Mandir"), even if the input is in Devanagari.
- distance_m: distance in meters only if explicitly spoken. Omit otherwise.
- is_visual_hint: true if the landmark is an informal visual cue not on Google Maps (e.g. "peela gate", "bada ped"), otherwise false.
"""

TOOL_CONFIG = {
    "tools": [
        {
            "toolSpec": {
                "name": "save_directions",
                "description": "Return the parsed ordered navigation steps.",
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {
                            "steps": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "step": {"type": "integer"},
                                        "action": {
                                            "type": "string",
                                            "enum": [
                                                "straight",
                                                "turn_left",
                                                "turn_right",
                                                "u_turn",
                                                "arrive",
                                            ],
                                        },
                                        "turn_count": {"type": "integer"},
                                        "search_query": {"type": "string"},
                                        "distance_m": {"type": "integer"},
                                        "relation": {
                                            "type": "string",
                                            "enum": [
                                                "before",
                                                "at",
                                                "after",
                                                "opposite",
                                            ],
                                        },
                                        "is_visual_hint": {"type": "boolean"},
                                    },
                                    "required": [
                                        "step",
                                        "action",
                                        "is_visual_hint",
                                    ],
                                },
                            }
                        },
                        "required": ["steps"],
                    }
                },
            }
        }
    ],
    "toolChoice": {"tool": {"name": "save_directions"}},
}

RESPONSE_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "step": {"type": "integer"},
                    "action": {
                        "type": "string",
                        "enum": [
                            "straight",
                            "turn_left",
                            "turn_right",
                            "u_turn",
                            "arrive",
                        ],
                    },
                    "turn_count": {"type": "integer"},
                    "search_query": {"type": "string"},
                    "distance_m": {"type": "integer"},
                    "relation": {
                        "type": "string",
                        "enum": ["before", "at", "after", "opposite"],
                    },
                    "is_visual_hint": {"type": "boolean"},
                },
                "required": ["step", "action", "is_visual_hint"],
            },
        }
    },
    "required": ["steps"],
}


def _parse_with_gemini(transcript: str) -> list[DirectionStep]:
    client = genai.Client()
    response = client.models.generate_content(
        model=GEMINI_MODEL_ID,
        contents=transcript,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.0,
            response_mime_type="application/json",
            response_json_schema=RESPONSE_JSON_SCHEMA,
        ),
    )
    payload = json.loads(response.text)
    raw_steps = payload.get("steps")
    if not raw_steps:
        raise ValueError("Gemini didn't return structured steps")
    return [DirectionStep(**item) for item in raw_steps]


def _parse_with_bedrock(transcript: str) -> list[DirectionStep]:
    client = boto3.client("bedrock-runtime", region_name=REGION)
    response = client.converse(
        modelId=BEDROCK_MODEL_ID,
        system=[{"text": SYSTEM_PROMPT}],
        messages=[{"role": "user", "content": [{"text": transcript}]}],
        inferenceConfig={"temperature": 0.0},
        toolConfig=TOOL_CONFIG,
    )

    raw_steps = None
    for block in response["output"]["message"]["content"]:
        if "toolUse" in block and block["toolUse"]["name"] == "save_directions":
            raw_steps = block["toolUse"]["input"]["steps"]
            break

    if raw_steps is None:
        raise ValueError("Bedrock didn't return structured steps")

    return [DirectionStep(**item) for item in raw_steps]


def parse_directions_from_text(transcript: str) -> list[DirectionStep]:
    if PROVIDER == "gemini":
        return _parse_with_gemini(transcript)
    return _parse_with_bedrock(transcript)


if __name__ == "__main__":
    sample_text = (
        "Yahan se seedha jao, pehle chowk se seedha nikalna, "
        "phir doosri gali se left le lo. Aage ek peela gate aayega, "
        "usse seedha jana, Shiv Mandir ke just pehle right lena, "
        "wahan medical ke saamne ruk jana."
    )
    steps = parse_directions_from_text(sample_text)
    for s in steps:
        print(s.model_dump_json())