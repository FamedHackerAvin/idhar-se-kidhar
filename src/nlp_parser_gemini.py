import json
import os
from .schema import DirectionStep

# Defaults to "gemini" now; switch to "bedrock" from terminal once AWS clears
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()

SYSTEM_PROMPT = """
You convert spoken Hindi/Hinglish/English road directions into ordered steps.
Rules:
- Split the sentence into sequential steps starting at step = 1.
- Ignore self-corrections and keep only the final direction (e.g. "left... nahi right" -> turn_right).
- action must be one of: straight, turn_left, turn_right, u_turn, arrive. Use "arrive" for stopping.
- turn_count: positive integer for counted turns/roundabouts (e.g. "pehle chowk" -> 1, "doosri gali" -> 2). Omit if not counted; never output 0.
- relation: position relative to the landmark — before ("pehle"), at ("par"/"pe"/"se"), after ("baad"/"aage"), opposite ("saamne"). Omit if no landmark.
- search_query: the landmark mentioned. Omit if the step has no landmark.
- distance_m: distance in meters only if explicitly spoken. Omit otherwise.
- is_visual_hint: true if the landmark is an informal visual cue not on Google Maps (e.g. "peela gate", "bada ped"), otherwise false.
"""

# Shared JSON schema used by BOTH Gemini and Bedrock
STEPS_SCHEMA = {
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


def _parse_with_gemini(transcript: str) -> list[dict]:
    from google import genai

    model_id = os.getenv("GEMINI_MODEL_ID", "gemini-4-hydrogen")
    # Automatically reads GEMINI_API_KEY from your terminal env
    client = genai.Client()

    interaction = client.interactions.create(
        model=model_id,
        system_instruction=SYSTEM_PROMPT,
        input=transcript,
        store=False,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": STEPS_SCHEMA,
        },
    )

    data = json.loads(interaction.output_text)
    return data["steps"]


def _parse_with_bedrock(transcript: str) -> list[dict]:
    import boto3

    region = os.getenv("AWS_REGION", "ap-southeast-2")
    model_id = os.getenv("BEDROCK_MODEL_ID", "amazon.nova-lite-v1:0")
    client = boto3.client("bedrock-runtime", region_name=region)

    tool_config = {
        "tools": [
            {
                "toolSpec": {
                    "name": "save_directions",
                    "description": "Return the parsed ordered navigation steps.",
                    "inputSchema": {"json": STEPS_SCHEMA},
                }
            }
        ],
        "toolChoice": {"tool": {"name": "save_directions"}},
    }

    response = client.converse(
        modelId=model_id,
        system=[{"text": SYSTEM_PROMPT}],
        messages=[{"role": "user", "content": [{"text": transcript}]}],
        inferenceConfig={"temperature": 0.0},
        toolConfig=tool_config,
    )

    for block in response["output"]["message"]["content"]:
        if "toolUse" in block and block["toolUse"]["name"] == "save_directions":
            return block["toolUse"]["input"]["steps"]

    raise ValueError("Bedrock did not return structured steps.")


def parse_directions_from_text(transcript: str) -> list[DirectionStep]:
    if LLM_PROVIDER == "gemini":
        raw_steps = _parse_with_gemini(transcript)
    elif LLM_PROVIDER == "bedrock":
        raw_steps = _parse_with_bedrock(transcript)
    else:
        raise ValueError(f"Unknown LLM_PROVIDER: {LLM_PROVIDER}")

    return [DirectionStep(**item) for item in raw_steps]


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
