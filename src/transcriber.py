import os
import boto3
import osmnx as ox
from botocore.exceptions import ClientError
from itertools import chain
from wordfreq import top_n_list

ENGLISH_WORDS = set(top_n_list("en", 5000))
anchor_tags = {
    "amenity": [
        "school",
        "college",
        "university",
        "place_of_worship",
        "hospital",
        "marketplace",
        "bus_station",
    ],
    "tourism": ["attraction", "museum", "monument", "zoo"],
    "historic": ["monument", "memorial", "fort", "palace"],
    "leisure": ["park", "stadium"],
    "railway": ["station", "subway_entrance"],
    "shop": ["mall"],
    "place": ["square"],
    "highway": ["bus_stop", "traffic_signals"],
}


def transcribe(
    audio_bytes: bytes,
    lat: float,
    lng: float,
    language_code: str = "en-IN",
    dist: int = 2000,
) -> dict:
    aws_region = os.getenv("AWS_REGION", "us-east-1")
    base_lang = language_code.split("-")[0]  # "en-IN" -> "en", "hi-IN" -> "hi"

    client = boto3.client("transcribe", region_name=aws_region)
    landmarks = gen_custom_vocab(lat, lng, dist)[:100]  # AWS inline limit is 100 phrases

    kwargs = {
        "Media": {"MediaBytes": audio_bytes},
        "Language": base_lang,
    }
    if landmarks:
        kwargs["VocabularySettings"] = [
            {
                "Language": base_lang,
                "Phrases": [{"Text": phrase} for phrase in landmarks],
            }
        ]

    try:
        response = client.transcribe_audio(**kwargs)
        transcript = response["TranscriptResponse"]["Results"]["Transcript"]
        detected_lang = response["TranscriptResponse"]["Metadata"].get(
            "LanguageCode", base_lang
        )
        return {
            "transcript": transcript,
            "lang": detected_lang,
        }
    except ClientError as e:
        raise RuntimeError(f"Transcription failed: {e.response['Error']['Message']}")


def gen_custom_vocab(lat: float, lng: float, dist: int = 2000, anchor_tags=anchor_tags):
    try:
        nearby_features = ox.features_from_point((lat, lng), tags=anchor_tags, dist=dist)
        if nearby_features.empty or "name" not in nearby_features.columns:
            return []
        raw_names = nearby_features["name"].dropna().astype(str)
        words = chain.from_iterable(name.lower().split() for name in raw_names)
        landmarks = sorted(
            {w for w in words if not w.isdigit() and len(w) > 2 and w not in ENGLISH_WORDS}
        )
        return landmarks
    except Exception:
        return []
