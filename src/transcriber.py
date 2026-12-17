import boto3
import time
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


def transcribe(lat: float, log: float, dist: int = 2000):
    AWS_REGION = "ap-south-1"
    LANGUAGE_CODE = (
        "en-IN"  # If IdentifyLanguage is False and IdentifyMultipleLanguages is False
    )

    job_name = "transcribe_job" + str(time.time())

    session = boto3.Session(profile_name="default", region_name=AWS_REGION)
    client = session.client("transcribe")
    landmarks = gen_custom_vocab(lat, log, dist)[:100]
    try:
        with open("audio.wav", "rb") as audio:
            audio_bytes = audio.read()
        response = client.transcribe_audio(
            Media={"MediaBytes": audio_bytes},
            Language="en",
            VocabularySettings=[
                {"Language": "en", "Text": [{"Phrase": i} for i in landmarks]}
            ],
        )
        transcript = response[
            "TranscriptResponse"
        ][
            "Results"
        ][
            "Transcript"
        ]  # TranscriptResponse dict: {"TranscriptResponse": {"Results": {"Transcript": "Hello world.", "Items": [...]},        "Metadata": {"LanguageCode": "en", "MediaFormat": "wav"},}}
        return {
            job_name: transcript,
            "Lang": response["TranscriptResponse"]["Metadata"]["LanguageCode"],
        }
    except ClientError as e:
        print(f"Transcription failed:{e.response['Error']['Code']}")


def gen_custom_vocab(lat, log, dist, anchor_tags=anchor_tags):
    nearby_features = ox.features_from_point((lat, log), tags=anchor_tags, dist=dist)
    if "name" not in nearby_features.columns:
        return []
    raw_names = nearby_features["name"].dropna().astype(str)
    words = chain.from_iterable(name.lower().split() for name in raw_names)
    landmarks = sorted(
        {w for w in words if not w.isdigit() and len(w) > 2 and w not in ENGLISH_WORDS}
    )
    return landmarks
