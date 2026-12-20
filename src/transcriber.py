import os
import time
import uuid
import urllib.request
import json
import boto3

AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
S3_BUCKET = os.getenv("TRANSCRIBE_S3_BUCKET", "")


def transcribe(audio_bytes: bytes, media_format: str = "webm", language_code: str = "en-IN") -> str:
    if not S3_BUCKET:
        raise ValueError("Set TRANSCRIBE_S3_BUCKET in your environment for AWS Transcribe.")

    job_name = f"idhar-se-kidhar-{uuid.uuid4().hex[:10]}"
    s3_key = f"audio/{job_name}.{media_format}"

    s3 = boto3.client("s3", region_name=AWS_REGION)
    transcribe_client = boto3.client("transcribe", region_name=AWS_REGION)

    s3.put_object(Bucket=S3_BUCKET, Key=s3_key, Body=audio_bytes)
    media_uri = f"s3://{S3_BUCKET}/{s3_key}"

    try:
        transcribe_client.start_transcription_job(
            TranscriptionJobName=job_name,
            Media={"MediaFileUri": media_uri},
            MediaFormat=media_format,
            LanguageCode=language_code,
        )

        while True:
            status = transcribe_client.get_transcription_job(TranscriptionJobName=job_name)
            job = status["TranscriptionJob"]
            state = job["TranscriptionJobStatus"]
            if state == "COMPLETED":
                transcript_url = job["Transcript"]["TranscriptFileUri"]
                with urllib.request.urlopen(transcript_url) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return data["results"]["transcripts"][0]["transcript"]
            if state == "FAILED":
                raise RuntimeError(f"Transcribe job failed: {job.get('FailureReason')}")
            time.sleep(1.5)
    finally:
        s3.delete_object(Bucket=S3_BUCKET, Key=s3_key)