import asyncio
import hashlib
import hmac
import json
import os
import tempfile
import urllib.parse
import uuid
import subprocess
from datetime import datetime
from typing import List, Optional, Union
import logging
import httpx
import pytz
import requests
from bson import ObjectId
from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from google.cloud import storage
from openai import AsyncOpenAI
from pydantic import BaseModel
from pymongo import MongoClient
from pathlib import Path


class AuthUser(BaseModel):
    email: str


class SummaryFeedbackRequest(BaseModel):
    feedback: str


class MeetingDetailsUpdateRequest(BaseModel):
    products_discussed: List[str] = []
    doctor_visited: str = ""


async def verify_firebase_token(request: Request) -> Optional[AuthUser]:
    """
    Placeholder auth dependency. Replace with real Firebase token verification.
    """
    email = request.headers.get("x-user-email")
    return AuthUser(email=email.lower()) if email else None


load_dotenv()
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "accounts_key.json"

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("acmeqa")

# Initialize FastAPI app
app = FastAPI(title="Fireflies Transcription API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost",
        "https://api.example.com",
        "https://api.example.com",
        "*",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ACMEQA_DB = os.getenv("ACMEQA_DB")
COLLECTION = os.getenv("COLLECTION")
# USER_COLLECTION = os.getenv("USER_COLLECTION")
# MINUTE_COLLECTION = os.getenv("MINUTE_COLLECTION")

# MongoDB Setup
user = urllib.parse.quote_plus("admin")
pw = urllib.parse.quote_plus("AcmeaiPharma@123")
mongo_uri = f"mongodb://{user}:{pw}@203.0.113.10:27017/?authSource=admin"
mongo_client = MongoClient(mongo_uri)
db = mongo_client[ACMEQA_DB]
collection = db[COLLECTION]
mr_collection = db["mr_records"]
# users_collection = db[USER_COLLECTION]
# minutes_collection = db[MINUTE_COLLECTION]
# feedback_collection = db["dev_feedback"]
# signals_collection = db["signals_collection"]

PRODUCTS_PATH = Path("acmeqa-endpoints/products.txt")

product_list= ["Alblock", "Captocare", "Captocare F", "Captocare RCP", "Captofact", "Epimax cream", "Epimax intense", "Episcale CN", "Episcale T", "Epibar", "Scarpull", "SKVIT20","Trulis"]

def load_products() -> List[str]:
    if not PRODUCTS_PATH.exists():
        return []
    return [line.strip() for line in PRODUCTS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]


PRODUCT_CATALOG = load_products()


def now_ist_str() -> str:
    """Return current time in IST formatted as YYYY-MM-DD HH:MM:SS"""
    ist_timezone = pytz.timezone("Asia/Kolkata")
    return datetime.now(ist_timezone).strftime("%Y-%m-%d %H:%M:%S")


def count_words_in_transcript(transcript: str) -> int:
    """
    Count the number of words in a transcript.
    Removes timestamps and speaker labels before counting.
    """
    import re

    cleaned = re.sub(r"\[\d+\.\d+s\]", "", transcript)
    cleaned = re.sub(r"Speaker \d+:", "", cleaned)
    words = [word.strip() for word in cleaned.split() if word.strip()]
    return len(words)


def is_na(value: Optional[Union[str, List[str]]]) -> bool:
    """
    Treat None / 'NA' (case-insensitive) / list containing only NA-like entries as missing.
    """
    if value is None:
        return False
    if isinstance(value, list):
        return all(is_na(v) for v in value if v is not None)
    return isinstance(value, str) and value.strip().lower() == "na"


def fetch_mr_record(mr_name: Optional[str]) -> Optional[dict]:
    if not mr_name:
        return None
    return mr_collection.find_one({"fieldforce_name": mr_name})


def clean_optional_list(value: Optional[List[str]]) -> Optional[List[str]]:
    """
    Normalize optional list inputs; if they are NA-like, return None.
    """
    if value is None:
        return None
    filtered = [v for v in value if v and not is_na(v)]
    return filtered or None


def strip_code_fences(content: str) -> str:
    """Remove leading/trailing markdown code fences if present."""
    if not content:
        return content
    trimmed = content.strip()
    if trimmed.startswith("```"):
        trimmed = trimmed.lstrip("`")
        # remove optional language tag
        trimmed = trimmed[trimmed.find("\n") + 1 :] if "\n" in trimmed else trimmed
    if trimmed.endswith("```"):
        trimmed = trimmed[: trimmed.rfind("```")]
    return trimmed.strip()


API_KEY = os.getenv("FIREFLIES_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DOMAIN_URL = os.getenv("DOMAIN_URL")
GCS_BUCKET_NAME = os.getenv("GCS_BUCKET_NAME")
GRAPHQL_ENDPOINT = "https://api.example.com/graphql"
SIGNED_URL_EXPIRY = 3600
MIN_UPLOAD_SIZE_BYTES = 50 * 1024  # Fireflies minimum payload size

# Initialize GCS client
storage_client = storage.Client()
bucket = storage_client.bucket(GCS_BUCKET_NAME)

openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)

WEBHOOK_SECRET = os.getenv("FIREFLIES_WEBHOOK_SECRET")


def ensure_minimum_size_for_fireflies(file_path: str, original_filename: str) -> tuple[str, str]:
    """
    Fireflies rejects audio smaller than 50KB. If an OGG is too small, transcode to WAV with a higher bitrate.
    Returns the (path, filename) to use for upload.
    """
    ext = os.path.splitext(original_filename.lower())[1]
    if ext != ".ogg":
        return file_path, original_filename

    if os.path.getsize(file_path) >= MIN_UPLOAD_SIZE_BYTES:
        return file_path, original_filename

    temp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    temp_out_path = temp_out.name
    temp_out.close()

    try:
        # Re-encode to a less-compressed format so payload exceeds Fireflies' minimum size
        result = subprocess.run(
          ["ffmpeg", "-y", "-i", file_path, "-ar", "44100", "-ac", "2", "-b:a", "192k", temp_out_path],
          check=True,
          stdout=subprocess.PIPE,
          stderr=subprocess.PIPE,
        )
        os.unlink(file_path)
        transcoded_name = os.path.basename(temp_out_path)
        return temp_out_path, transcoded_name
    except Exception as e:
        # Clean up and bubble up a clear message
        try:
            os.unlink(temp_out_path)
        except Exception:
            pass
        raise HTTPException(
            status_code=400,
            detail=f"Failed to transcode OGG audio to meet Fireflies size requirement: {str(e)}",
        )


@app.post("/webhook/fireflies")
async def fireflies_webhook(request: Request, x_hub_signature: str = Header(None)):
    """
    Webhook endpoint to receive notifications from Fireflies when transcription is complete
    """
    try:
        payload_bytes = await request.body()

        if x_hub_signature:
            computed_sig = hmac.new(
                WEBHOOK_SECRET.encode(),
                payload_bytes,
                hashlib.sha256,
            ).hexdigest()
            expected_signature = f"sha256={computed_sig}"
            if expected_signature != x_hub_signature:
                print("⚠️ Invalid webhook signature received")
                raise HTTPException(status_code=401, detail="Invalid webhook signature")
            print("✓ Webhook signature verified")
        else:
            print("⚠️ Warning: No signature provided in webhook request")

        payload = await request.json()
        print(f"📥 Received webhook from Fireflies: {payload}")

        meeting_id = payload.get("meetingId")
        event_type = payload.get("eventType")
        client_reference_id = payload.get("clientReferenceId")

        if not client_reference_id:
            print("⚠️ Webhook missing clientReferenceId")
            return {"status": "error", "message": "Missing clientReferenceId"}

        if not meeting_id:
            print("⚠️ Webhook missing meetingId")
            return {"status": "error", "message": "Missing meetingId"}

        if event_type != "Transcription completed":
            print(f"⚠️ Webhook received with event type: {event_type}")
            return {"status": "received", "message": f"Event type: {event_type}"}

        asyncio.create_task(process_completed_transcript(client_reference_id, meeting_id))

        return {
            "status": "success",
            "message": "Webhook received, processing started",
            "clientReferenceId": client_reference_id,
            "meetingId": meeting_id,
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error processing webhook: {str(e)}")
        return {"status": "error", "message": str(e)}


async def process_completed_transcript(mongo_id: str, transcript_id: str):
    """
    Process the completed transcript after receiving webhook notification
    """
    try:
        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        }

        query = """
        query Transcript($id: String!) {
          transcript(id: $id) {
            id
            title
            duration
            speakers {
              id
              name
            }
            analytics {
              speakers {
                speaker_id
                name
                duration
                word_count
                longest_monologue
                monologues_count
                duration_pct
                words_per_minute
              }
            }
            sentences {
              index
              text
              raw_text
              start_time
              end_time
              speaker_name
              speaker_id
            }
          }
        }
        """

        variables = {"id": transcript_id}
        payload = {"query": query, "variables": variables}

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(GRAPHQL_ENDPOINT, json=payload, headers=headers)

        if response.status_code != 200:
            raise Exception(f"Failed to fetch transcript: {response.text}")

        response_json = response.json()

        if "errors" in response_json:
            raise Exception(f"GraphQL errors: {response_json['errors']}")

        transcript_info = response_json["data"].get("transcript")

        formatted_time = now_ist_str()
        if not transcript_info or not transcript_info.get("sentences"):
            collection.update_one(
                {"_id": ObjectId(mongo_id)},
                {
                    "$set": {
                        "status": "Failed- Transcription Timeout",
                        "error": "Transcription taking longer than expected. Please check Fireflies dashboard.",
                        "updated_at": formatted_time,
                    }
                },
            )
            raise HTTPException(
                status_code=408,
                detail="Transcription taking longer than expected. Please check Fireflies dashboard.",
            )

        sentences = transcript_info["sentences"]
        duration = transcript_info.get("duration", 0)

        speaker_id_to_name = {}
        unique_speaker_ids = set()

        for sentence in sentences:
            speaker_id = sentence.get("speaker_id")
            if speaker_id is not None:
                unique_speaker_ids.add(speaker_id)

        for speaker_num, speaker_id in enumerate(sorted(unique_speaker_ids), 1):
            speaker_id_to_name[speaker_id] = f"Speaker {speaker_num}"

        for sentence in sentences:
            speaker_id = sentence.get("speaker_id")
            if speaker_id is not None and speaker_id in speaker_id_to_name:
                sentence["speaker_name"] = speaker_id_to_name[speaker_id]
            else:
                sentence["speaker_name"] = "Unknown Speaker"

        detailed_transcript = []
        for s in sentences:
            speaker = s.get("speaker_name", "Unknown")
            start_time = s.get("start_time", 0)
            text = s.get("text", "")
            detailed_transcript.append(f"[{start_time:.2f}s] {speaker}: {text}")

        detailed_text = "\n".join(detailed_transcript)
        full_transcript = " ".join([s.get("text", "") for s in sentences])

        word_count = count_words_in_transcript(detailed_text)
        logger.info("[process_completed_transcript] Transcript word count: %s", word_count)

        document = collection.find_one({"_id": ObjectId(mongo_id)})
        if not document:
            raise Exception(f"Document {mongo_id} not found in database")

        mr_record = fetch_mr_record(document.get("mr_name"))
        doctor_candidates = mr_record.get("doctor_list", []) if mr_record else []

        region_value = document.get("region")
        if (region_value is None or is_na(region_value)) and mr_record:
            region_value = mr_record.get("hq")

        product_names = document.get("product_name") or document.get("product_names")
        product_names = product_names if isinstance(product_names, list) else [product_names]
        product_names = [p for p in product_names if p and not is_na(p)]

        logger.info("[process_completed_transcript] Running LLM with %s words", word_count)
        llm_results = await process_transcript_with_llm(
            detailed_text,
            allowed_products=product_list,
            doctor_candidates=doctor_candidates,
            provided_products=product_names,
            provided_doctor=document.get("doctor_name"),
        )

        updated_fields = {
            "transcript_id": transcript_id,
            "duration_minutes": duration,
            "full_transcript": full_transcript,
            "detailed_transcript": detailed_transcript,
            "word_count": word_count,
            "summary": llm_results["summary"],
            "status": "Completed",
            "updated_at": formatted_time,
        }

        if region_value:
            updated_fields["region"] = region_value
        if llm_results.get("products"):
            updated_fields["product_name"] = llm_results["products"]
        if llm_results.get("doctor_name"):
            updated_fields["doctor_name"] = llm_results["doctor_name"]

        collection.update_one({"_id": ObjectId(mongo_id)}, {"$set": updated_fields})

        logger.info("[process_completed_transcript] Updated doc %s status Completed", mongo_id)

    except Exception as e:
        logger.exception("Error processing completed transcript")
        formatted_time = now_ist_str()
        collection.update_one(
            {"_id": ObjectId(mongo_id)},
            {
                "$set": {
                    "status": "Failed",
                    "error": str(e),
                    "updated_at": formatted_time,
                }
            },
        )


def blocking_transcription_process(
    temp_file_path: str,
    product_name: Optional[List[str]],
    region: Optional[str],
    mr_name: Optional[str],
    doctor_name: Optional[str],
    chemist_name: Optional[str],
    distributor_name: Optional[str],
    original_filename: str,
    mongo_id: str,
):
    """
    This function contains all the blocking I/O and CPU-intensive work.
    It will be run in a separate thread.
    """
    try:
        # Ensure Fireflies minimum size; if tiny OGG, transcode to WAV (much larger).
        upload_path, adjusted_filename = ensure_minimum_size_for_fireflies(temp_file_path, original_filename)
        if upload_path != temp_file_path:
            print("ℹ️ Small OGG detected; transcoded to WAV to exceed Fireflies 50KB minimum.")

        file_extension = os.path.splitext(adjusted_filename)[1] or ".mp3"
        gcs_object_name = f"uploads/{uuid.uuid4().hex}{file_extension}"
        blob = bucket.blob(gcs_object_name)

        blob.upload_from_filename(upload_path)
        print(f"✓ Uploaded to GCS: gs://{GCS_BUCKET_NAME}/{gcs_object_name}")

        os.unlink(upload_path)

        blob.make_public()
        public_url = blob.public_url
        print(f"✓ Blob is publicly accessible at: {public_url}")

        signed_url = blob.generate_signed_url(
            version="v4",
            expiration=SIGNED_URL_EXPIRY,
            method="GET",
        )
        print("✓ Generated signed URL")

        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        }

        upload_mutation = """
        mutation UploadAudio($input: AudioUploadInput!) {
          uploadAudio(input: $input) {
            success
            message
            title
          }
        }
        """
        product_label = ", ".join(product_name) if product_name else "Unnamed Product"
        unique_title = f"{product_label} - {mongo_id}"

        variables = {
            "input": {
                "url": signed_url,
                "title": unique_title,
                "client_reference_id": mongo_id,
                "webhook": f"{DOMAIN_URL}/webhook/fireflies",
            }
        }

        payload = {"query": upload_mutation, "variables": variables}
        resp = requests.post(GRAPHQL_ENDPOINT, json=payload, headers=headers)

        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail=f"Fireflies API error: {resp.text}")

        resp_json = resp.json()

        if "errors" in resp_json:
            raise HTTPException(status_code=400, detail=f"Fireflies upload error: {resp_json['errors']}")

        upload_result = resp_json["data"]["uploadAudio"]
        if not upload_result.get("success"):
            raise HTTPException(status_code=400, detail=f"Upload failed: {upload_result.get('message')}")

        print("✓ Audio uploaded to Fireflies successfully")
        print(f"✓ Webhook configured: {DOMAIN_URL}/webhook/fireflies")
        print(f"✓ Client Reference ID: {mongo_id}")

        formatted_time = now_ist_str()
        collection.update_one(
            {"_id": ObjectId(mongo_id)},
            {
                "$set": {
                    "gcs_uri": f"gs://{GCS_BUCKET_NAME}/{gcs_object_name}",
                    "public_url": public_url,
                    "signed_url": signed_url,
                    "status": "Transcribing",
                    "updated_at": formatted_time,
                    "uploaded_filename": adjusted_filename,
                    "region": region,
                    "mr_name": mr_name,
                    "doctor_name": doctor_name,
                    "chemist_name": chemist_name,
                    "distributor_name": distributor_name,
                }
            },
        )

        print(f"✓ Updated MongoDB document {mongo_id} with GCS info and status: Transcribing")
        print("✓ Waiting for webhook callback from Fireflies...")

    except Exception as e:
        try:
            formatted_time = now_ist_str()
            collection.update_one(
                {"_id": ObjectId(mongo_id)},
                {
                    "$set": {
                        "status": "Failed - Upload Error",
                        "error": str(e),
                        "updated_at": formatted_time,
                    }
                },
            )
        except Exception as update_error:
            logger.warning("Failed to update error status in MongoDB: %s", update_error)

        logger.exception("Error in background transcription")



@app.post("/transcribe")
async def transcribe_audio(
    background_tasks: BackgroundTasks,
    audio_file: UploadFile = File(...),
    product_name: Optional[List[str]] = Form(None),
    region: Optional[str] = Form(None),
    mr_name: Optional[str] = Form(None),
    doctor_name: Optional[str] = Form(None),
    chemist_name: Optional[str] = Form(None),
    distributor_name: Optional[str] = Form(None),
    current_user: Optional[AuthUser] = Depends(verify_firebase_token),
):
    try:
        hasher = hashlib.sha256()
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(audio_file.filename)[1]) as temp_file:
            while content := await audio_file.read(1024 * 1024):
                temp_file.write(content)
                hasher.update(content)
            temp_file_path = temp_file.name
        logger.info("Saved upload to temp file %s", temp_file_path)
        file_hash = hasher.hexdigest()

        # Reject duplicate content uploads
        existing = collection.find_one({"file_hash": file_hash, "isDeleted": {"$ne": True}})
        if existing:
            try:
                os.unlink(temp_file_path)
            except Exception:
                pass
            logger.info("Duplicate audio detected; existing record %s", existing.get("_id"))
            raise HTTPException(status_code=400, detail="Duplicate audio detected. This file was already uploaded.")

        formatted_time = now_ist_str()
        created_by = current_user.email if current_user else None

        # Normalize inputs
        normalized_products = clean_optional_list(product_name)
        normalized_region = None if is_na(region) else region
        normalized_doctor = None if is_na(doctor_name) else doctor_name

        # If region was NA, try to derive from MR record (hq)
        mr_record = fetch_mr_record(mr_name)
        if not normalized_region and mr_record:
            normalized_region = mr_record.get("hq")
            logger.info("Region derived from MR %s -> %s", mr_name, normalized_region)

        initial_document = {
            "product_name": normalized_products,
            "region": normalized_region,
            "mr_name": mr_name,
            "doctor_name": normalized_doctor,
            "chemist_name": chemist_name,
            "distributor_name": distributor_name,
            "created_at": formatted_time,
            "original_filename": audio_file.filename,
            "file_hash": file_hash,
            # "uploaded_filename": processed_filename,
            "status": "Processing",
            "created_by": created_by,
        }

        insert_result = collection.insert_one(initial_document)
        mongo_id = str(insert_result.inserted_id)

        logger.info("Created MongoDB document %s status=Processing", mongo_id)

        background_tasks.add_task(
            blocking_transcription_process,
            temp_file_path,
            normalized_products,
            normalized_region,
            mr_name,
            normalized_doctor,
            chemist_name,
            distributor_name,
            audio_file.filename,
            mongo_id,
        )

        return {
            "status": "success",
            "message": "Audio upload successful. Transcription is being processed in the background.",
            "document_id": mongo_id,
            "processing_status": "Processing",
        }

    except Exception as e:
        logger.exception("Error in /transcribe for file %s", getattr(audio_file, "filename", "unknown"))
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.get("/transcript/{mongo_id}")
async def get_transcript(mongo_id: str, current_user: Optional[AuthUser] = Depends(verify_firebase_token)):
    """
    Retrieve a transcript from MongoDB by its ID
    """
    try:
        document = collection.find_one({"_id": ObjectId(mongo_id)})

        if not document:
            raise HTTPException(status_code=404, detail="Transcript not found")

        document["_id"] = str(document["_id"])
        return JSONResponse(content=document)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/transcript/{mongo_id}/feedback")
async def regenerate_summary_with_feedback(
    mongo_id: str,
    payload: SummaryFeedbackRequest,
    current_user: Optional[AuthUser] = Depends(verify_firebase_token),
):
    """
    Generate an updated summary using user feedback and transcript content.
    Supports up to summary_v4 (summary -> summary_v2 -> summary_v3 -> summary_v4).
    """
    try:
        document = collection.find_one({"_id": ObjectId(mongo_id), "isDeleted": {"$ne": True}})
        if not document:
            raise HTTPException(status_code=404, detail="Transcript not found or deleted")

        transcript_text = document.get("full_transcript")
        if not transcript_text:
            raise HTTPException(status_code=400, detail="Transcript text is not available for this record")

        current_summary = (
            document.get("summary_v4")
            or document.get("summary_v3")
            or document.get("summary_v2")
            or document.get("summary")
        )
        if not current_summary:
            raise HTTPException(status_code=400, detail="Base summary is missing; cannot generate an update")

        if document.get("summary_v4"):
            raise HTTPException(status_code=400, detail="Maximum summary revisions reached (summary_v4 exists)")
        elif document.get("summary_v3"):
            target_field = "summary_v4"
        elif document.get("summary_v2"):
            target_field = "summary_v3"
        else:
            target_field = "summary_v2"

        prompt = f"""
You are refining a medical representative visit summary using user feedback.
Valid products: {product_list}

Transcript:
{transcript_text}

Current summary:
{current_summary}

Feedback to address:
{payload.feedback}

Produce an improved summary that is concise and incorporates the feedback while staying faithful to the transcript.
Use product names from the valid products list when referring to products discussed.
Return only the revised summary text.
        """

        response = await openai_client.chat.completions.create(
            model="gpt-4.1",
            messages=[
                {"role": "system", "content": "Rewrite the summary based on transcript and feedback. Respond with summary text only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
        )

        new_summary = response.choices[0].message.content.strip()
        cleaned_summary = strip_code_fences(new_summary)

        collection.update_one(
            {"_id": ObjectId(mongo_id)},
            {"$set": {target_field: cleaned_summary, "updated_at": now_ist_str()}},
        )

        return {
            "status": "success",
            "message": f"Updated {target_field}",
            "document_id": mongo_id,
            "summary_field": target_field,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/transcripts/all")
async def get_all_transcripts(current_user: Optional[AuthUser] = Depends(verify_firebase_token)):
    """
    Retrieve all transcription records from MongoDB.
    """
    try:
        all_records = []
        cursor = collection.find({"isDeleted": {"$ne": True}})

        for document in cursor:
            document["_id"] = str(document["_id"])
            all_records.append(document)

        print(f"📊 Retrieved {len(all_records)} recordings")
        return JSONResponse(content=all_records)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")


@app.post("/transcript/{mongo_id}/delete")
async def soft_delete_transcript(mongo_id: str, current_user: Optional[AuthUser] = Depends(verify_firebase_token)):
    """
    Soft delete a transcript by setting isDeleted to True.
    """
    try:
        result = collection.update_one(
            {"_id": ObjectId(mongo_id)},
            {"$set": {"isDeleted": True, "updated_at": now_ist_str()}},
        )

        if result.matched_count == 0:
            raise HTTPException(status_code=404, detail="Transcript not found")

        return {"status": "success", "message": "Transcript marked as deleted", "document_id": mongo_id}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.put("/transcript/{mongo_id}/meeting-details")
async def update_meeting_details(
    mongo_id: str,
    payload: MeetingDetailsUpdateRequest,
    current_user: Optional[AuthUser] = Depends(verify_firebase_token),
):
    """
    Update user-editable meeting details fields.
    """
    try:
        products = [item.strip() for item in payload.products_discussed if isinstance(item, str) and item.strip()]
        doctor = payload.doctor_visited.strip() if isinstance(payload.doctor_visited, str) else ""

        result = collection.update_one(
            {"_id": ObjectId(mongo_id), "isDeleted": {"$ne": True}},
            {
                "$set": {
                    "product_name": products,
                    "doctor_name": doctor,
                    "updated_at": now_ist_str(),
                }
            },
        )

        if result.matched_count == 0:
            raise HTTPException(status_code=404, detail="Transcript not found")

        updated_document = collection.find_one({"_id": ObjectId(mongo_id)})
        if not updated_document:
            raise HTTPException(status_code=404, detail="Transcript not found")

        updated_document["_id"] = str(updated_document["_id"])
        return {
            "status": "success",
            "message": "Meeting details updated successfully",
            "document": updated_document,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


async def process_transcript_with_llm(
    transcript_text: str,
    allowed_products: List[str],
    doctor_candidates: List[str],
    provided_products: Optional[List[str]] = None,
    provided_doctor: Optional[str] = None,
) -> dict:
    """
    Generate a summary and infer products/doctors mentioned using provided catalogs.
    Product context prefers the provided list (no global catalog fallback unless explicitly passed).
    """
    provided_products = provided_products or []
    product_catalog = allowed_products or []
    doctor_catalog = doctor_candidates or []
    logger.info("[process_transcript_with_llm] Using product catalog: %s", product_catalog)
    logger.info("[process_transcript_with_llm] Using doctor catalog: %s", doctor_catalog)
    prompt = f"""
You are an assistant summarizing field visit observations from a medical representative.
Valid products: {product_catalog}
Valid doctors: {doctor_catalog}

From the transcript, identify:
- A detailed summary of the meeting which must contain the correct product name and the doctor name picked up from the valid product and valid doctor list respectively. Do not mention product and doctor if not mentioned in the transcript.
- Products discussed use the valid product list to get correct product names.
- Doctor name use the valid doctor list to get the correct doctor name.
Return ONLY a JSON object with keys: summary (string), products (list of strings), doctor_name (string).

Transcript:
{transcript_text}
    """

    response = await openai_client.chat.completions.create(
        model="gpt-4.1",
        messages=[
            {
                "role": "system",
                "content": "Summarize medical representative meeting observations. Respond with JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )

    content = response.choices[0].message.content.strip()
    logger.info("[process_transcript_with_llm] LLM response: %s", content)
    cleaned_content = strip_code_fences(content)
    logger.info("[process_transcript_with_llm] Cleaned LLM response: %s", cleaned_content)
    try:
        parsed = json.loads(cleaned_content)
    except Exception:
        parsed = {"summary": cleaned_content, "products": provided_products, "doctor_name": provided_doctor or ""}


    summary_text = parsed.get("summary", cleaned_content)
    products_found = parsed.get("products") or provided_products
    doctor_found = parsed.get("doctor_name") or provided_doctor or ""
    logger.info("[process_transcript_with_llm] Parsed products: %s", products_found)
    logger.info("[process_transcript_with_llm] Parsed doctor: %s", doctor_found)
    logger.info("[process_transcript_with_llm] Parsed summary: %s", summary_text)

    # # Ensure products are limited to allowed catalog
    # products_clean = []
    # for p in products_found or []:
    #     if not p:
    #         continue
    #     if product_catalog and p not in product_catalog:
    #         continue
    #     products_clean.append(p)

    # logger.info("[process_transcript_with_llm] Cleaned products: %s", products_clean)

    return {
        "summary": summary_text.strip(),
        "products": products_found,
        "doctor_name": doctor_found.strip(),
    }
