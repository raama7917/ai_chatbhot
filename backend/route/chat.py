from databases.cache_repo import is_cacheable, get_cached, save_cached
from rag.vector_storage import get_collection

import shutil
import uuid

import groq

from backend.services.llm_service import describe_image
import re
from urllib.parse import quote

from pathlib import Path

import httpx
import ollama
from fastapi import (
    APIRouter,
    Form,
    UploadFile,
    File,
    HTTPException
)
import hashlib

from pydantic import BaseModel

from config.settings import (
    GROQ_MODEL,
    OLLAMA_HOST,
    OLLAMA_MODEL,
    UPLOAD_DIR
)

from rag.document_loader import load_pdf
from rag.text_splitter import split_document
from rag.vector_storage import store_documents, find_document

from graph.workflow import run_rag
from backend.services.llm_service import generate_answer

from databases.chat_repo import (
    save_messages,
    get_messages,
    clear_messages
)


router = APIRouter()


# Chat request model
class ChatRequest(BaseModel):

    question: str

    session_id: str = "default"


# --------------------------------
# PDF Upload API
# --------------------------------

@router.post("/upload")
def upload_pdf(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )
    file_hash = hashlib.sha256(file.file.read()).hexdigest()
    file.file.seek(0)

    # If already stored, skip processing
    existing = find_document(file_hash)

    if existing["ids"]:
        metadatas = existing["metadatas"]
        return {
            "message": "PDF already stored. You can ask questions now.",
            "filename": metadatas[0]["filename"],
            "pages": len({m["page"] for m in metadatas}),
            "chunks": len(existing["ids"])
        }

    safe_filename = Path(file.filename).name

    unique_filename = (
        f"{uuid.uuid4().hex}_{safe_filename}"
    )

    file_path = UPLOAD_DIR / unique_filename

    try:

        with open(file_path, "wb") as buffer:

            shutil.copyfileobj(
                file.file,
                buffer
            )

        print("STEP 1: Saving PDF")

        # Extract PDF text
        documents = load_pdf(file_path)
        print("STEP 2: PDF loaded:", len(documents))

        # Split into chunks
        chunks = split_document(documents)
        print("STEP 3: Chunks created:", len(chunks))

        # Store in ChromaDB
        total_chunks = store_documents(
            chunks,
            safe_filename,
            file_hash
        )
        print("STEP 4: Stored in ChromaDB:", total_chunks)

        return {
            "message": "PDF processed successfully",
            "filename": safe_filename,
            "pages": len(documents),
            "chunks": total_chunks
        }

    except Exception as error:

        file_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# --------------------------------
# Chat API
# --------------------------------

@router.post("/chat")
def chat(request: ChatRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:

        # Retrieve previous conversations
        history = get_messages(
            request.session_id
        )

                # Changes when the model or number of stored chunks changes
        version = f"{GROQ_MODEL}:{get_collection().count()}"
        cacheable = is_cacheable(question)

        result = get_cached(question, version) if cacheable else None

        if result:
            print("CACHE: hit")
        else:
            print("CACHE: miss")
            result = run_rag(question, history)

            # Don't save "not found" replies
            if cacheable and result["documents"]:
                save_cached(question, version, result["answer"], result["documents"])

        answer = result["answer"]
        retrieved_documents = result["documents"]

        # Save conversation
        save_messages(
            request.session_id,
            "user",
            question
        )

        save_messages(
            request.session_id,
            "assistant",
            answer
        )

        sources = [
            {
                "filename": doc["filename"],
                "page": doc["page"]
            }
            for doc in retrieved_documents
        ]

        return {
            "question": question,
            "answer": answer,
            "sources": sources
        }

    except ConnectionError as error:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Cannot connect to Ollama at {OLLAMA_HOST}. "
                "Make sure the Ollama app/server is running."
            )
        ) from error

    except httpx.TimeoutException as error:
        raise HTTPException(
            status_code=504,
            detail="Ollama did not finish generating an answer in time."
        ) from error

    except ollama.ResponseError as error:
        upstream_status = error.status_code
        status_code = (
            upstream_status
            if 400 <= upstream_status < 500
            else 502
        )
        if upstream_status == 404:
            detail = (
                f"Ollama model '{OLLAMA_MODEL}' was not found. "
                f"Run `ollama pull {OLLAMA_MODEL}`."
            )
        else:
            detail = f"Ollama request failed ({upstream_status}): {error.error}"
        raise HTTPException(
            status_code=status_code,
            detail=detail
        ) from error


    except groq.RateLimitError as error:
        raise HTTPException(
            status_code=429,
            detail="Groq rate limit reached. Wait a minute and try again."
        ) from error

    except groq.AuthenticationError as error:
        raise HTTPException(
            status_code=401,
            detail="Groq rejected the API key. Check GROQ_API_KEY in .env."
        ) from error

    except groq.APIConnectionError as error:
        raise HTTPException(
            status_code=503,
            detail="Cannot reach Groq. Check your internet connection."
        ) from error
    
    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Chat error: {str(error)}"
        )


# --------------------------------
# Get chat history
# --------------------------------

@router.get("/history/{session_id}")
def chat_history(session_id: str):

    messages = get_messages(session_id)

    return {
        "session_id": session_id,
        "messages": messages
    }


# --------------------------------
# Clear chat history
# --------------------------------

@router.delete("/history/{session_id}")
def delete_chat_history(session_id: str):

    clear_messages(session_id)

    return {
        "message": "Chat history cleared."
    }


#image question API


@router.post("/ask-image")
def ask_image(
    question: str = Form(...),
    session_id: str = Form("default"),
    file: UploadFile = File(...)
):
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image.")

    data = file.file.read()

    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image must be under 10 MB.")

    try:
        answer = describe_image(question, data)
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Image error: {error}")

    save_messages(session_id, "user", f"[Image: {file.filename}] {question}")
    save_messages(session_id, "assistant", answer)

    return {"answer": answer}


class ImageRequest(BaseModel):
    prompt: str


@router.post("/generate-image")
def generate_image(request: ImageRequest):
    # Remove phrases like "generate an image of"
    prompt = re.sub(
        r"^(please\s+)?(generate|create|make|draw)\s+(me\s+)?(an?\s+)?(image|picture|photo)?\s*(of\s+)?",
        "", request.prompt.strip(), flags=re.I
    ) or request.prompt

    try:
        result = httpx.get(
            "https://image.pollinations.ai/prompt/" + quote(prompt),
            params={"width": 768, "height": 768},
            timeout=120,
            follow_redirects=True
        )
    except httpx.HTTPError as error:
        raise HTTPException(status_code=502, detail=f"Image service unreachable: {error}")

    if result.status_code == 402:
        raise HTTPException(status_code=429, detail="Free limit reached. Wait a minute and try again.")

    content_type = result.headers.get("content-type", "")

    if result.status_code != 200 or not content_type.startswith("image"):
        raise HTTPException(status_code=502, detail="The image service didn't return an image.")

    return httpx.Response(content=result.content, media_type=content_type)