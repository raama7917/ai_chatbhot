
import shutil
import uuid

from pathlib import Path

import httpx
import ollama
from fastapi import (
    APIRouter,
    UploadFile,
    File,
    HTTPException
)

from pydantic import BaseModel

from config.settings import (
    OLLAMA_HOST,
    OLLAMA_MODEL,
    UPLOAD_DIR
)

from rag.document_loader import load_pdf
from rag.text_splitter import split_document
from rag.vector_storage import store_documents
from rag.retriever import retrieve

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
            safe_filename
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

        # Retrieve relevant PDF chunks
        retrieved_documents = retrieve(
            question,
            top_k=4
        )

        if not retrieved_documents:

            answer = (
                "I couldn't find any relevant information. "
                "Please upload and process a PDF document first."
            )

        else:

            # Generate response with Ollama
            answer = generate_answer(
                question,
                retrieved_documents,
                history
            )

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