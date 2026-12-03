
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.route.chat import router
from databases.connection import initialize_database


# Create FastAPI application
app = FastAPI(
    title="RAG Chatbot API",
    description="PDF Question Answering using Ollama and ChromaDB",
    version="1.0.0"
)


# Allow frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# Initialize database
initialize_database()


# Register API routes
app.include_router(
    router,
    prefix="/api",
    tags=["Chatbot"]
)


@app.get("/")
def home():

    return {
        "message": "RAG Chatbot Backend is running"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy"
    }
