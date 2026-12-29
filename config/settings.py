import os
from pathlib import Path
from dotenv import load_dotenv

# root project directory
base_dir = Path(__file__).resolve().parent.parent

# load environment variables from .env file
load_dotenv(dotenv_path=base_dir / '.env')

OLLAMA_VISION_MODEL = os.getenv('OLLAMA_VISION_MODEL', 'gemma4')

# Ollama API Configuration
OLLAMA_HOST = os.getenv(
    'OLLAMA_HOST',
    'http://localhost:11434'
)
OLLAMA_MODEL = os.getenv(
    'OLLAMA_MODEL',
    'llama3.2:3b'
)

#--------------------------------Groq API Configuration--------------------------------
GROQ_API_KEY = os.getenv('GROQ_API_KEY', '')
GROQ_MODEL = os.getenv('GROQ_MODEL', 'openai/gpt-oss-20b')
GROQ_VISION_MODEL = os.getenv(
    'GROQ_VISION_MODEL', 'meta-llama/llama-4-scout-17b-16e-instruct'
)

#Embedding model
EMBEDDING_MODEL = os.getenv(
    'EMBEDDING_MODEL', 
    'textembedding-gecko-001'
    )  # default embedding model if not set

#Folder Configuration
CROMA_PATH = base_dir / os.getenv(
    'CROMA_PATH',
    'croma_db'
    )  # default path for CROMA database if not set

UPLOAD_DIR = base_dir / os.getenv(
    'UPLOAD_DIR',
    'uploads'
    )  # default path for uploads if not set

DATABASE_PATH = base_dir / os.getenv(
    'DATABASE_PATH',
    "database/chat_history.db"
)

BACKEND_URL = os.getenv(
    'BACKEND_URL',
    "http://localhost:8000"
)

#Create file

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CROMA_PATH.mkdir(parents=True, exist_ok=True)
DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

if not EMBEDDING_MODEL:
    raise ValueError("EMBEDDING_MODEL is not set in the environment variables.")

if not CROMA_PATH:
    raise ValueError("CROMA_PATH is not set in the environment variables.")

if not UPLOAD_DIR:
    raise ValueError("UPLOAD_DIR is not set in the environment variables.")

if not DATABASE_PATH:
    raise ValueError("DATABASE_PATH is not set in the environment variables.")

if not BACKEND_URL:
    raise ValueError("BACKEND_URL is not set in the environment variables.")