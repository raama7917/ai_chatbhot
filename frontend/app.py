
import streamlit as st
import requests

from config.settings import BACKEND_URL

import hashlib
import io

from faster_whisper import WhisperModel
import wave

import numpy as np

# --------------------------------
# Page configuration
# --------------------------------

st.set_page_config(
    page_title="RAG AI Chatbot",
    page_icon="🤖",
    layout="wide"
)


st.title("🤖 RAG AI Chatbot")

st.caption(
    "Ask questions about your uploaded PDF documents."
)

@st.cache_resource
def load_whisper():
    return WhisperModel("base", device="cpu", compute_type="int8")

def read_wav(data):
    """Convert 16-bit WAV bytes to the format Whisper expects."""
    with wave.open(io.BytesIO(data), "rb") as wav:
        rate = wav.getframerate()
        channels = wav.getnchannels()
        frames = wav.readframes(wav.getnframes())

    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

    # Mix stereo down to mono
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    # Whisper needs 16,000 samples per second
    if rate != 16000:
        new_length = int(len(samples) * 16000 / rate)
        samples = np.interp(
            np.linspace(0, len(samples), new_length, endpoint=False),
            np.arange(len(samples)),
            samples
        ).astype(np.float32)

    return samples
# --------------------------------
# Session management
# --------------------------------

if "session_id" not in st.session_state:

    st.session_state.session_id = "default"


# --------------------------------
# Load chat history
# --------------------------------

def load_history():

    try:

        response = requests.get(
            f"{BACKEND_URL}/api/history/"
            f"{st.session_state.session_id}",
            timeout=30
        )

        response.raise_for_status()

        return response.json()["messages"]

    except requests.RequestException as error:

        st.error(f"Unable to load history: {error}")

        return []


# --------------------------------
# Sidebar - Upload PDF
# --------------------------------

with st.sidebar:

    st.header("📄 Document Upload")

    uploaded_file = st.file_uploader(
        "Choose a PDF",
        type=["pdf"]
    )

    if st.button(
        "Process PDF",
        use_container_width=True
    ):

        
        if uploaded_file:

            try:
                with st.spinner("Processing PDF..."):

                    response = requests.post(
                        f"{BACKEND_URL}/api/upload",
                        files={
                            "file": (
                                uploaded_file.name,
                                uploaded_file.getvalue(),
                                "application/pdf"
                            )
                        },
                        timeout=300
                    )

                    # Check backend response
                    if response.status_code != 200:
                        st.error(f"Backend Error: {response.status_code}")
                        st.code(response.text)
                        st.stop()

                    result = response.json()

                st.success(result.get("message", "PDF uploaded successfully!"))

                st.write(f"Pages: {result.get('pages', 'N/A')}")
                st.write(f"Chunks: {result.get('chunks', 'N/A')}")

            except requests.exceptions.Timeout:
                st.error("Upload timed out. Please try again.")

            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to FastAPI backend.")

            except requests.exceptions.RequestException as error:
                st.error(f"Upload failed: {error}")

            except ValueError:
                st.error("Backend returned an invalid JSON response.")

        else:
            st.warning("Please select a PDF.")



    st.divider()

    if st.button(
        "Clear Conversation",
        use_container_width=True
    ):

        try:

            response = requests.delete(
                f"{BACKEND_URL}/api/history/"
                f"{st.session_state.session_id}",
                timeout=30
            )

            response.raise_for_status()

            st.success("Conversation cleared.")

            st.rerun()

        except requests.RequestException as error:

            st.error(str(error))


# --------------------------------
# Display conversation
# --------------------------------

messages = load_history()

for message in messages:

    with st.chat_message(message["role"]):

        st.markdown(message["message"])


# --------------------------------
# User chat input
# --------------------------------

submitted = st.chat_input(
    "Type or speak your question...",
    accept_audio=True
)

question = None

if submitted:
    question = submitted.text.strip()  # typed text

    # If nothing was typed, use the recording
    if not question and submitted.audio:
        with st.spinner("Listening..."):
            segments, _ = load_whisper().transcribe(
                read_wav(submitted.audio.getvalue()),
                language="en"
            )
            question = " ".join(s.text.strip() for s in segments).strip()

        if question:
            st.info(f"You said: {question}")
        else:
            st.warning("I couldn't hear anything. Please record again.")


if question:

    try:

        with st.spinner("Generating answer..."):

            response = requests.post(
                f"{BACKEND_URL}/api/chat",
                json={
                    "question": question,
                    "session_id": st.session_state.session_id
                },
                timeout=190
            )

            response.raise_for_status()

            result = response.json()


        # Display user question
        with st.chat_message("user"):

            st.markdown(question)


        # Display AI response
        with st.chat_message("assistant"):

            st.markdown(result["answer"])

            if result["sources"]:

                with st.expander("View Sources"):

                    for source in result["sources"]:

                        st.write(
                            f"File: {source['filename']}"
                        )

                        st.write(
                            f"Page: {source['page']}"
                        )

                        st.divider()


        # Refresh conversation
        st.rerun()


    except requests.RequestException as error:

        if error.response is not None:
            st.error(
                f"Backend Error: {error.response.status_code}"
            )
            st.code(error.response.text)
        else:
            st.error(f"Unable to get response: {error}")
