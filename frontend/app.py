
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

    st.header("Chat")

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

#--------------------------------
#for image process
#--------------------------------

for prompt, image_bytes in st.session_state.get("generated", []):
    with st.chat_message("assistant"):
        st.image(image_bytes, caption=prompt)


# --------------------------------
# User chat input
# --------------------------------

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")

# Show the attached image, with a way to remove it
if st.session_state.get("image"):
    left, right = st.columns([6, 1])
    left.caption(f"Image attached: {st.session_state.image['name']}. Questions are about this image.")
    if right.button("Remove"):
        st.session_state.pop("image")
        st.rerun()

submitted = st.chat_input(
    "Type, attach a file, or speak...",
    accept_file=True,
    file_type=["pdf", "docx", "txt", "png", "jpg", "jpeg"],
    accept_audio=True
)

question = None

if submitted:
    question = submitted.text.strip()
    attached_image = False

    for attached in submitted.files:

        if attached.name.lower().endswith(IMAGE_EXTENSIONS):
            st.session_state.image = {
                "name": attached.name,
                "type": attached.type or "image/png",
                "bytes": attached.getvalue()
            }
            attached_image = True

        else:
            st.session_state.pop("image", None)

            with st.spinner(f"Reading {attached.name}..."):
                try:
                    reply = requests.post(
                        f"{BACKEND_URL}/api/upload",
                        files={"file": (
                            attached.name,
                            attached.getvalue(),
                            attached.type or "application/octet-stream"
                        )},
                        timeout=300
                    )
                except requests.RequestException as error:
                    st.error(f"Upload failed: {error}")
                    question = None
                    continue

            if reply.status_code != 200:
                st.error(f"Could not read {attached.name}")
                st.code(reply.text)
                question = None
            elif not question:
                st.success(f"{attached.name} is ready. Now ask your question.")

    # Image sent without a question: show the "attached" line
    if attached_image and not question:
        st.rerun()

    # Voice question, if nothing was typed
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

#--------------------------------
# for image question
#--------------------------------

IMAGE_WORDS = ("generate image", "generate an image", "create image", "create an image",
               "make an image", "draw ", "generate a picture", "create a picture")

if question and any(w in question.lower() for w in IMAGE_WORDS):
    with st.spinner("Generating image..."):
        reply = requests.post(f"{BACKEND_URL}/api/generate-image",
                              json={"prompt": question}, timeout=150)
    if reply.status_code == 200:
        st.session_state.setdefault("generated", []).append((question, reply.content))
        st.rerun()
    else:
        st.error(reply.json().get("detail", reply.text))
    question = None

elif question and st.session_state.get("image"):
    img = st.session_state.image
    with st.spinner("Looking at the image..."):
        reply = requests.post(
            f"{BACKEND_URL}/api/ask-image",
            data={"question": question, "session_id": st.session_state.session_id},
            files={"file": (img["name"], img["bytes"], img["type"])},
            timeout=300
        )
    if reply.status_code == 200:
        st.rerun()
    st.error(reply.json().get("detail", reply.text))
    question = None


elif question:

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


    