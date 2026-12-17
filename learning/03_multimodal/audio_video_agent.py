import base64
import mimetypes
import os
from pathlib import Path
from tkinter import TclError, Tk, filedialog

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage

load_dotenv()

# Files sent inside the request (as Base64) must stay small. Gemini accepts about
# 20 MB per request, and Base64 makes a file ~33% bigger, so we stop at 15 MB.
# Bigger files need Google's Files API (upload first, then send a reference).
MAX_FILE_MB = 15

# mimetypes can't always name media files the way Gemini expects (for example it
# may not know .m4a at all), so we fix those few extensions by hand.
MIME_OVERRIDES = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
}


def choose_media_file() -> Path:
    """Open a file picker for an audio or video file (or ask in the terminal)."""
    root = None
    try:
        root = Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        file_name = filedialog.askopenfilename(
            title="Choose an audio or video file",
            filetypes=[
                (
                    "Audio and video",
                    "*.mp3 *.wav *.m4a *.aac *.flac *.ogg *.mp4 *.mov *.webm",
                ),
                ("All files", "*.*"),
            ],
        )
    except TclError:
        # No window possible: type or drag the file path into the terminal instead.
        file_name = input("Audio/video path: ").strip().strip("'").strip('"')
    finally:
        if root is not None:
            root.destroy()

    if not file_name:
        raise SystemExit("No file selected")

    return Path(file_name).expanduser()


def media_to_base64(media_path: Path) -> tuple[str, str]:
    """Return (base64 text, mime type) for an audio or video file."""
    media_path = media_path.expanduser().resolve()

    if not media_path.is_file():
        raise FileNotFoundError(f"File not found: {media_path}")

    size_mb = media_path.stat().st_size / (1024 * 1024)
    if size_mb > MAX_FILE_MB:
        raise ValueError(
            f"File is {size_mb:.1f} MB; keep it under {MAX_FILE_MB} MB for this example."
        )

    # Use our fixed list first, then fall back to Python's guess.
    mime_type = MIME_OVERRIDES.get(media_path.suffix.lower())
    if mime_type is None:
        mime_type, _ = mimetypes.guess_type(str(media_path))

    if not mime_type or not mime_type.startswith(("audio/", "video/")):
        raise ValueError(f"Not an audio or video file: {media_path}")

    # Unlike images, these blocks take the raw Base64 text and the mime type as
    # separate fields, so there is no "data:...;base64,..." string to build.
    media_b64 = base64.b64encode(media_path.read_bytes()).decode("utf-8")
    return media_b64, mime_type


def build_media_message(media_path: Path, prompt: str) -> HumanMessage:
    media_b64, mime_type = media_to_base64(media_path)

    # "audio/mpeg" -> "audio", "video/mp4" -> "video": the block type LangChain expects.
    block_type = mime_type.split("/")[0]

    return HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {"type": block_type, "base64": media_b64, "mime_type": mime_type},
        ]
    )


model = init_chat_model(
    model="google_genai:gemini-3.5-flash-lite",
    google_api_key=os.getenv("GEMINI_API_KEY"),
)

agent = create_agent(model=model)

media_path = choose_media_file()
print(f"Sending {media_path.name} to the model...")

message = build_media_message(
    media_path,
    "If this is audio, summarize what is said or heard. "
    "If it is a video, describe what happens in it.",
)

response = agent.invoke({"messages": [message]})

print(response["messages"][-1].text)
