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


def choose_imgage_file() -> Path:
    """Open a local file picker when no image path is passed on the command line"""
    root = None
    try:
        # tkinter is Python's built-in toolkit for desktop windows. Tk() creates a hidden main window, which is required before any dialog can appear.
        root = Tk()

        # hides that empty main window so only the file picker shows.
        root.withdraw()

        # keeps the picker in front of your editor.
        root.attributes("-topmost", True)

        # shows the picker
        fileName = filedialog.askopenfilename(
            title="Choose an image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.webp"), ("All files", "*.*")],
        )

    # backup plan. If no window can be shown (for example on a server with no screen), it asks you to type the path in the terminal instead.
    except TclError:
        # The .strip() calls remove stray spaces and quote marks, which you often get when you drag a file into a terminal.
        fileName = input("Image path").strinp().strip("'").strip('"')
    finally:
        if root is not None:
            # always closes the hidden window, whether it worked or failed.
            root.destroy()

    if not fileName:
        # stops the program cleanly if you picked nothing.
        raise SystemExit("No image selected")

    # returns the result as a Path object, Python's tool for working with file paths. expanduser() turns ~ into your home folder.
    return Path(fileName).expanduser()


# An API request is text (JSON), so you can't attach a raw image file. This function converts the image into a data URL, a long text string that contains the whole image.
def image_to_data_url(image_path: Path) -> str:
    image_path = (
        image_path.expanduser().resolve()
    )  # .resolve() turns the path into a full, absolute path.

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found {image_path}")

    # mimetypes.guess_type(...) works out the file type from its extension, for example photo.jpeg → "image/jpeg". It returns two values, and the second one (encoding) isn't needed, so it goes into _, Python's name for "ignore this".
    mime_types, _ = mimetypes.guess_type(str(image_path))
    if not mime_types or not mime_types.startswith("image/"):
        raise ValueError(f"Not an image file: {image_path}")

    image_b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    return f"data:{mime_types};base64,{image_b64}"


def image_build_message(image_path: Path, prompt: str) -> HumanMessage:
    return HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": image_to_data_url(image_path)}},
        ]
    )


model = init_chat_model(
    model="google_genai:gemini-3.5-flash-lite",
    google_api_key=os.getenv("GEMINI_API_KEY"),
)

agent = create_agent(model=model)
image_path = choose_imgage_file()
message = image_build_message(image_path, "Tell me what is the image about?")

response = agent.invoke({"messages": message})

print(response["messages"][-1].text)
